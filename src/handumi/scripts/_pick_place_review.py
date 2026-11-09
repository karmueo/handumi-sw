"""为抓取放置异常回合生成 Rerun 离线录像并打开查看器。"""

import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np
import pyarrow.dataset as ds
import rerun as rr
import rerun.blueprint as rrb
import rerun_cli

from handumi.dataset.reader import load_info
from handumi.inpainting.clip import resolve_episode_clip

# 归一化开度与视频、位姿共用回合内的帧时钟。
OPENING = "observation.gripper.right.normalized"
TIMELINE = "episode_time"
MAX_PREVIEW_WIDTH = 960


@contextmanager
def _review_keys():
    """逐键读取终端输入，并在退出时恢复终端设置。"""
    if sys.platform == "win32":
        import msvcrt

        yield msvcrt.getwch
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield lambda: sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def _confirm_episodes(paths, findings, read_key, start_viewer):
    """当前窗口只显示终端所指的回合，回车提交已标记的删除。"""
    removed = []
    for path, result in zip(paths, findings, strict=True):
        episode = result["episode_index"]
        with start_viewer(path) as viewer:
            print(
                f"Episode {episode} | Backspace 标记删除 · N 下一段 · "
                "Enter 确认保留其余回合 · Q 取消",
                flush=True,
            )
            while True:
                key = read_key()
                if key in ("", "\x04", "q", "Q"):
                    return None
                if viewer.poll() not in (None, 0):
                    raise RuntimeError(f"Episode {episode} 的 Viewer 异常退出，已取消审核")
                if key in ("\r", "\n"):
                    return removed
                if key in ("\x08", "\x7f"):
                    removed.append(episode)
                    print(f"Episode {episode} 已标记，等待回车确认。", flush=True)
                    break
                if key in ("n", "N"):
                    break
    print("已浏览全部异常回合。Enter 确认 · Q 取消", flush=True)
    while True:
        key = read_key()
        if key in ("\r", "\n"):
            return removed
        if key in ("", "\x04", "q", "Q"):
            return None


def _viewer_command(paths):
    """每次打开独立的本地 Viewer，避免连接到其他审核窗口。"""
    directory = Path(rerun_cli.__file__).parent
    executable = directory / ("rerun.exe" if sys.platform == "win32" else "rerun")
    app = directory / "Rerun.app" / "Contents" / "MacOS" / "Rerun"
    if sys.platform == "darwin" and app.is_file():
        executable = app
    return [executable, "--bind", "127.0.0.1", "--new", *paths]


@contextmanager
def _single_viewer(path):
    """打开当前回合窗口，在切换或退出审核时关闭它。"""
    with subprocess.Popen(_viewer_command([path])) as viewer:
        try:
            yield viewer
        finally:
            if viewer.poll() is None:
                viewer.terminate()
                try:
                    viewer.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    viewer.kill()


def _log_video(stream, root, episode, video_key, fps):
    """按回合在共享视频分片中的起始帧读取并记录腕部画面。"""
    path, clip = resolve_episode_clip(root, episode, video_key=video_key)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or not capture.set(
            cv2.CAP_PROP_POS_FRAMES, clip.source_offset
        ):
            raise OSError(f"无法定位视频：{path}")
        for frame in range(clip.frames):
            ok, image = capture.read()
            if not ok:
                raise OSError(f"视频在回合第 {frame} 帧提前结束：{path}")
            height, width = image.shape[:2]
            if width > MAX_PREVIEW_WIDTH:
                size = (MAX_PREVIEW_WIDTH, max(1, round(height * MAX_PREVIEW_WIDTH / width)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise OSError(f"无法编码回合第 {frame} 帧：{path}")
            stream.set_time(TIMELINE, duration=frame / fps)
            stream.log("wrist", rr.EncodedImage(contents=jpeg.tobytes(), media_type="image/jpeg"))
    finally:
        capture.release()


def _log_signals(stream, table, fps, tcp_key):
    """按源帧编号对齐有效数值，缺失或无效的样本留空。"""
    for row in table.sort_by("frame_index").to_pylist():
        frame = row["frame_index"]
        if frame is None or frame < 0:
            continue
        stream.set_time(TIMELINE, duration=frame / fps)
        tcp = row[tcp_key]
        if tcp is not None and len(tcp) >= 3 and tcp[2] is not None and np.isfinite(tcp[2]):
            stream.log("tcp_z_m", rr.Scalars(tcp[2]))
        opening = row[OPENING]
        if isinstance(opening, list):
            opening = opening[0] if len(opening) == 1 else None
        if opening is not None and np.isfinite(opening):
            stream.log("gripper_opening", rr.Scalars(opening))


def _write_recording(path, root, fps, result, data, tcp_key, video_key):
    """生成单回合录像，视频缺失时仍保留判定原因和可用曲线。"""
    episode = result["episode_index"]
    stream = rr.RecordingStream("handumi_pick_place_review", recording_id=uuid4())
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(origin="wrist", name="腕部相机"),
            rrb.Vertical(
                rrb.TextDocumentView(origin="result", name="检测结果"),
                rrb.TimeSeriesView(origin="tcp_z_m", name="TCP 高度（米）"),
                rrb.TimeSeriesView(origin="gripper_opening", name="归一化夹爪开度"),
            ),
        )
    )
    stream.save(path, default_blueprint=blueprint)
    try:
        stream.send_recording_name(f"Episode {episode} · {result['status']}")
        video_error = None
        try:
            _log_video(stream, root, episode, video_key, fps)
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as exc:
            video_error = str(exc)
            print(f"Episode {episode} 的腕部视频不可用：{exc}", file=sys.stderr)

        lines = [f"Episode {episode} · {result['status']}", *result["reasons"]]
        lines.extend(
            f"{event['state']} @ frame {event['frame_index']}" for event in result["events"]
        )
        if result.get("detail"):
            lines.append(result["detail"])
        if video_error:
            lines.append(f"腕部视频不可用：{video_error}")
        stream.log("result", rr.TextDocument("\n".join(lines)), static=True)
        table = data.to_table(
            columns=["frame_index", tcp_key, OPENING],
            filter=ds.field("episode_index") == episode,
        )
        _log_signals(stream, table, fps, tcp_key)
    finally:
        stream.disconnect()


def open_review(root, fps, findings, *, tcp_key):
    """交互终端逐段审核并返回确认编号，其他终端只打开回看窗口。"""
    info = load_info(root)
    camera = info["handumi"]["sources"]["gripper"]["right"]["camera"]
    video_key = f"observation.images.{camera}"
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    data = ds.dataset(files, format="parquet")
    print(f"Rerun：准备 {len(findings)} 个异常回合。", flush=True)
    with TemporaryDirectory(prefix="handumi-pick-place-") as directory:
        paths = []
        for result in findings:
            path = Path(directory) / f"episode-{result['episode_index']}.rrd"
            _write_recording(path, root, fps, result, data, tcp_key, video_key)
            paths.append(path)
        if sys.stdin.isatty():
            with _review_keys() as read_key:
                return _confirm_episodes(paths, findings, read_key, _single_viewer)
        viewer = subprocess.run(_viewer_command(paths), check=False)
        if viewer.returncode:
            raise RuntimeError(f"Viewer 退出码 {viewer.returncode}")
        return None
