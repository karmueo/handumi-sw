"""`handumi dataset viz` 数据集回放与独立夹爪开合度面板的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import rerun as rr
import torch

from handumi.dataset.raw import (
    HANDUMI_STATE_SEMANTICS,
    pose7_feature,
    raw_tracking_features,
)
from handumi.scripts import cli, visualize_dataset


class _FakeEpisodeDataset(torch.utils.data.Dataset):
    """构造最小化 LeRobotDataset 测试替身。"""

    def __init__(
        self,
        *,
        features: dict,
        handumi_meta: dict | None = None,
        frames: list[dict],
        episodes: list[int] | None = None,
        fps: int = 30,
    ):
        self.repo_id = "crystal/umi"
        self.features = features
        self.depth_output_unit = None
        self.episodes = episodes
        self.fps = fps
        self.meta = SimpleNamespace(
            camera_keys=["observation.images.right_wrist"],
            depth_keys=[],
            video_keys=[],
            fps=fps,
            stats={},
            info={"handumi": handumi_meta} if handumi_meta is not None else {},
        )
        self._frames = frames

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, index: int) -> dict:
        return self._frames[index]


def _make_vive_dataset(episode_ids: tuple[int, ...] = (0,)) -> _FakeEpisodeDataset:
    """构造模拟单臂 Vive 录制数据集（仅启用右侧夹爪），支持单回合或多回合。"""
    features = {
        "observation.images.right_wrist": {"dtype": "video", "shape": [8, 8, 3]},
        "observation.state": {
            "dtype": "float32",
            "shape": [16],
            "names": [
                "left_x",
                "left_y",
                "left_z",
                "left_qx",
                "left_qy",
                "left_qz",
                "left_qw",
                "right_x",
                "right_y",
                "right_z",
                "right_qx",
                "right_qy",
                "right_qz",
                "right_qw",
                "left_gripper_width",
                "right_gripper_width",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": [16],
            "names": [
                "left_x",
                "left_y",
                "left_z",
                "left_qx",
                "left_qy",
                "left_qz",
                "left_qw",
                "right_x",
                "right_y",
                "right_z",
                "right_qx",
                "right_qy",
                "right_qz",
                "right_qw",
                "left_gripper_width",
                "right_gripper_width",
            ],
        },
        "observation.gripper.left.normalized": {"dtype": "float32", "shape": [1], "names": None},
        "observation.gripper.right.normalized": {"dtype": "float32", "shape": [1], "names": None},
    }
    handumi_meta = {
        "active_sides": ["right"],
        "sources": {
            "gripper": {
                "left": {"enabled": False},
                "right": {"enabled": True},
            }
        },
    }
    frames: list[dict] = []
    global_idx = 10
    for ep_idx in episode_ids:
        for frame_idx, opening in enumerate((0.25, 0.85)):
            img_val = torch.zeros if frame_idx == 0 else torch.ones
            frames.append(
                {
                    "episode_index": torch.tensor(ep_idx),
                    "frame_index": torch.tensor(frame_idx),
                    "index": torch.tensor(global_idx),
                    "timestamp": torch.tensor(frame_idx / 30.0),
                    "observation.images.right_wrist": img_val((3, 8, 8), dtype=torch.float32),
                    "observation.state": img_val(16, dtype=torch.float32),
                    "action": img_val(16, dtype=torch.float32),
                    "observation.gripper.left.normalized": torch.tensor(
                        [0.0], dtype=torch.float32
                    ),
                    "observation.gripper.right.normalized": torch.tensor(
                        [opening], dtype=torch.float32
                    ),
                }
            )
            global_idx += 1
    return _FakeEpisodeDataset(
        features=features,
        handumi_meta=handumi_meta,
        frames=frames,
        episodes=list(episode_ids),
    )


def _install_mock_recording_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Mock, list[Mock]]:
    """替换 `rr.RecordingStream` 为可控 Mock 工厂，便于断言多回合流生命周期。"""
    created_streams: list[Mock] = []

    def _factory(app_id: str, **kwargs) -> Mock:
        stream = Mock()
        stream.app_id = app_id
        stream.recording_id = kwargs.get("recording_id")
        stream.serve_grpc.return_value = "rerun+http://127.0.0.1:9876/proxy"
        created_streams.append(stream)
        return stream

    stream_cls_mock = Mock(side_effect=_factory)
    monkeypatch.setattr(rr, "RecordingStream", stream_cls_mock)
    return stream_cls_mock, created_streams


def test_resolve_gripper_specs_filters_to_enabled_vive_side():
    dataset = _make_vive_dataset()
    specs = visualize_dataset.resolve_gripper_specs(dataset)
    assert len(specs) == 1
    assert specs[0].entity_path == "/gripper/right"
    assert specs[0].source_key == "observation.gripper.right.normalized"
    assert specs[0].dim_index is None
    assert specs[0].normalized is True


def test_resolve_gripper_specs_falls_back_to_state_gripper_channel():
    dataset = _FakeEpisodeDataset(
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": [7],
                "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
            }
        },
        frames=[],
    )
    specs = visualize_dataset.resolve_gripper_specs(dataset)
    assert len(specs) == 1
    assert specs[0].entity_path == "/gripper/gripper"
    assert specs[0].source_key == "observation.state"
    assert specs[0].dim_index == 6
    assert specs[0].normalized is True


def test_visualize_dataset_logs_camera_state_action_and_dedicated_gripper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset = _make_vive_dataset()
    stream_cls_mock, created_streams = _install_mock_recording_streams(monkeypatch)

    rrd_paths = visualize_dataset.visualize_dataset(
        dataset,
        episode_indices=[0],
        batch_size=2,
        num_workers=0,
        mode="local",
        save=True,
        output_dir=tmp_path,
    )

    assert rrd_paths == [tmp_path / "crystal_umi_episode_0.rrd"]
    stream_cls_mock.assert_called_once_with("handumi_viz_crystal_umi", recording_id="episode_0")
    assert len(created_streams) == 1
    stream = created_streams[0]
    stream.save.assert_called_once()
    assert stream.save.call_args.args[0] == rrd_paths[0]
    assert stream.save.call_args.kwargs["default_blueprint"] is not None
    stream.send_recording_name.assert_called_once_with("Episode 0")
    stream.send_blueprint.assert_called_once_with(
        stream.save.call_args.kwargs["default_blueprint"],
        make_active=True,
        make_default=True,
    )

    logged_paths = [call.args[0] for call in stream.log.call_args_list]
    assert "observation.images.right_wrist" in logged_paths
    assert "state" in logged_paths
    assert "action" in logged_paths
    # 1 次静态样式注册 + 2 帧标量写入。
    assert logged_paths.count("/gripper/right") == 3
    assert "/gripper/left" not in logged_paths
    stream.flush.assert_called_once()
    stream.disconnect.assert_called_once()


def _pose_events(stream: Mock, path: str) -> list[tuple[int, float, object]]:
    """收集位姿实体及写入时的回合帧索引和时间戳（秒）。"""
    frame, timestamp = -1, -1.0
    events = []
    for method, args, kwargs in stream.mock_calls:
        if method == "set_time" and args[0] == "frame_index":
            frame = kwargs["sequence"]
        elif method == "set_time" and args[0] == "timestamp":
            timestamp = kwargs["timestamp"]
        elif method == "log" and args[0] == path:
            events.append((frame, timestamp, args[1]))
    return events


@pytest.mark.parametrize("video_mode", ["asset_video", "jpeg", "dataloader"])
def test_visualize_dataset_synchronizes_tracking_poses_and_clears_invalid_frames(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    video_mode: str,
) -> None:
    """三种回放路径均在视频帧时间点写入桌面系下的 Tracker 和 TCP。"""
    dataset = _make_vive_dataset()
    meta = dataset.meta.info["handumi"]
    meta.update(
        state_semantics=HANDUMI_STATE_SEMANTICS,
        tracking_workspace="table",
        tcp_pose={"feature": "observation.tracking.right_tcp_pose", "frame": "table"},
        controller_tcp_calibration={
            "applied_to_state": False,
            "controller_to_gripper_tcp": {
                "right": {"position": [2, 0, 0], "quaternion": [0, 0, 0, 1]},
            },
        },
    )
    tcp_key = meta["tcp_pose"]["feature"]
    dataset.features.update(raw_tracking_features())
    dataset.features[tcp_key] = pose7_feature()
    frames = []
    for frame_idx in range(5):
        state = torch.tensor([0, 0, 0, 0, 0, 0, 1, 0.25, 0, frame_idx, 0, 0, 0, 1, 0, 0])
        frames.append(
            {
                **dataset[0],
                "index": torch.tensor(frame_idx),
                "frame_index": torch.tensor(frame_idx),
                "timestamp": torch.tensor(frame_idx / 30),
                "observation.state": state,
                "observation.tracking.right_tracked": torch.tensor([int(frame_idx != 1)]),
                "observation.valid": torch.tensor([0, 0, 1, int(frame_idx != 2), 0, 1, 1, 1]),
                tcp_key: torch.tensor([0.5, 0, frame_idx, 0, 0, 0, int(frame_idx != 3)]),
            }
        )
    dataset._frames = frames
    dataset.meta.stats["observation.state"] = {
        "min": frames[0]["observation.state"].tolist(),
        "max": frames[-1]["observation.state"].tolist(),
    }
    if video_mode != "dataloader":
        from datasets import Dataset

        camera_key = dataset.meta.camera_keys[0]
        relative_video = Path("videos/episode.mp4")
        _write_synthetic_h264_mp4(tmp_path / relative_video, num_frames=len(frames))
        dataset.hf_dataset = Dataset.from_list(
            [
                {key: value.tolist() for key, value in frame.items() if key != camera_key}
                for frame in frames
            ]
        )
        dataset.root = tmp_path
        dataset.meta.video_keys = [camera_key]
        dataset.meta.episodes = [
            {"episode_index": 0, f"videos/{camera_key}/from_timestamp": 0.0},
        ]
        dataset.meta.get_video_file_path = lambda _episode, _key: relative_video
        monkeypatch.setattr(
            visualize_dataset,
            "_ffmpeg_supports_rerun_asset_video",
            lambda: video_mode == "asset_video",
        )
        monkeypatch.setattr(visualize_dataset, "_detect_system_ffmpeg_version", lambda: (4, 4))
        monkeypatch.setattr(
            visualize_dataset,
            "_write_episode_rrds_dataloader",
            Mock(side_effect=AssertionError("意外回退")),
        )

    _, streams = _install_mock_recording_streams(monkeypatch)
    visualize_dataset.visualize_dataset(dataset, [0], num_workers=0, save=True, output_dir=tmp_path)
    (stream,) = streams
    blueprint = stream.save.call_args.kwargs["default_blueprint"]
    tracking_view = next(view for view in blueprint.root_container.contents if view.name == "Tracking poses")
    assert tracking_view.origin == "/tracking"
    eye = tracking_view.properties["EyeControls3D"]
    assert eye.look_target.as_arrow_array().to_pylist() == [[0.125, 0, 2]]
    reference = next(call for call in stream.log.call_args_list if call.args[0] == "/tracking/reference")
    assert reference.kwargs["static"]
    assert isinstance(reference.args[2], rr.TransformAxes3D)
    assert reference.args[3].labels.as_arrow_array().to_pylist() == ["Table"]
    assert not any("/left/" in call.args[0] for call in stream.log.call_args_list)

    for name, expected_x, cleared in [("tracker", 0.25, {1, 2}), ("tcp", 0.5, {1, 2, 3})]:
        events = _pose_events(stream, f"/tracking/right/{name}")
        assert [frame for frame, _, _ in events] == list(range(len(frames)))
        for frame, timestamp, entity in events:
            assert timestamp == pytest.approx(frame / 30)
            if frame in cleared:
                assert isinstance(entity, rr.Clear)
            else:
                assert entity.translation.as_arrow_array().to_pylist()[0] == [expected_x, 0, frame]


def test_visualize_dataset_derives_legacy_tcp_in_tracker_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """双侧旧录制只用有效的内嵌标定补全 TCP，并按 Tracker 朝向旋转平移。"""
    dataset = _make_vive_dataset()
    meta = dataset.meta.info["handumi"]
    del meta["active_sides"]
    meta.update(
        tracking_workspace="hmd_recentered",
        controller_tcp_calibration={
            "applied_to_state": False,
            "controller_to_gripper_tcp": {
                "left": {"position": [0.1, 0, 0], "quaternion": [1, 0, 0, 0]},
                "right": {"position": [0.1, 0, 0], "quaternion": [0, 0, 0, 0]},
            },
        },
    )
    for frame in dataset._frames:
        frame["observation.state"] = torch.tensor(
            [1, 2, 3, 0, 0, 1, 1, -1, 0, 1, 0, 0, 0, 1, 0, 0], dtype=torch.float32
        )
    _, streams = _install_mock_recording_streams(monkeypatch)

    visualize_dataset.visualize_dataset(dataset, [0], num_workers=0, save=True, output_dir=tmp_path)
    (stream,) = streams
    left_tcp = _pose_events(stream, "/tracking/left/tcp")[0][2]
    assert left_tcp.translation.as_arrow_array().to_pylist()[0] == pytest.approx([1, 2.1, 3])
    assert left_tcp.quaternion.as_arrow_array().to_pylist()[0] == pytest.approx([2**-0.5, 2**-0.5, 0, 0])
    assert len(_pose_events(stream, "/tracking/right/tracker")) == 2
    assert not _pose_events(stream, "/tracking/right/tcp")


def test_build_blueprint_omits_pose_view_for_named_joint_state() -> None:
    """关节列即使维度与采集布局相同，也保持原有面板。"""
    dataset = _make_vive_dataset()
    dataset.features["observation.state"]["names"] = [f"joint_{i}" for i in range(16)]
    blueprint = visualize_dataset.build_blueprint_from_dataset(dataset)
    assert all(view.name != "Tracking poses" for view in blueprint.root_container.contents)


def test_resolve_episode_indices_defaults_and_closed_interval():
    assert visualize_dataset.resolve_episode_indices(5) == [0, 1, 2, 3, 4]
    assert visualize_dataset.resolve_episode_indices(15, start_episode=0, end_episode=10) == list(
        range(0, 11)
    )
    assert visualize_dataset.resolve_episode_indices(5, start_episode=2, end_episode=2) == [2]
    assert visualize_dataset.resolve_episode_indices(5, start_episode=3) == [3, 4]
    assert visualize_dataset.resolve_episode_indices(5, end_episode=2) == [0, 1, 2]


def test_resolve_episode_indices_clamps_end_and_rejects_invalid(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level("WARNING"):
        resolved = visualize_dataset.resolve_episode_indices(4, start_episode=1, end_episode=10)
    assert resolved == [1, 2, 3]
    assert "自动截断至 3" in caplog.text

    with pytest.raises(ValueError, match="不包含任何回合"):
        visualize_dataset.resolve_episode_indices(0)
    with pytest.raises(ValueError, match="--start-episode 必须为非负整数"):
        visualize_dataset.resolve_episode_indices(4, start_episode=-1)
    with pytest.raises(ValueError, match="--end-episode 必须为非负整数"):
        visualize_dataset.resolve_episode_indices(4, end_episode=-1)
    with pytest.raises(ValueError, match="不能大于"):
        visualize_dataset.resolve_episode_indices(4, start_episode=3, end_episode=1)
    with pytest.raises(ValueError, match="超出数据集最大回合索引"):
        visualize_dataset.resolve_episode_indices(4, start_episode=4)


def test_visualize_dataset_multi_episode_save_writes_separate_rrd_per_episode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset = _make_vive_dataset(episode_ids=(0, 1))
    stream_cls_mock, created_streams = _install_mock_recording_streams(monkeypatch)

    rrd_paths = visualize_dataset.visualize_dataset(
        dataset,
        episode_indices=[0, 1],
        batch_size=3,
        num_workers=0,
        mode="local",
        save=True,
        output_dir=tmp_path,
    )

    assert rrd_paths == [
        tmp_path / "crystal_umi_episode_0.rrd",
        tmp_path / "crystal_umi_episode_1.rrd",
    ]
    assert [call.kwargs["recording_id"] for call in stream_cls_mock.call_args_list] == [
        "episode_0",
        "episode_1",
    ]
    assert len(created_streams) == 2
    for ep_idx, stream in enumerate(created_streams):
        stream.send_recording_name.assert_called_once_with(f"Episode {ep_idx}")
        if ep_idx == 0:
            stream.send_blueprint.assert_called_once_with(
                stream.save.call_args.kwargs["default_blueprint"],
                make_active=True,
                make_default=True,
            )
        else:
            stream.send_blueprint.assert_not_called()
            assert stream.save.call_args.kwargs["default_blueprint"] is not None
        frame_seqs = [
            call.kwargs["sequence"]
            for call in stream.set_time.call_args_list
            if call.args == ("frame_index",)
        ]
        assert frame_seqs == [0, 1]
        logged_paths = [call.args[0] for call in stream.log.call_args_list]
        assert logged_paths.count("/gripper/right") == 3
        stream.flush.assert_called_once()
        stream.disconnect.assert_called_once()


@pytest.mark.parametrize("interrupt_on_wait", [False, True])
def test_visualize_dataset_multi_episode_local_writes_temp_rrds_opens_viewer_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    interrupt_on_wait: bool,
):
    dataset = _make_vive_dataset(episode_ids=(0, 1))
    _, created_streams = _install_mock_recording_streams(monkeypatch)
    cache_root = tmp_path / "cache"
    fake_exe = Path("/usr/local/bin/rerun")
    monkeypatch.setattr(visualize_dataset, "resolve_rerun_executable", lambda: fake_exe)

    registered: list[object] = []
    terminated: list[object] = []
    monkeypatch.setattr(visualize_dataset, "register_viewer_process", registered.append)
    monkeypatch.setattr(visualize_dataset, "terminate_viewer_process", terminated.append)

    popen_calls: list[list[str]] = []

    class _FakeProc:
        def wait(self) -> int:
            # 启动 viewer 前所有 .rrd 流必须已完成刷新与断开，避免边写边播。
            assert len(created_streams) == 2
            for stream in created_streams:
                stream.flush.assert_called_once()
                stream.disconnect.assert_called_once()
            if interrupt_on_wait:
                raise KeyboardInterrupt
            return 0

    fake_proc = _FakeProc()

    def _fake_popen(cmd, **kwargs):
        popen_calls.append(list(cmd))
        return fake_proc

    monkeypatch.setattr(visualize_dataset.subprocess, "Popen", _fake_popen)

    rrd_paths = visualize_dataset.visualize_dataset(
        dataset,
        episode_indices=[0, 1],
        batch_size=2,
        num_workers=0,
        mode="local",
        save=False,
        cache_dir=cache_root,
    )

    assert rrd_paths == []
    assert len(popen_calls) == 1
    cmd = popen_calls[0]
    assert cmd[:3] == [str(fake_exe), "--new", "--hide-welcome-screen"]
    ep0_arg, ep1_arg = Path(cmd[3]), Path(cmd[4])
    assert ep0_arg.name == "crystal_umi_episode_0.rrd"
    assert ep1_arg.name == "crystal_umi_episode_1.rrd"
    assert ep0_arg.parent == ep1_arg.parent
    assert ep0_arg.parent.parent == cache_root
    # 退出后临时会话目录必须已被自动删除，做到零残留。
    assert list(cache_root.iterdir()) == []
    assert registered == [fake_proc]
    assert terminated == [fake_proc]


def test_visualize_dataset_multi_episode_distant_serves_temp_rrds_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset = _make_vive_dataset(episode_ids=(0, 1))
    _, created_streams = _install_mock_recording_streams(monkeypatch)
    cache_root = tmp_path / "cache"
    fake_exe = Path("/usr/local/bin/rerun")
    monkeypatch.setattr(visualize_dataset, "resolve_rerun_executable", lambda: fake_exe)

    terminated: list[object] = []
    monkeypatch.setattr(visualize_dataset, "register_viewer_process", lambda _p: None)
    monkeypatch.setattr(visualize_dataset, "terminate_viewer_process", terminated.append)

    popen_calls: list[list[str]] = []

    class _FakeProc:
        def wait(self) -> int:
            assert all(stream.disconnect.call_count == 1 for stream in created_streams)
            raise KeyboardInterrupt

    fake_proc = _FakeProc()

    def _fake_popen(cmd, **kwargs):
        popen_calls.append(list(cmd))
        return fake_proc

    monkeypatch.setattr(visualize_dataset.subprocess, "Popen", _fake_popen)

    rrd_paths = visualize_dataset.visualize_dataset(
        dataset,
        episode_indices=[0, 1],
        batch_size=2,
        num_workers=0,
        mode="distant",
        grpc_port=9876,
        web_port=9090,
        cache_dir=cache_root,
    )

    assert rrd_paths == []
    assert len(popen_calls) == 1
    cmd = popen_calls[0]
    assert cmd[:6] == [
        str(fake_exe),
        "--serve-web",
        "--port",
        "9876",
        "--web-viewer-port",
        "9090",
    ]
    assert Path(cmd[6]).name == "crystal_umi_episode_0.rrd"
    assert Path(cmd[7]).name == "crystal_umi_episode_1.rrd"
    assert list(cache_root.iterdir()) == []
    assert terminated == [fake_proc]


def test_visualize_dataset_foxglove_rejects_multiple_episodes():
    dataset = _make_vive_dataset(episode_ids=(0, 1))
    with pytest.raises(ValueError, match="Foxglove 模式仅支持单个回合回放"):
        visualize_dataset.visualize_dataset(
            dataset,
            episode_indices=[0, 1],
            display_mode="foxglove",
        )


def test_parser_replaces_episode_index_with_range_options():
    parser = visualize_dataset.build_parser()
    args = parser.parse_args(["outputs/umi-demo"])
    assert args.start_episode is None
    assert args.end_episode is None
    assert not hasattr(args, "episode_index")

    range_args = parser.parse_args(
        ["outputs/umi-demo", "--start-episode", "0", "--end-episode", "10"]
    )
    assert range_args.start_episode == 0
    assert range_args.end_episode == 10

    for removed_flag in ("--episode-index", "--episode"):
        with pytest.raises(SystemExit):
            parser.parse_args(["outputs/umi-demo", removed_flag, "0"])


def test_main_loads_all_episodes_by_default_and_respects_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset_dir = tmp_path / "umi-demo"
    dataset_dir.mkdir()

    recorded_dataset_calls: list[dict] = []
    recorded_viz_calls: list[list[int]] = []

    class _FakeMeta:
        def __init__(self, repo_id: str, **kwargs):
            self.repo_id = repo_id
            self.total_episodes = 3

    class _FakeDataset:
        def __init__(self, repo_id: str, **kwargs):
            recorded_dataset_calls.append({"repo_id": repo_id, **kwargs})

    fake_lerobot_datasets = ModuleType("lerobot.datasets")
    fake_lerobot_datasets.LeRobotDatasetMetadata = _FakeMeta
    fake_lerobot_datasets.LeRobotDataset = _FakeDataset
    monkeypatch.setitem(sys.modules, "lerobot.datasets", fake_lerobot_datasets)

    def _fake_viz(dataset, episode_indices, **kwargs):
        recorded_viz_calls.append(list(episode_indices))
        return []

    monkeypatch.setattr(visualize_dataset, "visualize_dataset", _fake_viz)

    visualize_dataset.main([str(dataset_dir)])
    visualize_dataset.main([str(dataset_dir), "--start-episode", "1", "--end-episode", "2"])

    assert [call["episodes"] for call in recorded_dataset_calls] == [[0, 1, 2], [1, 2]]
    assert recorded_viz_calls == [[0, 1, 2], [1, 2]]


def test_resolve_gripper_specs_reads_handumi_meta_from_disk(tmp_path: Path):
    import json

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "handumi": {
                    "active_sides": ["right"],
                    "sources": {"gripper": {"left": {"enabled": False}, "right": {"enabled": True}}},
                }
            }
        ),
        encoding="utf-8",
    )
    dataset = _FakeEpisodeDataset(
        features={
            "observation.gripper.left.normalized": {"dtype": "float32", "shape": [1], "names": None},
            "observation.gripper.right.normalized": {"dtype": "float32", "shape": [1], "names": None},
        },
        handumi_meta=None,
        frames=[],
    )
    dataset.root = tmp_path

    specs = visualize_dataset.resolve_gripper_specs(dataset)
    assert [spec.entity_path for spec in specs] == ["/gripper/right"]


def test_build_blueprint_sets_time_panel_paused_by_default_and_supports_autoplay():
    dataset = _make_vive_dataset()
    paused_bp = visualize_dataset.build_blueprint_from_dataset(dataset)
    playing_bp = visualize_dataset.build_blueprint_from_dataset(dataset, autoplay=True)

    assert paused_bp.time_panel.timeline == "timestamp"
    assert str(paused_bp.time_panel.play_state).lower().endswith("paused")
    assert paused_bp.time_panel.fps == 30.0
    assert str(playing_bp.time_panel.play_state).lower().endswith("playing")


def test_parser_autoplay_tri_state_and_backend_defaults():
    parser = visualize_dataset.build_parser()

    default_args = parser.parse_args(["outputs/umi-demo"])
    assert default_args.autoplay is None
    assert visualize_dataset._resolve_autoplay("rerun", default_args.autoplay) is False
    assert visualize_dataset._resolve_autoplay("foxglove", default_args.autoplay) is True

    play_args = parser.parse_args(["outputs/umi-demo", "--autoplay"])
    assert play_args.autoplay is True
    assert visualize_dataset._resolve_autoplay("rerun", play_args.autoplay) is True
    assert visualize_dataset._resolve_autoplay("foxglove", play_args.autoplay) is True

    pause_args = parser.parse_args(["outputs/umi-demo", "--no-autoplay"])
    assert pause_args.autoplay is False
    assert visualize_dataset._resolve_autoplay("rerun", pause_args.autoplay) is False
    assert visualize_dataset._resolve_autoplay("foxglove", pause_args.autoplay) is False


def _write_synthetic_h264_mp4(path: Path, *, num_frames: int = 6, fps: int = 30) -> None:
    """使用 PyAV 生成最小测试用 H.264 MP4 视频（含多个关键帧）。"""
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "2"}
        for idx in range(num_frames):
            rgb = np.full((16, 16, 3), fill_value=(idx * 35) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = idx
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_parse_ffmpeg_version_and_asset_video_support(monkeypatch: pytest.MonkeyPatch):
    assert visualize_dataset._parse_ffmpeg_version(
        "ffmpeg version 4.4.2-1ubuntu0.1 Copyright (c) 2000-2021"
    ) == (4, 4)
    assert visualize_dataset._parse_ffmpeg_version("ffmpeg version 5.1.0") == (5, 1)
    assert visualize_dataset._parse_ffmpeg_version("ffmpeg version n7.0.2-static") == (7, 0)
    assert visualize_dataset._parse_ffmpeg_version("invalid output") is None
    assert visualize_dataset._parse_ffmpeg_version("") is None

    monkeypatch.setattr(visualize_dataset, "_detect_system_ffmpeg_version", lambda: (4, 4))
    assert visualize_dataset._ffmpeg_supports_rerun_asset_video() is False

    monkeypatch.setattr(visualize_dataset, "_detect_system_ffmpeg_version", lambda: (5, 1))
    assert visualize_dataset._ffmpeg_supports_rerun_asset_video() is True

    monkeypatch.setattr(visualize_dataset, "_detect_system_ffmpeg_version", lambda: None)
    assert visualize_dataset._ffmpeg_supports_rerun_asset_video() is False


def test_fast_asset_video_path_remuxes_mp4_and_writes_video_frame_references(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset_root = tmp_path / "dataset"
    rel_mp4 = Path("videos/observation.images.right_wrist/chunk-000/file-000.mp4")
    _write_synthetic_h264_mp4(dataset_root / rel_mp4, num_frames=6, fps=30)

    # 构造仅含非视频列（含 2 回合共 6 帧）的轻量 hf_dataset 替身。
    hf_rows: list[dict] = []
    fallback_frames: list[dict] = []
    for ep_idx in (0, 1):
        for frame_idx in range(3):
            abs_idx = ep_idx * 3 + frame_idx
            row = {
                "episode_index": torch.tensor(ep_idx),
                "frame_index": torch.tensor(frame_idx),
                "index": torch.tensor(abs_idx),
                "timestamp": torch.tensor(frame_idx / 30.0),
                "observation.state": torch.zeros(16, dtype=torch.float32),
                "action": torch.ones(16, dtype=torch.float32),
                "observation.gripper.right.normalized": torch.tensor(
                    [0.2 * (frame_idx + 1)], dtype=torch.float32
                ),
            }
            hf_rows.append(row)
            fallback_frames.append(
                {
                    **row,
                    "observation.images.right_wrist": torch.zeros(
                        (3, 16, 16), dtype=torch.float32
                    ),
                }
            )

    class _FakeHFDataset:
        def __len__(self) -> int:
            return len(hf_rows)

        def __getitem__(self, key):
            if isinstance(key, str):
                return [row[key] for row in hf_rows]
            return hf_rows[key]

    class _FastMp4Dataset(torch.utils.data.Dataset):
        def __init__(self, *, reject_getitem: bool = True):
            self.repo_id = "crystal/umi"
            self.root = dataset_root
            self.fps = 30
            self.episodes = [0, 1]
            self.depth_output_unit = None
            self.hf_dataset = _FakeHFDataset()
            self._reject_getitem = reject_getitem
            self.features = {
                "observation.images.right_wrist": {"dtype": "video", "shape": [16, 16, 3]},
                "observation.state": {
                    "dtype": "float32",
                    "shape": [16],
                    "names": [f"s{i}" for i in range(16)],
                },
                "action": {
                    "dtype": "float32",
                    "shape": [16],
                    "names": [f"a{i}" for i in range(16)],
                },
                "observation.gripper.right.normalized": {
                    "dtype": "float32",
                    "shape": [1],
                    "names": None,
                },
            }
            self.meta = SimpleNamespace(
                camera_keys=["observation.images.right_wrist"],
                video_keys=["observation.images.right_wrist"],
                depth_keys=[],
                fps=30,
                stats={},
                root=dataset_root,
                info={
                    "handumi": {
                        "active_sides": ["right"],
                        "sources": {
                            "gripper": {"left": {"enabled": False}, "right": {"enabled": True}}
                        },
                    }
                },
                episodes=[
                    {
                        "episode_index": 0,
                        "videos/observation.images.right_wrist/from_timestamp": 0.0,
                    },
                    {
                        "episode_index": 1,
                        "videos/observation.images.right_wrist/from_timestamp": 0.1,
                    },
                ],
                get_video_file_path=lambda _ep, _key: rel_mp4,
            )

        def __len__(self) -> int:
            return len(fallback_frames)

        def __getitem__(self, index: int) -> dict:
            if self._reject_getitem:
                raise AssertionError("快速路径不应触发 DataLoader 逐帧视频解码")
            return fallback_frames[index]

    # 1. FFmpeg >= 5.1 时走无损 AssetVideo + VideoFrameReference 快速路径。
    monkeypatch.setattr(visualize_dataset, "_ffmpeg_supports_rerun_asset_video", lambda: True)
    stream_cls_mock, created_streams = _install_mock_recording_streams(monkeypatch)
    fast_out = tmp_path / "fast_out"
    saved = visualize_dataset.visualize_dataset(
        _FastMp4Dataset(reject_getitem=True),
        episode_indices=[0, 1],
        mode="local",
        save=True,
        output_dir=fast_out,
    )
    assert saved == [
        fast_out / "crystal_umi_episode_0.rrd",
        fast_out / "crystal_umi_episode_1.rrd",
    ]
    assert stream_cls_mock.call_count == 2
    for ep_idx, stream in enumerate(created_streams):
        cam_logs = [
            call
            for call in stream.log.call_args_list
            if call.args and call.args[0] == "observation.images.right_wrist"
        ]
        # 1 条静态 AssetVideo + 3 帧 VideoFrameReference。
        assert len(cam_logs) == 4
        assert isinstance(cam_logs[0].args[1], rr.AssetVideo)
        assert cam_logs[0].kwargs.get("static") is True
        assert all(isinstance(c.args[1], rr.VideoFrameReference) for c in cam_logs[1:])
        assert (ep_idx == 0) == (stream.send_blueprint.call_count == 1)

    # 2. FFmpeg < 5.1（如 4.4.2）时仍跳过 DataLoader，走多线程 JPEG 快速路径。
    monkeypatch.setattr(visualize_dataset, "_ffmpeg_supports_rerun_asset_video", lambda: False)
    monkeypatch.setattr(visualize_dataset, "_detect_system_ffmpeg_version", lambda: (4, 4))
    _, jpeg_auto_streams = _install_mock_recording_streams(monkeypatch)
    jpeg_auto_out = tmp_path / "jpeg_auto_out"
    visualize_dataset.visualize_dataset(
        _FastMp4Dataset(reject_getitem=True),
        episode_indices=[0, 1],
        mode="local",
        save=True,
        output_dir=jpeg_auto_out,
    )
    assert len(jpeg_auto_streams) == 2
    for stream in jpeg_auto_streams:
        cam_entities = [
            call.args[1]
            for call in stream.log.call_args_list
            if call.args and call.args[0] == "observation.images.right_wrist"
        ]
        assert len(cam_entities) == 3
        assert all(isinstance(ent, rr.EncodedImage) for ent in cam_entities)

    # 3. 验证显式 --display-compressed-images 时本地 MP4 走快速 JPEG 压缩路径。
    monkeypatch.setattr(visualize_dataset, "_ffmpeg_supports_rerun_asset_video", lambda: True)
    _, compressed_streams = _install_mock_recording_streams(monkeypatch)
    comp_out = tmp_path / "comp_out"
    visualize_dataset.visualize_dataset(
        _FastMp4Dataset(reject_getitem=True),
        episode_indices=[0, 1],
        mode="local",
        save=True,
        output_dir=comp_out,
        display_compressed_images=True,
    )
    first_cam_entities = [
        call.args[1]
        for call in compressed_streams[0].log.call_args_list
        if call.args and call.args[0] == "observation.images.right_wrist"
    ]
    assert len(first_cam_entities) == 3
    assert all(isinstance(ent, rr.EncodedImage) for ent in first_cam_entities)

    # 4. 验证快速切片异常时安全清理并回退 DataLoader 路径。
    monkeypatch.setattr(
        visualize_dataset,
        "_remux_mp4_episode_clip",
        Mock(side_effect=RuntimeError("mock remux failure")),
    )
    _, fallback_streams = _install_mock_recording_streams(monkeypatch)
    fb_out = tmp_path / "fb_out"
    fb_saved = visualize_dataset.visualize_dataset(
        _FastMp4Dataset(reject_getitem=False),
        episode_indices=[0, 1],
        batch_size=3,
        num_workers=0,
        mode="local",
        save=True,
        output_dir=fb_out,
    )
    assert fb_saved == [
        fb_out / "crystal_umi_episode_0.rrd",
        fb_out / "crystal_umi_episode_1.rrd",
    ]
    assert len(fallback_streams) >= 2
    fb_cam_entities = [
        call.kwargs["entity"]
        for call in fallback_streams[-1].log.call_args_list
        if call.args and call.args[0] == "observation.images.right_wrist"
    ]
    assert all(isinstance(ent, rr.Image) for ent in fb_cam_entities)


def test_visualize_dataset_rejects_save_with_distant_or_foxglove(tmp_path: Path):
    dataset = _make_vive_dataset(episode_ids=(0,))
    with pytest.raises(ValueError, match="不可与 --mode distant 同时使用"):
        visualize_dataset.visualize_dataset(
            dataset,
            episode_indices=[0],
            mode="distant",
            save=True,
            output_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="仅支持 Rerun 模式"):
        visualize_dataset.visualize_dataset(
            dataset,
            episode_indices=[0],
            display_mode="foxglove",
            save=True,
            output_dir=tmp_path,
        )
    with pytest.raises(SystemExit, match="不可与 --mode distant 同时使用"):
        visualize_dataset.main(
            [str(tmp_path), "--mode", "distant", "--save", "--output-dir", str(tmp_path)]
        )
    with pytest.raises(SystemExit, match="仅支持 Rerun 模式"):
        visualize_dataset.main(
            [str(tmp_path), "--display-mode", "foxglove", "--save", "--output-dir", str(tmp_path)]
        )


def test_write_episode_rrds_fast_failure_preserves_untouched_existing_rrds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    dataset_root = tmp_path / "dataset"
    rel_mp4 = Path("videos/observation.images.right_wrist/chunk-000/file-000.mp4")
    _write_synthetic_h264_mp4(dataset_root / rel_mp4, num_frames=6, fps=30)

    hf_rows = [
        {
            "episode_index": torch.tensor(ep_idx),
            "frame_index": torch.tensor(frame_idx),
            "index": torch.tensor(ep_idx * 2 + frame_idx),
            "timestamp": torch.tensor(frame_idx / 30.0),
        }
        for ep_idx in (0, 1)
        for frame_idx in (0, 1)
    ]

    class _FakeHF:
        def __len__(self) -> int:
            return len(hf_rows)

        def __getitem__(self, key):
            return [row[key] for row in hf_rows] if isinstance(key, str) else hf_rows[key]

    dataset = SimpleNamespace(
        root=dataset_root,
        hf_dataset=_FakeHF(),
        meta=SimpleNamespace(
            root=dataset_root,
            camera_keys=["observation.images.right_wrist"],
            episodes=[
                {"episode_index": 0, "videos/observation.images.right_wrist/from_timestamp": 0.0},
                {"episode_index": 1, "videos/observation.images.right_wrist/from_timestamp": 0.1},
            ],
            get_video_file_path=lambda _ep, _key: rel_mp4,
        ),
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing_ep1 = out_dir / "crystal_umi_episode_1.rrd"
    existing_ep1.write_bytes(b"keep-me")

    def _fake_open_stream(app_id, ep_idx, rrd_path, blueprint, gripper_specs, *, activate_blueprint, tracking):
        rrd_path.write_bytes(b"partial")
        return Mock()

    monkeypatch.setattr(visualize_dataset, "_open_rrd_episode_stream", _fake_open_stream)
    monkeypatch.setattr(
        visualize_dataset,
        "_remux_mp4_episode_clip",
        Mock(side_effect=RuntimeError("remux boom")),
    )

    with pytest.raises(RuntimeError, match="remux boom"):
        visualize_dataset._write_episode_rrds_fast(
            dataset,
            [0, 1],
            target_dir=out_dir,
            app_id="handumi_viz_crystal_umi",
            safe_repo_id="crystal_umi",
            blueprint=Mock(),
            gripper_specs=[],
            video_mode="asset_video",
        )

    assert not (out_dir / "crystal_umi_episode_0.rrd").exists()
    assert existing_ep1.read_bytes() == b"keep-me"


def test_log_mp4_jpeg_does_not_fallback_after_frames_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    mp4_path = tmp_path / "clip.mp4"
    _write_synthetic_h264_mp4(mp4_path, num_frames=8, fps=30)
    monkeypatch.setattr(visualize_dataset, "MAX_INFLIGHT_JPEG_FRAMES", 1)

    log_calls = 0

    def _flaky_log(*args, **kwargs):
        nonlocal log_calls
        log_calls += 1
        if log_calls == 2:
            raise RuntimeError("mid-stream write failure")

    stream = Mock()
    stream.log.side_effect = _flaky_log
    progress = Mock()

    with pytest.raises(RuntimeError, match="mid-stream write failure"):
        visualize_dataset._log_mp4_episode_as_jpeg_frames(
            stream,
            rr,
            camera_key="observation.images.right_wrist",
            mp4_path=mp4_path,
            from_s=0.05,
            frame_seqs=[0, 1, 2],
            timestamps=[0.0, 1 / 30.0, 2 / 30.0],
            progress=progress,
        )

    # 第二帧写入失败后不得回退重扫重复写帧或重复递增进度条。
    assert log_calls == 2
    assert progress.update.call_count == 1


def test_cli_registers_dataset_viz_command():
    assert ("dataset", "viz") in cli.COMMANDS
    assert cli.COMMANDS[("dataset", "viz")].module == "handumi.scripts.visualize_dataset"
