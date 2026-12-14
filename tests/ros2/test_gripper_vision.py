"""验证遥操双标签局部搜索、原图坐标恢复及漏检回退。"""

import runpy
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from handumi.grippers.aruco import GripperOpennessEstimator


def _estimator() -> GripperOpennessEstimator:
    """构造测试相机，标定搜索范围为图像中央的 80%。"""
    return GripperOpennessEstimator(
        np.array([[600, 0, 400], [0, 600, 300], [0, 0, 1]], dtype=float),
        np.zeros(4),
        20,
        160,
        roi_ratios=(0.1, 0.1, 0.9, 0.9),
    )


def _frame(left: int, right: int | None) -> np.ndarray:
    """在给定横坐标（像素）生成一对标签，可选择遮挡右指。"""
    gray = np.full((600, 800), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for tag, x in enumerate((left, right)):
        if x is not None:
            gray[270:330, x:x + 60] = cv2.aruco.generateImageMarker(dictionary, tag, 60)
    return gray


def test_worker_distinguishes_decode_failure_from_missing_tags() -> None:
    """坏帧不计入相机出图，标签被遮挡仍算出图，后续正常帧能恢复开度。"""
    script = Path(__file__).resolve().parents[2] / "ros2/src/umi_teleop/scripts/gripper_worker.py"
    opening = runpy.run_path(str(script))["_frame_opening"]
    detector = _estimator()
    assert opening(b"", detector) == -2.0
    assert opening(b"broken jpeg", detector) == -2.0
    ok, missed = cv2.imencode(".jpg", _frame(300, None))
    assert ok and opening(missed.tobytes(), detector) == -1.0
    ok, valid = cv2.imencode(".jpg", _frame(300, 430))
    assert ok and 0.0 <= opening(valid.tobytes(), detector) <= 1.0


def test_local_search_and_same_frame_recovery():
    """缩小范围后仍使用原图坐标，单指移出窗口时同帧回退且不打断平滑。"""
    tracked, baseline = _estimator(), _estimator()
    initial = _frame(300, 430)
    moved = _frame(300, 615)
    with patch.object(tracked, "_detect_corners", wraps=tracked._detect_corners) as detect:
        for frame in (initial, initial, moved):
            result = tracked.estimate(frame, track_roi=True)
            assert result is not None
            assert result == baseline.estimate(frame)
        full, local, retry_local, retry_full = [
            call.args[1] for call in detect.call_args_list if call.args[0].shape == moved.shape
        ]
        assert full == retry_full == (80, 60, 720, 540)
        assert local == retry_local
        assert full[0] < local[0] < local[2] < full[2]
        assert full[1] < local[1] < local[3] < full[3]
        assert detect.call_args_list[-1].args[0] is moved


def test_missing_tag_clears_search_and_smoothing():
    """确实漏检时不复用上次开度，恢复后重新从标定范围搜索。"""
    detector = _estimator()
    assert detector.estimate(_frame(300, 430), track_roi=True) is not None
    assert detector.estimate(_frame(300, None), track_roi=True) is None
    assert detector.last_detected_marker_count == 1
    with patch.object(detector, "_detect_corners", wraps=detector._detect_corners) as detect:
        result = detector.estimate(_frame(150, 630), track_roi=True)
        assert result is not None and result.openness == result.raw_openness
        assert detect.call_count == 1
        assert detect.call_args.args[1] == (80, 60, 720, 540)

def test_tracking_recovers_both_tags_from_same_frame() -> None:
    """模拟局部单指漏检，在补边图中找回双标签并验证原图坐标和开度。"""
    detector = _estimator()
    image = _frame(300, 430)
    initial = detector.estimate(image, track_roi=True)
    assert initial is not None
    moved = _frame(310, 420)
    detect = detector._detect_corners

    def miss_original(gray: np.ndarray, roi: tuple) -> dict:
        """只在原图上隐藏右指，确保补边复检生效。"""
        found = detect(gray, roi)
        if gray is moved:
            found.pop(1, None)
        return found

    with patch.object(detector, "_detect_corners", side_effect=miss_original):
        recovered = detector.estimate(moved, track_roi=True)
    expected = _estimator().estimate(moved)
    assert recovered is not None and expected is not None
    assert recovered.left_center == expected.left_center
    assert recovered.right_center == expected.right_center
    assert recovered.raw_openness == expected.raw_openness
    assert recovered.openness != initial.openness


def test_tracking_retries_half_size_without_accepting_clipped_tags() -> None:
    """半尺寸复检正确还原奇数窗口坐标，裁断的标签不能被补边伪造。"""
    detector = _estimator()
    image = _frame(300, 430)
    detect = detector._detect_corners

    def only_small(gray: np.ndarray, roi: tuple) -> dict:
        """模拟原尺寸漏检，只允许半尺寸图像成功。"""
        return detect(gray, roi) if gray.shape[1] < 250 else {}

    with patch.object(detector, "_detect_corners", side_effect=only_small):
        corners = detector._retry_tracking(image, (235, 201, 546, 402))
    assert set(corners) == {0, 1}
    np.testing.assert_allclose(corners[0].mean(axis=0), [329.5, 299.5], atol=1)
    np.testing.assert_allclose(corners[1].mean(axis=0), [459.5, 299.5], atol=1)
    assert detector._retry_tracking(image, (235, 201, 487, 402)) == {}
