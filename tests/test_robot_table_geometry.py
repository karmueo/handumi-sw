"""用独立投影的散贴标签场景验证 RM75B 多视角标定。"""

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handumi.calibration.robot_table_geometry import solve_geometry, verify_geometry


def _pose(xyz, angles):
    """由米制平移和度制 XYZ 欧拉角生成场景真值。"""
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    matrix[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    return matrix


@pytest.fixture
def scene():
    """构造不同鱼眼/针孔模型、独立留出和不共面标签。"""
    umi = dict(intrinsics=[680, 690, 480, 340], distortion=[0.02, -0.01, 0.003, -0.001],
               model="equidistant", resolution=[960, 680])
    wrist = dict(intrinsics=[700, 710, 480, 340], distortion=[0.07, -0.03, 0.002, 0.001, 0.004],
                 model="pinhole", resolution=[960, 680])
    base = _pose([0.26, -0.17, 0.035], [7, -8, 47])
    poses = {0: _pose([0.11, 0.04, 0.03], [1, 2, 12]),
             1: _pose([0.17, 0.07, 0.075], [-7, 10, -62]),
             3: _pose([0.21, 0.045, 0.056], [3, 1, 32]),
             5: _pose([0.16, 0.21, 0.027], [2, -5, -77])}
    tags = {i: dict(size_m=0.042 + i * 0.001, role="holdout" if i == 1 else "fit")
            for i in poses}

    def views(prefix, camera, table_from_parent, count, offset):
        """从已知相机和标签位姿按检测器编码顺序投影原图四角。"""
        records = []
        fx, fy, cx, cy = camera["intrinsics"]
        intrinsics = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        distortion = np.array(camera["distortion"])
        for i in range(count):
            angle = np.pi * (i + offset) / 4
            table_from_camera = _pose(
                [0.155 + 0.11*np.cos(angle), 0.12 + 0.12*np.sin(angle), 0.57 + 0.02*i],
                [165 + 14*np.sin(angle), 9*np.cos(angle), 18 + 7*i],
            )
            corners = {}
            for tag, tag_pose in poses.items():
                points = tags[tag]["size_m"]/2 * np.array(
                    [[-1, 1, 0.], [1, 1, 0.], [1, -1, 0.], [-1, -1, 0.]]
                )
                camera_from_tag = np.linalg.inv(table_from_camera) @ tag_pose
                rvec, _ = cv2.Rodrigues(camera_from_tag[:3, :3])
                project = cv2.fisheye.projectPoints if camera["model"] == "equidistant" else cv2.projectPoints
                pixels, _ = project(points.reshape(-1, 1, 3), rvec, camera_from_tag[:3, 3],
                                    intrinsics, distortion)
                corners[tag] = pixels.reshape(4, 2).tolist()
            records.append(dict(group=f"{prefix}{i + 1:02}", region="pick" if i % 2 else "place",
                                T_parent_cam=(np.linalg.inv(table_from_parent) @ table_from_camera).tolist(),
                                corners=corners))
        return records

    return (views("U", umi, np.eye(4), 5, 0), views("R", wrist, base, 5, 2),
            views("V", wrist, base, 4, 4), tags, umi, wrist, base, poses)


def test_recovers_nonlevel_base_and_evaluates_independent_groups(scene):
    """非平基座和倾斜标签可还原，并按相同留出组比较两种方法。"""
    hand, robot, held, tags, umi, wrist, expected, poses = scene
    del robot[0]["corners"][0]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    np.testing.assert_allclose(result["baseline"], expected, atol=1e-6)
    np.testing.assert_allclose(result["map"]["5"], np.linalg.inv(poses[0]) @ poses[5], atol=1e-6)
    assert set(result["map"]) == {"0", "3", "5"}

    report = verify_geometry(result, hand, held, tags, umi, wrist)
    assert {row["group"] for row in report["rows"]} == {"V01", "V02", "V03", "V04"}
    assert len(report["baseline_rows"]) == len(report["rows"]) == 4
    assert all(row["distance_mm"] < .001 and row["angle_deg"] < .001 for row in report["rows"])
    assert report["center_distance_m"] == pytest.approx(np.linalg.norm(poses[1][:3, 3] - poses[0][:3, 3]))
    json.dumps([result, report], allow_nan=False)


def test_baseline_unavailable_and_heldout_corners_do_not_change_fit(scene):
    """腕侧无 ID 0 仍能定位；修改 ID 1 仅影响独立验收。"""
    hand, robot, held, tags, umi, wrist, expected, _ = scene
    for view in robot:
        del view["corners"][0]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    assert result["baseline"] is None
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    for view in hand + robot:
        view["corners"][1] = (np.array(view["corners"][1]) + [6, -2]).tolist()
    changed = solve_geometry(hand, robot, tags, umi, wrist)
    assert changed == result
    report = verify_geometry(changed, hand, held, tags, umi, wrist)
    assert report["baseline_rows"] == []
    assert max(row["distance_mm"] for row in report["rows"]) > 1.


@pytest.mark.parametrize("failure", ["anchor", "disconnected", "stationary", "bad_corners"])
def test_rejects_unobservable_geometry(scene, failure):
    """无锚点、无连通共视、原地重复曝光和退化角点均不能导出。"""
    hand, robot, _, tags, umi, wrist, _, _ = scene
    if failure == "anchor":
        for view in hand:
            del view["corners"][0]
    elif failure == "disconnected":
        left = deepcopy(hand)
        for view in hand:
            del view["corners"][5]
        for view in left:
            view["corners"] = {5: view["corners"][5]}
        hand += left
    elif failure == "stationary":
        robot = [dict(deepcopy(robot[0]), group=f"R{i}") for i in range(4)]
    else:
        for view in hand:
            view["corners"][0] = [[100., 100.]] * 4
    with pytest.raises(ValueError):
        solve_geometry(hand, robot, tags, umi, wrist, require_multitag=True)


def test_missing_holdout_is_diagnostic(scene):
    """未观测到留出标签的独立姿态不能产生虚假的验收记录。"""
    hand, robot, held, tags, umi, wrist, _, _ = scene
    result = solve_geometry(hand, robot, tags, umi, wrist)
    del held[0]["corners"][1]
    report = verify_geometry(result, hand, held, tags, umi, wrist)
    assert len(report["rows"]) == 3
    assert any(row["group"] == "V01" for row in report["rejected"])


def test_single_fit_anchor_recovers_base_and_unzoned_holdouts(scene):
    """单个求解锚点从不同视角还原基座，独立 V 组使用全体组的误差汇总。"""
    hand, robot, held, tags, umi, wrist, expected, _ = scene
    tags = {tag: tags[tag] for tag in (0, 1)}
    result = solve_geometry(hand, robot, tags, umi, wrist)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    assert result["wrist_fit_tag_ids"] == [0]
    assert set(result["map"]) == {"0"}
    for view in held:
        del view["region"]
    report = verify_geometry(result, hand, held, tags, umi, wrist)
    assert report["summary"]["groups"] == ["V01", "V02", "V03", "V04"]
    assert report["summary"]["max_abs_dz_mm"] < .001
    assert "regions" not in report


def test_optional_tags_need_usable_hand_observations(scene):
    """未连到锚点或只有一个手持视角的可选标签，不阻止 ID 0 多视角求解。"""
    hand, robot, _, tags, umi, wrist, expected, _ = scene
    for view in hand:
        del view["corners"][3]
    for view in hand[1:]:
        del view["corners"][5]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    assert set(result["map"]) == {"0"}
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    assert {row["tag_id"] for row in result["diagnostics"]["rejected_umi"]} >= {3, 5}


def test_disconnected_optional_tag_is_excluded_from_both_residual_reports(scene):
    """从独立的手持帧得到但未连到锚点的标签，其腕侧观测也应记为剔除。"""
    hand, robot, _, tags, umi, wrist, expected, _ = scene
    isolated = deepcopy(hand)
    for view in isolated:
        view["corners"] = {5: view["corners"][5]}
    for view in hand:
        del view["corners"][5]
    result = solve_geometry(hand + isolated, robot, tags, umi, wrist)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    diagnostics = result["diagnostics"]
    assert 5 not in {row["tag_id"] for row in diagnostics["umi"] + diagnostics["wrist"]}
    assert {row["group"] for row in diagnostics["rejected_wrist"] if row.get("tag_id") == 5} == {
        view["group"] for view in robot
    }


def test_invalid_detection_cannot_create_a_covisibility_edge(scene):
    """相同帧中现场误检出的退化四角不能连接本来孤立的散贴标签。"""
    hand, robot, _, tags, umi, wrist, _, _ = scene
    isolated = deepcopy(hand)
    for view in hand:
        del view["corners"][5]
    for view in isolated:
        view["corners"] = {5: view["corners"][5], 0: [[90., 82.]] * 4}
    with pytest.raises(ValueError, match="共视"):
        solve_geometry(hand + isolated, robot, tags, umi, wrist, require_multitag=True)


@pytest.mark.parametrize("distance,tilt,valid", [(0.45, 180, True), (1.6, 165, False)])
def test_normal_view_and_indistinguishable_planar_solutions(scene, distance, tilt, valid):
    """支持正俯视；远距离导致两种姿态同样符合像素时拒绝该单组验收。"""
    hand, robot, held, tags, umi, wrist, _, _ = scene
    result = solve_geometry(hand, robot, tags, umi, wrist)
    camera_tag = _pose([0.03, 0., distance], [tilt, 0., 0.])
    size = tags[1]["size_m"] / 2
    points = size * np.array([[-1, 1, 0.], [1, 1, 0.], [1, -1, 0.], [-1, -1, 0.]])
    intrinsics = np.array([[700., 0., 480.], [0., 710., 340.], [0., 0., 1.]])
    rvec, _ = cv2.Rodrigues(camera_tag[:3, :3])
    pixels, _ = cv2.projectPoints(points, rvec, camera_tag[:3, 3], intrinsics, np.array(wrist["distortion"]))
    held[0]["corners"][1] = pixels.reshape(4, 2)
    report = verify_geometry(result, hand, held[:1], tags, umi, wrist)
    if valid:
        assert len(report["rows"]) == 1
    else:
        assert report["rows"] == []
        assert any("歧义" in row["reason"] for row in report["rejected"])


def test_reports_region_maxima_for_same_holdout_in_both_solutions(scene):
    """用相同的独立测量分别汇总两种解法的分区最大偏差。"""
    hand, robot, held, tags, umi, wrist, _, _ = scene
    result = solve_geometry(hand, robot, tags, umi, wrist)
    drifted = np.array(result["baseline"])
    drifted[:3, 3] += [0.002, -0.001, -0.006]
    result["baseline"] = drifted.tolist()
    report = verify_geometry(result, hand, held, tags, umi, wrist)
    for zone in ("pick", "place"):
        assert report["regions"][zone]["max_distance_mm"] < 0.001
        assert report["baseline_regions"][zone]["max_abs_dz_mm"] == pytest.approx(6., abs=.001)
        assert report["baseline_regions"][zone]["max_distance_mm"] == pytest.approx(np.sqrt(41.), abs=.001)
        assert report["baseline_regions"][zone]["max_angle_deg"] < .001
