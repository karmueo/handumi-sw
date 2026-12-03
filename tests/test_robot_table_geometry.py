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
    """构造不同鱼眼/针孔模型、独立验收和不共面标签。"""
    umi = dict(intrinsics=[680, 690, 480, 340], distortion=[0.02, -0.01, 0.003, -0.001],
               model="equidistant", resolution=[960, 680])
    wrist = dict(intrinsics=[700, 710, 480, 340], distortion=[0.07, -0.03, 0.002, 0.001, 0.004],
                 model="pinhole", resolution=[960, 680])
    base = _pose([0.26, -0.17, 0.035], [7, -8, 47])
    poses = {0: _pose([0.11, 0.04, 0.03], [1, 2, 12]),
             1: _pose([0.17, 0.07, 0.075], [-7, 10, -62]),
             3: _pose([0.21, 0.045, 0.056], [3, 1, 32]),
             5: _pose([0.16, 0.21, 0.027], [2, -5, -77])}
    tags = {i: dict(size_m=0.042 + i * 0.001) for i in poses}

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
            records.append(dict(group=f"{prefix}{i + 1:02}", T_parent_cam=(np.linalg.inv(table_from_parent) @ table_from_camera).tolist(),
                                corners=corners))
        return records

    return (views("U", umi, np.eye(4), 5, 0), views("R", wrist, base, 5, 2),
            views("V", wrist, base, 4, 4), tags, umi, wrist, base, poses)


def test_recovers_nonlevel_base_and_evaluates_independent_groups(scene):
    """还原倾斜基座，区分标签相对桌面的倾角和相对地图的姿态误差。"""
    hand, robot, held, tags, umi, wrist, expected, poses = scene
    del robot[0]["corners"][0]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    np.testing.assert_allclose(result["baseline"], expected, atol=1e-6)
    np.testing.assert_allclose(result["map"]["5"], np.linalg.inv(poses[0]) @ poses[5], atol=1e-6)
    assert set(result["map"]) == {"0", "1", "3", "5"}
    assert result["wrist_fit_tag_ids"] == [0, 1, 3, 5]

    report = verify_geometry(result, held, tags, wrist)
    assert {row["group"] for row in report["rows"]} == {"V01", "V02", "V03", "V04"}
    assert len(report["baseline_rows"]) == len(report["rows"]) == 16
    assert all(row["distance_mm"] < .001 and row["angle_deg"] < .001 for row in report["rows"])
    for row in report["rows"]:
        expected_tilt = np.degrees(np.arccos(abs(poses[row["tag_id"]][2, 2])))
        assert row["tilt_deg"] == pytest.approx(expected_tilt, abs=.001)
    assert report["center_distance_m"] is None
    json.dumps([result, report], allow_nan=False)


def test_baseline_unavailable_and_new_camera_observations_evaluate_fixed_map(scene):
    """腕侧无锚点时仍可定位；独立腕部偏差反映在报告中。"""
    hand, robot, held, tags, umi, wrist, expected, _ = scene
    for view in robot:
        del view["corners"][0]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    assert result["baseline"] is None
    assert result["wrist_fit_tag_ids"] == [1, 3, 5]
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    for view in held:
        view["corners"][1] = (np.array(view["corners"][1]) + [6, -2]).tolist()
    report = verify_geometry(result, held, tags, wrist)
    assert report["baseline_rows"] == []
    assert max(row["distance_mm"] for row in report["rows"]) > 1.


@pytest.mark.parametrize("failure", ["anchor", "stationary", "bad_corners"])
def test_rejects_unobservable_geometry(scene, failure):
    """无锚点、原地重复曝光和退化锚点角点均不能导出。"""
    hand, robot, _, tags, umi, wrist, _, _ = scene
    if failure == "anchor":
        for view in hand:
            del view["corners"][0]
    elif failure == "stationary":
        robot = [dict(deepcopy(robot[0]), group=f"R{i}") for i in range(4)]
    else:
        for view in hand:
            view["corners"][0] = [[100., 100.]] * 4
    with pytest.raises(ValueError):
        solve_geometry(hand, robot, tags, umi, wrist)


def test_missing_map_tags_are_diagnostic(scene):
    """未建图的腕侧标签无法提供验收位置，指定中心距时指出缺失的 ID。"""
    hand, robot, held, tags, umi, wrist, _, _ = scene
    for view in hand:
        del view["corners"][1]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    held[0]["corners"] = {1: held[0]["corners"][1]}
    report = verify_geometry(result, held, tags, wrist)
    assert report["summary"]["groups"] == ["V02", "V03", "V04"]
    assert any(row["group"] == "V01" and row.get("tag_id") == 1 for row in report["rejected"])
    with pytest.raises(ValueError, match=r"中心距.*1"):
        verify_geometry(result, held, tags, wrist, center_distance_tag_ids=[1, 3])


def test_single_anchor_recovers_base_and_validates_new_poses(scene):
    """单个标签从不同视角还原基座，并可用该标签的独立腕部观测验收。"""
    hand, robot, held, tags, umi, wrist, expected, _ = scene
    tags = {0: tags[0]}
    result = solve_geometry(hand, robot, tags, umi, wrist)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    assert result["wrist_fit_tag_ids"] == [0]
    assert set(result["map"]) == {"0"}
    report = verify_geometry(result, held, tags, wrist)
    assert report["summary"]["groups"] == ["V01", "V02", "V03", "V04"]
    assert report["summary"]["max_abs_dz_mm"] < .001


def test_optional_tags_need_usable_hand_observations(scene):
    """未连到锚点或只有一个手持视角的可选标签，不阻止 ID 0 多视角求解。"""
    hand, robot, _, tags, umi, wrist, expected, _ = scene
    for view in hand:
        del view["corners"][3]
    for view in hand[1:]:
        del view["corners"][5]
    result = solve_geometry(hand, robot, tags, umi, wrist)
    assert set(result["map"]) == {"0", "1"}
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
    result = solve_geometry(hand + isolated, robot, tags, umi, wrist)
    assert "5" not in result["map"]
    assert any(row.get("tag_id") == 5 and "共视" in row["reason"]
               for row in result["diagnostics"]["rejected_umi"])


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
    held[0]["corners"] = {1: pixels.reshape(4, 2)}
    report = verify_geometry(result, held[:1], tags, wrist)
    if valid:
        assert len(report["rows"]) == 1
    else:
        assert report["rows"] == []
        assert any("歧义" in row["reason"] for row in report["rejected"])


def test_reports_maxima_for_same_observations_in_both_solutions(scene):
    """用相同的独立测量分别汇总两种解法的全桌最大偏差。"""
    hand, robot, held, tags, umi, wrist, _, _ = scene
    result = solve_geometry(hand, robot, tags, umi, wrist)
    drifted = np.array(result["baseline"])
    drifted[:3, 3] += [0.002, -0.001, -0.006]
    result["baseline"] = drifted.tolist()
    report = verify_geometry(result, held, tags, wrist)
    assert report["summary"]["max_distance_mm"] < 0.001
    assert report["baseline_summary"]["max_abs_dz_mm"] == pytest.approx(6., abs=.001)
    assert report["baseline_summary"]["max_distance_mm"] == pytest.approx(np.sqrt(41.), abs=.001)
    assert report["baseline_summary"]["max_angle_deg"] < .001


def test_configured_anchor_and_nonanchor_distance_pair(scene):
    """更换标签编号后以 5 建图，用两个非锚点标签核对尺度。"""
    hand, robot, held, tags, umi, wrist, expected, poses = scene
    ids = {0: 5, 1: 4, 3: 3, 5: 2}
    tags = {ids[tag]: spec for tag, spec in tags.items()}
    for view in hand + robot + held:
        view["corners"] = {ids[tag]: pixels for tag, pixels in view["corners"].items()}
    result = solve_geometry(hand, robot, tags, umi, wrist, anchor_tag_id=5)
    np.testing.assert_allclose(result["T_table_base"], expected, atol=1e-6)
    np.testing.assert_allclose(result["baseline"], expected, atol=1e-6)
    np.testing.assert_equal(result["map"]["5"], np.eye(4))
    assert result["wrist_fit_tag_ids"] == [2, 3, 4, 5]
    report = verify_geometry(result, held, tags, wrist, center_distance_tag_ids=[4, 2])
    assert {row["tag_id"] for row in report["rows"]} == {2, 3, 4, 5}
    assert report["center_distance_m"] == pytest.approx(np.linalg.norm(poses[1][:3, 3] - poses[5][:3, 3]))
