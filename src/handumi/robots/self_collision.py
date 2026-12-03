"""构建保守自碰撞包络，并验证姿态及关节插值运动。"""

from __future__ import annotations

from collections import OrderedDict
import itertools
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import numpy as np
import pyroki as pk
import trimesh

from handumi.cache import cache_root

# 浮点运算及网格读取误差的保守余量，单位米。
_GEOMETRY_PADDING = 1e-5
_NUMERIC_PADDING = 1e-6
COLLISION_VALIDATION_VERSION = "rm75b-mesh-swept-v4-prismatic"
GRIPPER_BOX_VALIDATION_VERSION = "rm75b-gripper-box-swept-v2-prismatic"


@jdc.pytree_dataclass
class ColumnBoxCollision:
    """每个网格的柱状分片由局部轴对齐盒包围，用 SAT 投影计算间距下界。"""

    num_links: jdc.Static[int]
    link_names: jdc.Static[tuple[str, ...]]
    active_idx_i: jdc.Static[tuple[int, ...]]
    active_idx_j: jdc.Static[tuple[int, ...]]
    centers: jax.Array
    half_extents: jax.Array
    geom_links: jax.Array
    pair_i: jax.Array
    pair_j: jax.Array
    pair_link: jax.Array

    def compute_self_collision_distance(self, robot, q):
        """返回每个有效连杆对的保守间距下界，可供 IK 与运动认证共享。"""
        poses = robot.forward_kinematics(q)
        rotations = jaxlie.SO3(poses[..., :4]).as_matrix()
        translations = poses[..., 4:]
        box_rotations = rotations[self.geom_links]
        box_centers = jnp.einsum("nij,nj->ni", box_rotations, self.centers) + translations[self.geom_links]
        ia = jnp.asarray(self.active_idx_i)
        ib = jnp.asarray(self.active_idx_j)
        axes_a = jnp.swapaxes(rotations[ia], -1, -2)
        axes_b = jnp.swapaxes(rotations[ib], -1, -2)
        cross = jnp.cross(axes_a[:, :, None, :], axes_b[:, None, :, :]).reshape((-1, 9, 3))
        axes = jnp.concatenate([axes_a, axes_b, cross], axis=1)
        norms_squared = jnp.sum(jnp.square(axes), axis=-1)
        norms = jnp.sqrt(jnp.maximum(norms_squared, 1e-12))
        axes = axes / norms[..., None]
        per_pair_axes = axes[self.pair_link]
        delta = box_centers[self.pair_j] - box_centers[self.pair_i]
        projected = jnp.abs(jnp.einsum("pai,pi->pa", per_pair_axes, delta))
        basis_a = box_rotations[self.pair_i]
        basis_b = box_rotations[self.pair_j]
        dot_a = jnp.abs(jnp.einsum("pik,pai->pka", basis_a, per_pair_axes))
        dot_b = jnp.abs(jnp.einsum("pik,pai->pka", basis_b, per_pair_axes))
        radii_a = jnp.einsum("pk,pka->pa", self.half_extents[self.pair_i], dot_a)
        radii_b = jnp.einsum("pk,pka->pa", self.half_extents[self.pair_j], dot_b)
        gaps = projected - radii_a - radii_b
        gaps = jnp.where(norms_squared[self.pair_link] > 1e-12, gaps, -1e6)
        box_distances = jnp.max(gaps, axis=1)
        return jax.ops.segment_min(box_distances, self.pair_link, num_segments=len(self.active_idx_i))


def _column_boxes(mesh, divisions: int):
    """以局部 Y/Z 平面裁剪三角面，每一柱分片用局部轴盒完整覆盖。"""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.size == 0 or faces.size == 0 or not np.isfinite(vertices).all():
        raise ValueError("RM75B collision mesh is empty or non-finite")
    # 两个切割方向及盒轴均使用局部坐标，第三轴贯穿整个几何。
    axes = np.eye(3)
    edges = [np.linspace(vertices[:, i].min(), vertices[:, i].max(), divisions + 1) for i in (1, 2)]
    boxes = []
    for lo, hi in zip(edges[0][:-1], edges[0][1:]):
        v1, f1, _ = trimesh.intersections.slice_faces_plane(vertices, faces, axes[1], axes[1] * (lo - 1e-8))
        v2, f2, _ = trimesh.intersections.slice_faces_plane(v1, f1, -axes[1], axes[1] * (hi + 1e-8))
        if not len(f2):
            continue
        for lo2, hi2 in zip(edges[1][:-1], edges[1][1:]):
            v3, f3, _ = trimesh.intersections.slice_faces_plane(v2, f2, axes[2], axes[2] * (lo2 - 1e-8))
            v4, f4, _ = trimesh.intersections.slice_faces_plane(v3, f3, -axes[2], axes[2] * (hi2 + 1e-8))
            if not len(f4):
                continue
            points = v4[np.unique(f4)]
            lower, upper = points.min(axis=0), points.max(axis=0)
            boxes.append(((lower + upper) / 2, (upper - lower) / 2 + _GEOMETRY_PADDING))
    if not boxes:
        raise ValueError("RM75B collision mesh produced no conservative boxes")
    return boxes


_BOX_CACHE_VERSION = 1
_DISTANCES_LOCK = threading.Lock()
_BOUND_DISTANCES_CACHE: OrderedDict[tuple[int, int], tuple[Any, Any, Any]] = OrderedDict()


@jdc.jit
def _self_collision_distances(robot, model, q):
    """共享 JIT 内核：计算自碰撞包络连杆对距离下界。"""
    return model.compute_self_collision_distance(robot, q)


def _get_bound_distances(robot: Any, model: Any):
    """返回闭包捕获常量几何的单参数 JIT 距离函数，避免高频 PyTree 展平竞争 GIL。"""
    if not isinstance(robot, pk.Robot):
        return lambda q: _self_collision_distances(robot, model, q)
    key = (id(robot), id(model))
    with _DISTANCES_LOCK:
        entry = _BOUND_DISTANCES_CACHE.get(key)
        if entry is not None and entry[0] is robot and entry[1] is model:
            _BOUND_DISTANCES_CACHE.move_to_end(key)
            return entry[2]

        @jax.jit
        def _bound_distances(q: jax.Array):
            return model.compute_self_collision_distance(robot, q)

        _BOUND_DISTANCES_CACHE[key] = (robot, model, _bound_distances)
        _BOUND_DISTANCES_CACHE.move_to_end(key)
        while len(_BOUND_DISTANCES_CACHE) > 32:
            _BOUND_DISTANCES_CACHE.popitem(last=False)
        return _bound_distances


def _collision_box_cache_path(cache_key: str | None) -> Path | None:
    """生成碰撞盒持久化缓存路径；禁用磁盘缓存或未传键时返回 None。"""
    if not cache_key:
        return None
    root = cache_root()
    if root is None:
        return None
    safe_key = "".join(ch for ch in cache_key if ch.isalnum() or ch in ("-", "_", "."))
    if not safe_key:
        return None
    return root / "collision_boxes" / f"v{_BOX_CACHE_VERSION}-{safe_key}.npz"


def _load_cached_column_boxes(cache_key: str | None) -> ColumnBoxCollision | None:
    """尝试读取并校验磁盘缓存的柱状碰撞盒模型。"""
    path = _collision_box_cache_path(cache_key)
    if path is None or not path.is_file():
        return None
    required = (
        "num_links",
        "link_names",
        "active_idx_i",
        "active_idx_j",
        "centers",
        "half_extents",
        "geom_links",
        "pair_i",
        "pair_j",
        "pair_link",
    )
    try:
        with np.load(path, allow_pickle=False) as archive:
            if any(name not in archive.files for name in required):
                return None
            centers = np.asarray(archive["centers"], dtype=np.float32)
            half_extents = np.asarray(archive["half_extents"], dtype=np.float32)
            if (
                centers.ndim != 2
                or half_extents.shape != centers.shape
                or not len(centers)
                or not np.isfinite(centers).all()
                or not np.isfinite(half_extents).all()
            ):
                return None
            return ColumnBoxCollision(
                num_links=int(archive["num_links"].item()),
                link_names=tuple(str(item) for item in archive["link_names"].tolist()),
                active_idx_i=tuple(int(item) for item in archive["active_idx_i"].tolist()),
                active_idx_j=tuple(int(item) for item in archive["active_idx_j"].tolist()),
                centers=jnp.asarray(centers, dtype=jnp.float32),
                half_extents=jnp.asarray(half_extents, dtype=jnp.float32),
                geom_links=jnp.asarray(archive["geom_links"]),
                pair_i=jnp.asarray(archive["pair_i"]),
                pair_j=jnp.asarray(archive["pair_j"]),
                pair_link=jnp.asarray(archive["pair_link"]),
            )
    except Exception:
        return None


def _store_cached_column_boxes(cache_key: str | None, model: ColumnBoxCollision) -> None:
    """以原子替换方式持久化柱状碰撞盒模型，写失败静默跳过。"""
    path = _collision_box_cache_path(cache_key)
    if path is None:
        return
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".pending-", suffix=".npz", delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.savez(
                handle,
                num_links=np.asarray([model.num_links], dtype=np.int64),
                link_names=np.asarray(model.link_names),
                active_idx_i=np.asarray(model.active_idx_i, dtype=np.int64),
                active_idx_j=np.asarray(model.active_idx_j, dtype=np.int64),
                centers=np.asarray(model.centers, dtype=np.float32),
                half_extents=np.asarray(model.half_extents, dtype=np.float32),
                geom_links=np.asarray(model.geom_links),
                pair_i=np.asarray(model.pair_i),
                pair_j=np.asarray(model.pair_j),
                pair_link=np.asarray(model.pair_link),
            )
        os.replace(temporary, path)
    except OSError:
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_rm75b_collision_model(urdf, *, cache_key: str | None = None):
    """构建覆盖原始网格的柱状盒集合，保留所有非邻接危险连杆对。"""
    from pyroki._robot_urdf_parser import RobotURDFParser

    cached = _load_cached_column_boxes(cache_key)
    if cached is not None:
        return cached

    assembly = ("gripper_link", "gripper_left_finger_link", "gripper_right_finger_link")
    missing = [name for name in assembly if name not in urdf.link_map]
    if missing:
        raise ValueError(f"RM75B collision geometry missing links: {missing}")
    _, info = RobotURDFParser.parse(urdf)
    names = info.names
    boxes = []
    counts = []
    for name in names:
        mesh = pk.collision.RobotCollision._get_trimesh_collision_geometries(urdf, name)
        pieces = _column_boxes(mesh, 8 if name in {"Link6", "gripper_link"} else 4)
        boxes.extend(pieces)
        counts.append(len(pieces))
    ignore = tuple(itertools.combinations(assembly, 2))
    link_i, link_j = pk.collision.RobotCollision._compute_collision_pair_indices(names, urdf, ignore, True)
    geom_i, geom_j = pk.collision.RobotCollision._compute_collision_pair_indices(names, urdf, ignore, True, np.asarray(counts))
    geom_links = np.repeat(np.arange(len(names)), counts)
    link_index = {(a, b): i for i, (a, b) in enumerate(zip(link_i, link_j))}
    pairs = np.asarray([link_index[(geom_links[a], geom_links[b])] for a, b in zip(geom_i, geom_j)])
    model = ColumnBoxCollision(
        num_links=len(names), link_names=names, active_idx_i=link_i, active_idx_j=link_j,
        centers=jnp.asarray(np.asarray([b[0] for b in boxes]), dtype=jnp.float32),
        half_extents=jnp.asarray(np.asarray([b[1] for b in boxes]), dtype=jnp.float32),
        geom_links=jnp.asarray(geom_links), pair_i=jnp.asarray(geom_i), pair_j=jnp.asarray(geom_j),
        pair_link=jnp.asarray(pairs),
    )
    _store_cached_column_boxes(cache_key, model)
    return model


def build_rm75b_gripper_box_model(urdf, *, cache_key: str | None = None):
    """合并夹爪完整开合行程的网格包络为一个盒，并与非邻接机械臂盒配对。"""
    from pyroki._robot_urdf_parser import RobotURDFParser

    cached = _load_cached_column_boxes(cache_key)
    if cached is not None:
        return cached

    _, info = RobotURDFParser.parse(urdf)
    names = info.names
    assembly = ("gripper_link", "gripper_left_finger_link", "gripper_right_finger_link")
    original_cfg = np.asarray(urdf.cfg, dtype=np.float64).copy()
    vertices = []
    try:
        for name in assembly:
            mesh = pk.collision.RobotCollision._get_trimesh_collision_geometries(urdf, name)
            joint = next((item for item in urdf.robot.joints if item.child == name), None)
            values = [0.0]
            if (
                joint is not None
                and joint.type == "prismatic"
                and joint.limit is not None
            ):
                # 平移关节在两端之间线性运动，端点包络即可覆盖整个行程。
                values = [float(joint.limit.lower), float(joint.limit.upper)]
            for value in dict.fromkeys(values):
                if joint is not None and joint.name in urdf.actuated_joint_names:
                    cfg = original_cfg.copy()
                    cfg[urdf.actuated_joint_names.index(joint.name)] = value
                    urdf.update_cfg(cfg)
                transform = urdf.get_transform(name, "gripper_link")
                vertices.append(
                    np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3]
                )
    finally:
        # 构建只读包络，不改变调用方当前关节配置。
        urdf.update_cfg(original_cfg)
    points = np.concatenate(vertices)
    if not np.isfinite(points).all() or not len(points):
        raise ValueError("RM75B gripper collision geometry is missing or invalid")
    lower, upper = points.min(axis=0), points.max(axis=0)
    grip_index = names.index("gripper_link")
    parent = next(j.parent for j in urdf.robot.joints if j.child == "gripper_link")
    boxes = []
    geom_links = []
    for link, name in enumerate(names):
        if name in assembly or name == parent:
            continue
        mesh = pk.collision.RobotCollision._get_trimesh_collision_geometries(urdf, name)
        pieces = _column_boxes(mesh, 8 if name == "Link6" else 4)
        boxes.extend(pieces)
        geom_links.extend([link] * len(pieces))
    boxes.append(((lower + upper) / 2, (upper - lower) / 2 + _GEOMETRY_PADDING))
    centers = np.asarray([box[0] for box in boxes])
    extents = np.asarray([box[1] for box in boxes])
    geom_links = np.asarray([*geom_links, grip_index])
    # 忽略 gripper_link 的直接固定父连杆，其余机械臂均参与检测。
    arms = [i for i, name in enumerate(names) if name not in assembly and name != parent]
    li, lj, gi, gj, pair = [], [], [], [], []
    for arm in arms:
        indices = np.flatnonzero(geom_links == arm)
        if not len(indices):
            raise ValueError(f"Missing arm collision geometry: {names[arm]}")
        li.append(arm)
        lj.append(grip_index)
        gi.extend(indices.tolist())
        gj.extend([len(geom_links) - 1] * len(indices))
        pair.extend([len(li) - 1] * len(indices))
    model = ColumnBoxCollision(
        num_links=len(names), link_names=names, active_idx_i=tuple(li), active_idx_j=tuple(lj),
        centers=jnp.asarray(centers, dtype=jnp.float32), half_extents=jnp.asarray(extents, dtype=jnp.float32),
        geom_links=jnp.asarray(geom_links), pair_i=jnp.asarray(gi), pair_j=jnp.asarray(gj),
        pair_link=jnp.asarray(pair),
    )
    _store_cached_column_boxes(cache_key, model)
    return model


@dataclass(frozen=True)
class CollisionResult:
    """记录最小间距及对应连杆；无法证明安全时 safe 为假。"""

    safe: bool
    distance: float
    links: tuple[str, str]
    reason: str


class CollisionChecker:
    """先用盒体下界筛查，再用三角表面复核姿态及连续运动。"""

    def __init__(self, robot, model, urdf, margin: float, max_depth: int = 12):
        """准备姿态距离函数和全链长上界，长度单位为米。"""
        self.robot = robot
        self.model = model
        self.margin = float(margin)
        self.max_depth = max_depth
        # 仅复用此检查器生命周期内完全相同运动段的成功证明与单点粗距离。
        self._segment_proofs = {}
        self._pose_distances: dict[bytes, np.ndarray] = {}
        self.indices_i = np.asarray(model.active_idx_i, dtype=int)
        self.indices_j = np.asarray(model.active_idx_j, dtype=int)
        if not len(self.indices_i):
            raise ValueError("Self-collision model contains no active link pairs")
        self._distances = _get_bound_distances(robot, model)
        # 逐对运动界：旋转关节按连杆网格半径估算，平移关节按实际位移计。
        joint_by_name = {joint.name: joint for joint in urdf.robot.joints}
        # 连杆对在共同祖先处的整体运动不改变其相对距离。
        by_child = {joint.child: joint for joint in urdf.robot.joints}
        joint_indices = {name: i for i, name in enumerate(robot.joints.actuated_names)}
        self._meshes = {}
        self._triangles = {}
        self._trees = {}
        self._representatives = {}
        self._pair_cache = [[] for _ in self.indices_i]
        paths = {}
        for name in model.link_names:
            mesh = pk.collision.RobotCollision._get_trimesh_collision_geometries(urdf, name)
            if mesh.is_empty or not np.isfinite(mesh.vertices).all():
                raise ValueError(f"Missing or invalid collision mesh: {name}")
            self._meshes[name] = mesh
            self._triangles[name] = np.asarray(mesh.triangles, dtype=np.float64)
            path = []
            child = name
            while child in by_child:
                joint = by_child[child]
                path.append(joint)
                child = joint.parent
            paths[name] = path
        self._pair_motion_scales = []
        self._rotation_pairs = {}
        for pair_index, (i, j) in enumerate(zip(self.indices_i, self.indices_j)):
            names = (model.link_names[i], model.link_names[j])
            pair_paths = (paths[names[0]], paths[names[1]])
            shared = {joint.name for joint in pair_paths[0]} & {joint.name for joint in pair_paths[1]}
            scales = np.zeros(len(joint_indices), dtype=np.float64)
            for name, path in zip(names, pair_paths):
                radius = float(np.linalg.norm(self._meshes[name].vertices, axis=1).max())
                for joint in path:
                    if joint.name in joint_indices:
                        model_joint = joint_by_name[joint.name]
                        is_prismatic = model_joint.type == "prismatic"
                        axis_norm = 1.0
                        travel = 0.0
                        if is_prismatic:
                            axis = (
                                np.asarray([1.0, 0.0, 0.0])
                                if model_joint.axis is None
                                else np.asarray(model_joint.axis, dtype=np.float64)
                            )
                            axis_norm = float(np.linalg.norm(axis))
                            if model_joint.limit is None:
                                raise ValueError(
                                    f"{joint.name}: prismatic collision motion bound "
                                    "requires finite limits"
                                )
                            travel = axis_norm * max(
                                abs(float(model_joint.limit.lower)),
                                abs(float(model_joint.limit.upper)),
                            )
                        if joint.name not in shared:
                            scales[joint_indices[joint.name]] = max(
                                scales[joint_indices[joint.name]],
                                axis_norm if is_prismatic else radius,
                            )
                        if is_prismatic:
                            # 下游平移会增大上游转轴相对该连杆的工作半径。
                            radius += travel
                    if joint.origin is not None:
                        radius += float(np.linalg.norm(joint.origin[:3, 3]))
            self._pair_motion_scales.append(scales)
            exclusive = [joint for joint in pair_paths[1]
                         if joint.name not in shared and joint.name in joint_indices]
            # 当第一个连杆是唯一活动关节的父连杆时，其余后代为固定连接，
            # 第二个连杆相对第一个连杆只绕该轴转动，可使用解析扫掠认证。
            if (len(exclusive) == 1 and not any(joint.name not in shared and joint.name in joint_indices
                                                 for joint in pair_paths[0])
                    and exclusive[0].parent == names[0]
                    and joint_by_name[exclusive[0].name].type in {"revolute", "continuous"}):
                joint = exclusive[0]
                origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin)
                joint_axis = (np.asarray([1.0, 0.0, 0.0]) if joint.axis is None
                              else np.asarray(joint.axis, dtype=np.float64))
                axis = origin[:3, :3] @ joint_axis
                norm = np.linalg.norm(axis)
                if norm > 0:
                    self._rotation_pairs[pair_index] = (joint_indices[joint.name],
                                                        origin[:3, 3], axis / norm)
        self._pair_motion_scales = np.asarray(self._pair_motion_scales)

    def clone(self) -> CollisionChecker:
        """克隆检查器实例，共享只读几何与 JIT 内核并隔离可变证明缓存。"""
        copied = object.__new__(type(self))
        copied.robot = self.robot
        copied.model = self.model
        copied.margin = self.margin
        copied.max_depth = self.max_depth
        copied._segment_proofs = {}
        copied._pose_distances = {}
        copied.indices_i = self.indices_i
        copied.indices_j = self.indices_j
        copied._distances = self._distances
        copied._meshes = self._meshes
        copied._triangles = self._triangles
        copied._trees = {}
        copied._representatives = {}
        copied._pair_cache = [[] for _ in self.indices_i]
        copied._pair_motion_scales = self._pair_motion_scales
        copied._rotation_pairs = self._rotation_pairs
        return copied

    def _check_rotation_segment(self, index: int, a: np.ndarray, b: np.ndarray) -> bool:
        """解析证明单轴相对旋转的完整运动区间。"""
        if index not in self._rotation_pairs:
            return False
        joint_index, pivot, axis = self._rotation_pairs[index]
        half_angle = abs(float(b[joint_index] - a[joint_index])) / 2
        if half_angle > np.pi / 2:
            return False
        names = (self.model.link_names[self.indices_i[index]],
                 self.model.link_names[self.indices_j[index]])
        from handumi.robots.mesh_surface_audit import TriangleSurfaceIndex

        if names[0] not in self._trees:
            self._trees[names[0]] = TriangleSurfaceIndex(self._triangles[names[0]])
        midpoint = np.asarray((a + b) / 2, dtype=np.float32)
        poses = np.asarray(jaxlie.SE3(self.robot.forward_kinematics(jnp.asarray(midpoint))).as_matrix(), dtype=np.float64)
        relative = np.linalg.inv(poses[self.indices_i[index]]) @ poses[self.indices_j[index]]
        triangles = self._triangles[names[1]] @ relative[:3, :3].T + relative[:3, 3]
        return self._trees[names[0]].certify_rotation(
            triangles, pivot, axis, half_angle, self.margin + _NUMERIC_PADDING,
        )

    def _check_pair(self, index: int, q: np.ndarray, coarse: float,
                    required: float) -> CollisionResult:
        """为单个连杆对证明下界；历史证明仅在扣除相对运动界后复用。"""
        links = (self.model.link_names[self.indices_i[index]],
                 self.model.link_names[self.indices_j[index]])
        if coarse >= required:
            return CollisionResult(True, float(coarse), links, "box clearance lower bound")
        scales = self._pair_motion_scales[index]
        cached_lower = None
        for previous, distance in reversed(self._pair_cache[index]):
            lower = distance - float(np.dot(scales, np.abs(q.astype(np.float64) - previous)))
            if lower >= required + max(0.0, distance - required) / 2:
                return CollisionResult(True, lower, links, "cached mesh lower bound")
            if lower >= required and (cached_lower is None or lower > cached_lower):
                cached_lower = lower
        from handumi.robots.mesh_surface_audit import TriangleSurfaceIndex

        if links[1] not in self._trees:
            self._trees[links[1]] = TriangleSurfaceIndex(self._triangles[links[1]])
        poses = np.asarray(jaxlie.SE3(self.robot.forward_kinematics(jnp.asarray(q))).as_matrix(), dtype=np.float64)
        relative = np.linalg.inv(poses[self.indices_j[index]]) @ poses[self.indices_i[index]]
        triangles = self._triangles[links[0]] @ relative[:3, :3].T + relative[:3, 3]
        # 额外留出 50 µm 的认证裕量，支持相邻帧之间的保守运动证明。
        target = max(required, self.margin + 0.00005)
        targets = [target]
        # 真实余量不足 50 µm 时逐次降低目标，保留可供连续运动证明的正裕量。
        while target - required > 1e-7:
            target = (target + required) / 2
            targets.append(target)
        targets.append(required)
        verdict = None
        for target in dict.fromkeys(targets):
            verdict = self._trees[links[1]].certify(
                triangles, target, physical_margin=self.margin, max_subdivisions=600_000,
            )
            if verdict.proven or verdict.reason == "surface witness below clearance":
                break
        assert verdict is not None
        if not verdict.proven:
            if cached_lower is not None and verdict.reason != "surface witness below clearance":
                return CollisionResult(True, cached_lower, links, "cached mesh lower bound")
            return CollisionResult(False, verdict.clearance_m, links, verdict.reason)
        # 对闭合网格检查对方每个连通分量的代表点，避免表面相离但实体嵌套。
        # 开放网格无法可靠定义内部，仍按 URDF 三角表面语义处理。
        try:
            for source, target, transform in (
                (links[0], links[1], relative),
                (links[1], links[0], np.linalg.inv(relative)),
            ):
                if not self._meshes[target].is_watertight:
                    continue
                if source not in self._representatives:
                    components = self._meshes[source].split(only_watertight=False)
                    self._representatives[source] = np.asarray([
                        part.vertices[part.faces[0, 0]] for part in components if len(part.faces)
                    ])
                points = self._representatives[source] @ transform[:3, :3].T + transform[:3, 3]
                if len(points) and np.any(self._meshes[target].contains(points)):
                    return CollisionResult(False, verdict.clearance_m, links,
                                           "mesh component contained in closed link")
        except (ValueError, RuntimeError, ImportError) as exc:
            return CollisionResult(False, verdict.clearance_m, links,
                                   f"containment check unproven: {exc}")
        cache = self._pair_cache[index]
        cache.append((q.astype(np.float64).copy(), verdict.clearance_m))
        if len(cache) > 256:
            del cache[0]
        return CollisionResult(True, verdict.clearance_m, links, "mesh surface clearance lower bound")

    def _coarse_distances(self, q: np.ndarray) -> np.ndarray:
        """按单点关节角字节键缓存一次包络粗间距计算。"""
        q32 = np.asarray(q, dtype=np.float32)
        key = q32.tobytes()
        cache = getattr(self, "_pose_distances", None)
        if cache is None:
            cache = self._pose_distances = {}
        cached = cache.get(key)
        if cached is not None:
            return cached
        distances = np.asarray(self._distances(jnp.asarray(q32)))
        if np.isfinite(distances).all():
            if len(cache) >= 1024:
                cache.clear()
            cache[key] = distances
        return distances

    def check_pose(self, q) -> CollisionResult:
        """计算姿态的最小保守包络间距，并返回可读诊断。"""
        q = np.asarray(q, dtype=np.float32)
        if not np.isfinite(q).all():
            return CollisionResult(False, float("nan"), ("?", "?"), "non-finite joint values")
        distances = self._coarse_distances(q)
        if not np.isfinite(distances).all():
            return CollisionResult(False, float("nan"), ("?", "?"), "non-finite collision distance")
        minimum = None
        for idx in np.argsort(distances):
            result = self._check_pair(int(idx), q, float(distances[idx]),
                                      self.margin + _NUMERIC_PADDING)
            if not result.safe:
                return result
            if minimum is None or result.distance < minimum.distance:
                minimum = result
        assert minimum is not None
        return minimum

    def check_segment(self, start, end) -> CollisionResult:
        """保守证明线性关节插值的整个区间满足间距；无法证明即失败。"""
        a = np.asarray(start, dtype=np.float64)
        b = np.asarray(end, dtype=np.float64)
        key = (a.shape, a.tobytes(), b.shape, b.tobytes(), self.margin, self.max_depth)
        cached = self._segment_proofs.get(key)
        if cached is not None:
            return cached
        result = self._check_segment_uncached(a, b)
        if result.safe:
            if len(self._segment_proofs) >= 4096:
                self._segment_proofs.clear()
            self._segment_proofs[key] = result
        return result

    def _check_segment_uncached(self, a, b) -> CollisionResult:
        """对尚未认证的运动段执行保守连续碰撞检查。"""
        first = self.check_pose(a)
        if not first.safe:
            return first
        last = self.check_pose(b)
        if not last.safe:
            return last
        minimum = first if first.distance <= last.distance else last
        # 分连杆对认证，避免腕部间隙被无关的共同祖先运动放大。
        for index in range(len(self.indices_i)):
            def pair_at(point):
                """按单个连杆对检查分段端点。"""
                q = np.asarray(point, dtype=np.float32)
                coarse = float(self._coarse_distances(q)[index])
                return self._check_pair(index, q, coarse, self.margin + _NUMERIC_PADDING)

            dl, dr = pair_at(a), pair_at(b)
            stack = [(a, b, dl, dr, 0)]
            while stack:
                left, right, dl, dr, depth = stack.pop()
                if not dl.safe:
                    return dl
                if not dr.safe:
                    return dr
                bound = float(np.dot(self._pair_motion_scales[index], np.abs(right - left)))
                if min(dl.distance, dr.distance) - bound / 2 >= self.margin + _NUMERIC_PADDING:
                    continue
                if self._check_rotation_segment(index, left, right):
                    continue
                if depth >= self.max_depth:
                    return CollisionResult(False, min(dl.distance, dr.distance), dl.links,
                                           "motion clearance unproven (depth limit)")
                mid = (left + right) / 2
                dm = pair_at(mid)
                if not dm.safe:
                    return dm
                if dm.distance < minimum.distance:
                    minimum = dm
                stack.append((left, mid, dl, dm, depth + 1))
                stack.append((mid, right, dm, dr, depth + 1))
        return minimum


class GripperBoxCollisionChecker(CollisionChecker):
    """仅认证完整夹爪盒与非邻接机械臂包络之间的连续间距。"""

    def __init__(self, robot, model, urdf, margin: float, max_depth: int = 12):
        """构建保守运动界，并扩大到覆盖合并盒全部角点。"""
        super().__init__(robot, model, urdf, margin, max_depth)
        # 盒角点可能超出对应网格；以最大半径差放大每个有效关节的界。
        centers = np.asarray(model.centers)
        extents = np.asarray(model.half_extents)
        geom_links = np.asarray(model.geom_links)
        extra = 0.0
        for link in set(geom_links.tolist()):
            mask = geom_links == link
            radius = np.max(np.linalg.norm(centers[mask], axis=1) +
                            np.linalg.norm(extents[mask], axis=1))
            mesh_radius = np.linalg.norm(self._meshes[model.link_names[link]].vertices, axis=1).max()
            extra = max(extra, float(radius - mesh_radius))
        self._pair_motion_scales += (self._pair_motion_scales > 0) * extra
        self._rotation_pairs.clear()

    def _check_rotation_segment(self, index, a, b):
        """禁止使用基于原网格的旋转证明。"""
        return False

    def _check_pair(self, index, q, coarse, required):
        """仅用保守盒间距离下界判断，不能证明时拒绝。"""
        links = (self.model.link_names[self.indices_i[index]],
                 self.model.link_names[self.indices_j[index]])
        return CollisionResult(coarse >= required, float(coarse), links,
                               "box clearance lower bound" if coarse >= required else "box clearance unproven")

    def _check_segment_uncached(self, a, b) -> CollisionResult:
        """先以向量化端点数界批量筛查；存在需二分或失败连杆对时回退精确检查。"""
        a32 = np.asarray(a, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)
        if not np.isfinite(a32).all() or not np.isfinite(b32).all():
            return super()._check_segment_uncached(a, b)
        da = self._coarse_distances(a32)
        db = self._coarse_distances(b32)
        required = self.margin + _NUMERIC_PADDING
        if (
            not np.isfinite(da).all()
            or not np.isfinite(db).all()
            or np.any(da < required)
            or np.any(db < required)
        ):
            return super()._check_segment_uncached(a, b)
        bounds = self._pair_motion_scales @ np.abs(b - a)
        if np.all(np.minimum(da, db) - bounds / 2 >= required):
            idx_a = int(np.argmin(da))
            idx_b = int(np.argmin(db))
            dist_a = float(da[idx_a])
            dist_b = float(db[idx_b])
            idx, dist = (idx_a, dist_a) if dist_a <= dist_b else (idx_b, dist_b)
            links = (
                self.model.link_names[self.indices_i[idx]],
                self.model.link_names[self.indices_j[idx]],
            )
            return CollisionResult(True, dist, links, "box clearance lower bound")
        return super()._check_segment_uncached(a, b)


def require_clear(result: CollisionResult, *, phase: str, frame: int | str) -> None:
    """拒绝碰撞或无法证明安全的姿态，并输出部件与间距。"""
    if not result.safe:
        raise SystemExit(
            f"Self-collision validation failed: {phase} frame={frame} "
            f"links={result.links[0]}/{result.links[1]} "
            f"distance={result.distance * 1000:.2f}mm: {result.reason}"
        )


def retry_checked_candidate(
    *, solver, checker: CollisionChecker, previous, candidate, left_pose,
    right_pose, assess, frame, check_motion: bool = True,
    strict_fidelity: bool = True, candidate_transform=None,
):
    """重试碰撞和精度检查；非严格精度模式可退回已认证安全的候选。

    assess 返回精度超限说明或 None；无效数值应由 assess 抛出异常拒绝。
    strict_fidelity 为假时，重试耗尽仍可返回首个安全候选，由调用方报告误差。
    candidate_transform 在每次求解后强制恢复外部指定的关节值（例如录制
    夹爪开度），使碰撞检查针对实际将执行的候选；所有返回候选均须通过
    姿态或连续运动碰撞检查。
    """
    from dataclasses import replace

    def enforce(value):
        """应用调用方指定的候选修正，未提供时保持求解结果。"""
        if candidate_transform is None:
            return value
        return candidate_transform(np.asarray(value, dtype=np.float32))

    original = solver.config
    result = None
    error = None
    safe_fallback = None  # 保存首个通过碰撞检查的候选，供非严格模式回退。
    try:
        for weight in (None, 100.0, 300.0, 1000.0):
            if weight is not None:
                solver.config = replace(original, self_collision_weight=weight)
                candidate = solver.ik(previous, left_pose=left_pose, right_pose=right_pose)
            candidate = enforce(candidate)
            result = (checker.check_segment(previous, candidate) if check_motion
                      else checker.check_pose(candidate))
            error = assess(candidate)
            if result.safe and error is None:
                return candidate
            if result.safe and not strict_fidelity and safe_fallback is None:
                safe_fallback = np.asarray(candidate).copy()
    finally:
        solver.config = original
    if safe_fallback is not None:
        return safe_fallback
    if result is not None and not result.safe:
        require_clear(result, phase="IK output or interpolated motion", frame=frame)
    raise SystemExit(f"IK fidelity threshold exceeded: frame {frame}: {error}")
