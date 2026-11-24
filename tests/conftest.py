"""全局测试夹具：隔离本机私有配置与标定文件，确保单测结果与工作站本地文件无关。"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_umi_paths(tmp_path_factory, monkeypatch) -> None:
    """将 UMI 与 MCAP 默认本地配置路径指向空临时目录，避免开发机 local 文件泄漏到测试。"""
    from handumi.scripts import _umi_session

    isolated = tmp_path_factory.mktemp("isolated_umi_local")
    monkeypatch.setattr(_umi_session, "DEFAULT_RIG_CONFIG", isolated / "rig.yaml")
    monkeypatch.setattr(_umi_session, "DEFAULT_CALIBRATION", isolated / "calibration.yaml")
    monkeypatch.setattr(_umi_session, "DEFAULT_SESSION", isolated / "session.yaml")
    monkeypatch.setattr(_umi_session, "DEFAULT_SURVIVE_FRAME", isolated / "desk.frame")
