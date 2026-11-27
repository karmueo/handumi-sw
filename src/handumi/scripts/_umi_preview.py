"""为 Vive 采集、诊断和预览提供共享的 Rerun 布局。"""

from handumi.visualization import BACKGROUND_COLOR

# Y 轴上下留白，避免 0.0 与 1.0 边界水平线紧贴图表边框被裁切或遮挡。
_GRIPPER_AXIS_Y_RANGE = (-0.1, 1.1)
# 仅展示最近 20 秒时间窗，防止长时间采集时曲线水平压缩成一条竖线。
_GRIPPER_CHART_WINDOW_S = 20.0


def capture_blueprint(rrb, *, table_frame):
    """创建相机、追踪、夹爪与健康状态的四面板布局。"""
    return rrb.Blueprint(
        rrb.Grid(
            rrb.Spatial2DView(origin="/camera/right_wrist", name="Camera"),
            rrb.Spatial3DView(
                origin="/tracking",
                background=rrb.Background(color=[*BACKGROUND_COLOR, 255]),
                line_grid=False,
                name="Table: Tracker, Camera and TCP" if table_frame
                else "libsurvive world: Tracker, Camera and TCP (no table)",
            ),
            rrb.TimeSeriesView(
                origin="/gripper",
                name="Gripper openness",
                axis_y=rrb.ScalarAxis(range=_GRIPPER_AXIS_Y_RANGE),
                time_ranges=rrb.VisibleTimeRanges(
                    [
                        rrb.VisibleTimeRange(
                            timeline,
                            start=rrb.TimeRangeBoundary.cursor_relative(
                                seconds=-_GRIPPER_CHART_WINDOW_S
                            ),
                            end=rrb.TimeRangeBoundary.cursor_relative(),
                        )
                        for timeline in ("capture", "log_time")
                    ]
                ),
            ),
            rrb.TextDocumentView(origin="/capture_status", name="采集状态"),
            grid_columns=2,
        ),
        rrb.BlueprintPanel(expanded=True),
    )
