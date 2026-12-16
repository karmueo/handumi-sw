# ROS 时钟时间及最后一次成功接合的编号。
std_msgs/Header header
uint64 engagement_id
bool enabled
string detail
# 本次接合由操作终端主动脱开，且驱动已确认二次停止。故障脱开不得自动回位。
bool operator_stop_confirmed
# 只表示已配置固定视角，是否有新鲜图像由录制端独立判断。
bool workspace_camera_configured
