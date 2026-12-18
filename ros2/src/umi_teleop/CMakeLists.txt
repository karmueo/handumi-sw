cmake_minimum_required(VERSION 3.16)
project(umi_teleop)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rm_driver REQUIRED)
find_package(rm_ros_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(urdf REQUIRED)
find_package(yaml-cpp REQUIRED)

get_filename_component(HANDUMI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
# RM 驱动的安装包提供适用于当前架构的 SDK 库，头文件随仓库内的驱动源码提供。
get_filename_component(RM_DRIVER_PREFIX "${rm_driver_DIR}/../../.." ABSOLUTE)
set(RM_API_INCLUDE_DIR "${HANDUMI_ROOT}/ros2/3rd_ros2/robot_control/src/rm_driver/include/rm_driver")
set(RM_API_LIBRARY "${RM_DRIVER_PREFIX}/lib/libapi_cpp.so")
if(NOT EXISTS "${RM_API_INCLUDE_DIR}/rm_service.h" OR NOT EXISTS "${RM_API_LIBRARY}")
  message(FATAL_ERROR "找不到仓库内 RM SDK。请按 ros2/README.md 第 1.1 节构建 robot_control。")
endif()
find_library(HANDUMI_SURVIVE_LIBRARY handumi_survive
  HINTS "${HANDUMI_ROOT}/external_dependencies/libsurvive/build/handumi_survive" REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TeleopCommand.msg"
  "msg/TeleopStatus.msg"
  DEPENDENCIES std_msgs
)
rosidl_get_typesupport_target(cpp_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)

add_library(umi_motion STATIC src/motion.cpp)
target_compile_features(umi_motion PUBLIC cxx_std_17)
target_link_libraries(umi_motion PUBLIC Eigen3::Eigen)
target_include_directories(umi_motion PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(umi_motion PRIVATE -Wall -Wextra)

add_library(umi_hardware STATIC src/hardware.cpp)
target_compile_options(umi_hardware PRIVATE -Wall -Wextra)
target_include_directories(umi_hardware PRIVATE "${HANDUMI_ROOT}/native/handumi_survive")
target_include_directories(umi_hardware SYSTEM PRIVATE "${RM_API_INCLUDE_DIR}")
ament_target_dependencies(umi_hardware urdf)
target_link_libraries(umi_hardware umi_motion yaml-cpp "${HANDUMI_SURVIVE_LIBRARY}" "${RM_API_LIBRARY}")

add_executable(teleop src/teleop.cpp)
target_compile_options(teleop PRIVATE -Wall -Wextra)
ament_target_dependencies(teleop ament_index_cpp geometry_msgs rcl_interfaces rclcpp rm_ros_interfaces
  sensor_msgs std_msgs std_srvs)
target_link_libraries(teleop umi_hardware "${cpp_typesupport}")
get_filename_component(survive_dir "${HANDUMI_SURVIVE_LIBRARY}" DIRECTORY)
get_filename_component(rm_api_dir "${RM_API_LIBRARY}" DIRECTORY)
add_executable(tcp_fk src/tcp_fk.cpp)
target_link_libraries(tcp_fk umi_hardware)
target_compile_options(tcp_fk PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(teleop tcp_fk PROPERTIES INSTALL_RPATH "${survive_dir};${rm_api_dir}")

install(TARGETS teleop tcp_fk DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/gripper_worker.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.local.yaml" EXCLUDE)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_initial_pose test/test_initial_pose.cpp ENV ROS_LOCALHOST_ONLY=1)
  target_compile_features(test_initial_pose PRIVATE cxx_std_17)
  target_include_directories(test_initial_pose PRIVATE src)
  ament_target_dependencies(test_initial_pose rclcpp rm_ros_interfaces std_srvs)
  ament_add_gtest(test_canfd test/test_canfd.cpp)
  target_compile_features(test_canfd PRIVATE cxx_std_17)
  target_include_directories(test_canfd PRIVATE src)
  ament_target_dependencies(test_canfd rm_ros_interfaces)
  ament_add_gtest(test_motion test/test_motion.cpp)
  target_link_libraries(test_motion umi_motion)
  ament_add_gtest(test_rm_kinematics test/test_rm_kinematics.cpp)
  target_link_libraries(test_rm_kinematics umi_hardware)
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
