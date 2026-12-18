cmake_minimum_required(VERSION 3.16)
project(umi_record)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONCPP REQUIRED IMPORTED_TARGET jsoncpp)
find_package(rclcpp REQUIRED)
find_package(rm_ros_interfaces REQUIRED)
find_package(usb_camera REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(umi_teleop REQUIRED)
find_package(yaml-cpp REQUIRED)

add_executable(record src/record.cpp src/worker_bridge.cpp)
target_compile_features(record PRIVATE cxx_std_17)
target_compile_options(record PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(record PkgConfig::JSONCPP yaml-cpp)
ament_target_dependencies(record
  ament_index_cpp geometry_msgs rclcpp rm_ros_interfaces usb_camera sensor_msgs std_msgs std_srvs umi_teleop)

install(TARGETS record DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.local.yaml" EXCLUDE)
install(PROGRAMS scripts/record_worker.py scripts/convert scripts/migrate_tcp DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/migrate_tcp.py scripts/convert_record.py scripts/record_dataset.py scripts/record_preview.py
  scripts/maximize_viewer.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_synchronization tests/test_synchronization.cpp)
  target_compile_features(test_synchronization PRIVATE cxx_std_17)
  target_include_directories(test_synchronization PRIVATE src)
endif()

ament_package()
