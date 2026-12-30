cmake_minimum_required(VERSION 3.8)
project(continual_object_learning)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(object_discovery_node
  object_discovery/object_discovery_node.cpp
  object_discovery/ego_motion/ego_motion_estimator.cpp
)
target_compile_features(object_discovery_node PRIVATE cxx_std_17)
ament_target_dependencies(object_discovery_node
  geometry_msgs message_filters rclcpp sensor_msgs
)

install(TARGETS object_discovery_node DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY
    object_discovery/sensor/config
    object_discovery/sensor/launch
    object_discovery/launch
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

ament_package()
