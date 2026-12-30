cmake_minimum_required(VERSION 3.8)
project(continual_object_learning)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY object_discovery/sensor/config object_discovery/sensor/launch
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

ament_package()
