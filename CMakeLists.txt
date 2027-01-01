cmake_minimum_required(VERSION 3.8)
project(continual_object_learning)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(GTSAM 4.2 REQUIRED)
find_package(message_filters REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc features2d calib3d)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Threads REQUIRED)
find_package(visualization_msgs REQUIRED)

add_library(visual_odometry STATIC
  object_discovery/ego_motion/visual_odometry.cpp
  object_discovery/ego_motion/keyframe_index.cpp
)
target_compile_features(visual_odometry PUBLIC cxx_std_17)
target_link_libraries(visual_odometry PUBLIC gtsam ${OpenCV_LIBS} Threads::Threads)

add_library(pose_graph STATIC object_discovery/ego_motion/pose_graph.cpp)
ament_target_dependencies(pose_graph builtin_interfaces)
target_link_libraries(pose_graph visual_odometry)

add_executable(object_discovery_node
  object_discovery/object_discovery_node.cpp
  object_discovery/ego_motion/ego_motion_estimator.cpp
  object_discovery/ego_motion/depth_odometry.cpp
)
target_compile_features(object_discovery_node PRIVATE cxx_std_17)
ament_target_dependencies(object_discovery_node
  builtin_interfaces cv_bridge geometry_msgs message_filters nav_msgs rclcpp sensor_msgs std_msgs tf2_ros
  visualization_msgs
)
target_link_libraries(object_discovery_node pose_graph)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(pose_graph_test test/pose_graph.cpp)
  if(TARGET pose_graph_test)
    target_include_directories(pose_graph_test PRIVATE object_discovery/ego_motion)
    target_link_libraries(pose_graph_test pose_graph)
  endif()
  ament_add_gtest(keyframe_cache_test test/keyframe_cache.cpp)
  if(TARGET keyframe_cache_test)
    target_include_directories(keyframe_cache_test PRIVATE object_discovery/ego_motion)
    target_link_libraries(keyframe_cache_test visual_odometry)
  endif()
endif()

# Standalone GTSAM and OpenCV installs do not provide ROS environment hooks.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(runtime_library_path_hooks "")
  string(TOUPPER "${CMAKE_BUILD_TYPE}" runtime_configuration)
  foreach(dependency IN ITEMS gtsam opencv_core)
    get_target_property(runtime_library ${dependency} LOCATION_${runtime_configuration})
    if(NOT runtime_library)
      get_target_property(runtime_library ${dependency} LOCATION)
    endif()
    get_filename_component(runtime_library_dir "${runtime_library}" DIRECTORY)
    if(runtime_library_dir AND NOT runtime_library_dir IN_LIST CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES)
      string(APPEND runtime_library_path_hooks
        "prepend-non-duplicate;LD_LIBRARY_PATH;${runtime_library_dir}\n")
    endif()
  endforeach()
  if(runtime_library_path_hooks)
    ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/runtime_library_paths.dsv.in")
  endif()
endif()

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
