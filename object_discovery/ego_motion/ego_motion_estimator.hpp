#ifndef CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_
#define CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_

#include <optional>

#include "geometry_msgs/msg/pose.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace continual_object_learning
{

  class EgoMotionEstimator
  {
  public:
    void set_calibration(
        const sensor_msgs::msg::CameraInfo &rgb_camera_info,
        const sensor_msgs::msg::CameraInfo &depth_camera_info);

    // Returns std::nullopt until pose estimation is implemented.
    std::optional<geometry_msgs::msg::Pose> estimate_pose(
        const sensor_msgs::msg::Image &rgb_image,
        const sensor_msgs::msg::Image &depth_image);

  private:
    sensor_msgs::msg::CameraInfo rgb_camera_info_;
    sensor_msgs::msg::CameraInfo depth_camera_info_;
    bool calibration_set_ = false;
  };

} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_
