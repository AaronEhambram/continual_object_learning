#include "ego_motion_estimator.hpp"

namespace continual_object_learning
{

  void EgoMotionEstimator::set_calibration(
      const sensor_msgs::msg::CameraInfo &rgb_camera_info,
      const sensor_msgs::msg::CameraInfo &depth_camera_info)
  {
    rgb_camera_info_ = rgb_camera_info;
    depth_camera_info_ = depth_camera_info;
    calibration_set_ = true;
  }

  std::optional<geometry_msgs::msg::Pose> EgoMotionEstimator::estimate_pose(
      const sensor_msgs::msg::Image &,
      const sensor_msgs::msg::Image &)
  {
    if (!calibration_set_)
      return std::nullopt;

    return std::nullopt;  // TODO: Implement pose estimation.
  }

} // namespace continual_object_learning
