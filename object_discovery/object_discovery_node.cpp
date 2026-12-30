#include "object_discovery_node.hpp"

#include <memory>

#include "rclcpp/rclcpp.hpp"

namespace continual_object_learning
{

  ObjectDiscoveryNode::ObjectDiscoveryNode()
      : Node("object_discovery_node"),
        frame_synchronizer_(FrameSyncPolicy{10}, rgb_image_subscription_, depth_image_subscription_)
  {
    // Keep the pairing window below half the frame period at 30 Hz.
    frame_synchronizer_.setMaxIntervalDuration(rclcpp::Duration(0, 15'000'000));
    frame_synchronizer_.registerCallback(&ObjectDiscoveryNode::on_rgbd_frame, this);

    const rclcpp::SensorDataQoS qos;
    rgb_image_subscription_.subscribe(this, "/camera/rgb/image_raw", qos.get_rmw_qos_profile());
    depth_image_subscription_.subscribe(this, "/camera/depth/image_raw", qos.get_rmw_qos_profile());

    rgb_camera_info_subscription_ = create_subscription<CameraInfo>(
        "/camera/rgb/camera_info", qos,
        [this](const CameraInfo::ConstSharedPtr &info)
        {
          update_calibration(rgb_camera_info_, info);
        });
    depth_camera_info_subscription_ = create_subscription<CameraInfo>(
        "/camera/depth/camera_info", qos,
        [this](const CameraInfo::ConstSharedPtr &info)
        {
          update_calibration(depth_camera_info_, info);
        });
  }

  bool ObjectDiscoveryNode::same_calibration(const CameraInfo &left, const CameraInfo &right)
  {
    // CameraInfo timestamps track image acquisition, so they change on every frame.
    return left.header.frame_id == right.header.frame_id &&
           left.width == right.width && left.height == right.height &&
           left.distortion_model == right.distortion_model && left.d == right.d &&
           left.k == right.k && left.r == right.r && left.p == right.p &&
           left.binning_x == right.binning_x && left.binning_y == right.binning_y &&
           left.roi == right.roi;
  }

  void ObjectDiscoveryNode::update_calibration(
      CameraInfo::ConstSharedPtr &cached, const CameraInfo::ConstSharedPtr &incoming)
  {
    if (cached && same_calibration(*cached, *incoming))
    {
      return;
    }

    cached = incoming;
    if (rgb_camera_info_ && depth_camera_info_)
    {
      estimator_.set_calibration(*rgb_camera_info_, *depth_camera_info_);
      RCLCPP_INFO_ONCE(get_logger(), "RGB-D calibration is set");
    }
  }

  void ObjectDiscoveryNode::on_rgbd_frame(
      const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth)
  {
    estimator_.estimate_pose(*rgb, *depth);

    RCLCPP_INFO_ONCE(
        get_logger(), "Received first synchronized RGB-D frame (RGB %ux%u %s, depth %ux%u %s)",
        rgb->width, rgb->height, rgb->encoding.c_str(),
        depth->width, depth->height, depth->encoding.c_str());
  }

} // namespace continual_object_learning

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<continual_object_learning::ObjectDiscoveryNode>());
  rclcpp::shutdown();
  return 0;
}
