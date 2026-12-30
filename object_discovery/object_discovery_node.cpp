#include "object_discovery_node.hpp"

#include <chrono>
#include <memory>
#include <utility>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp/rclcpp.hpp"

namespace continual_object_learning
{

  ObjectDiscoveryNode::ObjectDiscoveryNode()
      : Node("object_discovery_node"),
        frame_synchronizer_(FrameSyncPolicy{10}, rgb_image_subscription_, depth_image_subscription_),
        tf_broadcaster_(*this)
  {
    // Keep the pairing window below half the frame period at 30 Hz.
    frame_synchronizer_.setMaxIntervalDuration(rclcpp::Duration(0, 15'000'000));
    frame_synchronizer_.registerCallback(&ObjectDiscoveryNode::on_rgbd_frame, this);

    const rclcpp::SensorDataQoS qos;
    rgb_image_subscription_.subscribe(this, "/camera/rgb/image_raw", qos.get_rmw_qos_profile());
    const auto depth_topic = declare_parameter<std::string>("registered_depth_topic", "/camera/depth/image");
    depth_image_subscription_.subscribe(this, depth_topic, qos.get_rmw_qos_profile());

    rgb_camera_info_subscription_ = create_subscription<CameraInfo>(
        "/camera/rgb/camera_info", qos,
        [this](const CameraInfo::ConstSharedPtr &info)
        {
          update_calibration(info);
        });
    pose_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>("~/camera_pose", qos);
    keyframe_path_publisher_ = create_publisher<nav_msgs::msg::Path>(
      "~/keyframe_path", rclcpp::QoS(1).reliable().transient_local());
    feature_image_publisher_ = create_publisher<Image>("~/feature_image", rclcpp::QoS(1).reliable());
    feature_image_timer_ = create_wall_timer(
      std::chrono::milliseconds(20), [this] { publish_feature_image(); });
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

  void ObjectDiscoveryNode::update_calibration(const CameraInfo::ConstSharedPtr &incoming)
  {
    if (rgb_camera_info_ && same_calibration(*rgb_camera_info_, *incoming))
    {
      return;
    }

    rgb_camera_info_ = incoming;
    if (estimator_.set_calibration(*incoming))
    {
      RCLCPP_INFO(get_logger(), "RGB calibration is set");
    }
    else
    {
      RCLCPP_WARN(get_logger(), "RGB calibration is invalid or unsupported");
    }
    publish_keyframe_path();
  }

  void ObjectDiscoveryNode::on_rgbd_frame(
      const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth)
  {
    if (rgb->header.frame_id != depth->header.frame_id)
    {
      RCLCPP_WARN_ONCE(get_logger(), "Pose estimation needs depth registered to the RGB optical frame");
      return;
    }
    const bool render_features = feature_image_publisher_->get_subscription_count() > 0;
    if (const auto pose = estimator_.estimate_pose(*rgb, *depth, render_features))
    {
      geometry_msgs::msg::PoseStamped message;
      message.header.stamp = rgb->header.stamp;
      message.header.frame_id = "map";
      message.pose = *pose;
      pose_publisher_->publish(message);

      geometry_msgs::msg::TransformStamped transform;
      transform.header = message.header;
      transform.child_frame_id = rgb->header.frame_id;
      transform.transform.translation.x = pose->position.x;
      transform.transform.translation.y = pose->position.y;
      transform.transform.translation.z = pose->position.z;
      transform.transform.rotation = pose->orientation;
      tf_broadcaster_.sendTransform(transform);
    }
    publish_keyframe_path();

    RCLCPP_INFO_ONCE(
        get_logger(), "Received first synchronized RGB-D frame (RGB %ux%u %s, depth %ux%u %s)",
        rgb->width, rgb->height, rgb->encoding.c_str(),
        depth->width, depth->height, depth->encoding.c_str());
  }

  void ObjectDiscoveryNode::publish_feature_image()
  {
    auto image = estimator_.latest_feature_image();
    if (image && image != last_published_feature_image_)
    {
      feature_image_publisher_->publish(*image);
      last_published_feature_image_ = std::move(image);
    }
  }

  void ObjectDiscoveryNode::publish_keyframe_path()
  {
    if (const auto path = estimator_.take_keyframe_path_update())
    {
      keyframe_path_publisher_->publish(*path);
    }
  }

} // namespace continual_object_learning

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<continual_object_learning::ObjectDiscoveryNode>());
  rclcpp::shutdown();
  return 0;
}
