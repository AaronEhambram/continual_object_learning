#include "object_discovery_node.hpp"

#include <chrono>
#include <memory>
#include <utility>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "visualization_msgs/msg/marker.hpp"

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
    pose_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>(
      "~/camera_pose", rclcpp::QoS(5).reliable());
    keyframe_path_publisher_ = create_publisher<nav_msgs::msg::Path>(
      "~/keyframe_path", rclcpp::QoS(1).reliable().transient_local());
    keyframe_loops_publisher_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "~/keyframe_loops", rclcpp::QoS(1).reliable().transient_local());
    visual_keyframes_publisher_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "~/visual_keyframes", rclcpp::QoS(1).reliable().transient_local());
    feature_image_publisher_ = create_publisher<Image>("~/feature_image", rclcpp::QoS(1).reliable());
    feature_image_timer_ = create_wall_timer(
      std::chrono::milliseconds(20), [this]
      {
        publish_feature_image();
        publish_keyframe_path();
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
      publish_keyframe_loops(*path);
      publish_visual_keyframes(&*path);
    }
    else if (visual_cache_revision_ != estimator_.visual_cache_revision())
    {
      publish_visual_keyframes(nullptr);
    }
  }

  void ObjectDiscoveryNode::publish_keyframe_loops(const nav_msgs::msg::Path &path)
  {
    using visualization_msgs::msg::Marker;
    const auto &closures = estimator_.loop_closures();

    Marker links;
    links.header = path.header;
    links.ns = "loop_closures";
    links.id = 0;
    links.type = Marker::LINE_LIST;
    links.action = closures.empty() ? Marker::DELETE : Marker::ADD;
    links.pose.orientation.w = 1.0;
    links.scale.x = 0.0025;
    links.color.r = 1.0F;
    links.color.g = 0.5F;
    links.color.b = 0.1F;
    links.color.a = 1.0F;

    // The endpoints remain visible when a loop closes at the same position.
    Marker endpoints = links;
    endpoints.id = 1;
    endpoints.type = Marker::SPHERE_LIST;
    endpoints.scale.x = endpoints.scale.y = endpoints.scale.z = 0.01;

    links.points.reserve(2 * closures.size());
    for (const auto &closure : closures)
    {
      links.points.push_back(path.poses[estimator_.keyframe_path_index(closure.reference_id)].pose.position);
      links.points.push_back(path.poses[estimator_.keyframe_path_index(closure.keyframe_id)].pose.position);
    }
    endpoints.points = links.points;

    visualization_msgs::msg::MarkerArray markers;
    markers.markers.push_back(std::move(links));
    markers.markers.push_back(std::move(endpoints));
    keyframe_loops_publisher_->publish(markers);
  }

  void ObjectDiscoveryNode::publish_visual_keyframes(const nav_msgs::msg::Path *path)
  {
    using visualization_msgs::msg::Marker;

    // Overlap and removal updates can arrive after the last graph update. Retain
    // positions only for cached views so these updates need no graph optimization.
    visual_cache_revision_ = estimator_.visual_cache_revision();
    const auto keyframes = estimator_.cached_visual_keyframes();
    if (path)
    {
      visual_header_ = path->header;
      visual_positions_.clear();
      for (const auto &frame : keyframes)
      {
        visual_positions_.emplace(frame.id, path->poses[estimator_.keyframe_path_index(frame.id)].pose.position);
      }
    }

    Marker historical;
    historical.header = visual_header_;
    historical.ns = "cached_orb_keyframes";
    historical.type = Marker::SPHERE_LIST;
    historical.pose.orientation.w = 1.0;
    historical.scale.x = historical.scale.y = historical.scale.z = 0.012;
    historical.color.r = 0.25F;
    historical.color.g = 0.65F;
    historical.color.b = 1.0F;
    historical.color.a = 1.0F;

    Marker recent = historical;
    recent.ns = "recent_orb_keyframes";
    recent.scale.x = recent.scale.y = recent.scale.z = 0.017;
    recent.color.g = 0.95F;
    recent.color.b = 0.35F;

    for (const auto &keyframe : keyframes)
    {
      auto &marker = keyframe.recent ? recent : historical;
      marker.points.push_back(visual_positions_.at(keyframe.id));
      if (!keyframe.recent)
      {
        auto color = historical.color;
        if (keyframe.redundancy >= 0.75)
        {
          color.r = 1.0F;
          color.g = 0.2F;
          color.b = 0.1F;
        }
        else if (keyframe.redundancy >= 0.4)
        {
          color.r = 1.0F;
          color.g = 0.85F;
          color.b = 0.1F;
        }
        historical.colors.push_back(color);
      }
    }
    historical.action = historical.points.empty() ? Marker::DELETE : Marker::ADD;
    recent.action = recent.points.empty() ? Marker::DELETE : Marker::ADD;

    visualization_msgs::msg::MarkerArray markers;
    markers.markers.push_back(std::move(historical));
    markers.markers.push_back(std::move(recent));
    visual_keyframes_publisher_->publish(markers);
  }

} // namespace continual_object_learning

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<continual_object_learning::ObjectDiscoveryNode>());
  rclcpp::shutdown();
  return 0;
}
