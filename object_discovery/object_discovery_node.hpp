#ifndef CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_
#define CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_

#include <unordered_map>

#include "ego_motion/ego_motion_estimator.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/approximate_time.h"
#include "message_filters/synchronizer.h"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/node.hpp"
#include "rclcpp/subscription.hpp"
#include "rclcpp/timer.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/header.hpp"
#include "tf2_ros/transform_broadcaster.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace continual_object_learning
{

  class ObjectDiscoveryNode : public rclcpp::Node
  {
  public:
    ObjectDiscoveryNode();

  private:
    using Image = sensor_msgs::msg::Image;
    using CameraInfo = sensor_msgs::msg::CameraInfo;
    using FrameSyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

    static bool same_calibration(const CameraInfo &left, const CameraInfo &right);
    void update_calibration(const CameraInfo::ConstSharedPtr &incoming);
    void on_rgbd_frame(const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth);
    void publish_feature_image();
    void publish_keyframe_path();
    void publish_keyframe_loops(const nav_msgs::msg::Path &path);
    void publish_visual_keyframes(const nav_msgs::msg::Path *path);

    EgoMotionEstimator estimator_;
    message_filters::Subscriber<Image> rgb_image_subscription_;
    message_filters::Subscriber<Image> depth_image_subscription_;
    message_filters::Synchronizer<FrameSyncPolicy> frame_synchronizer_;
    CameraInfo::ConstSharedPtr rgb_camera_info_;
    rclcpp::Subscription<CameraInfo>::SharedPtr rgb_camera_info_subscription_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_publisher_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr keyframe_path_publisher_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr keyframe_loops_publisher_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr visual_keyframes_publisher_;
    rclcpp::Publisher<Image>::SharedPtr feature_image_publisher_;
    Image::ConstSharedPtr last_published_feature_image_;
    std::size_t visual_cache_revision_ = 0;
    std_msgs::msg::Header visual_header_;
    std::unordered_map<gtsam::Key, geometry_msgs::msg::Point> visual_positions_;
    rclcpp::TimerBase::SharedPtr feature_image_timer_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
  };

} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_
