#ifndef CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_
#define CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_

#include "ego_motion/ego_motion_estimator.hpp"
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/approximate_time.h"
#include "message_filters/synchronizer.h"
#include "rclcpp/node.hpp"
#include "rclcpp/subscription.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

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
    void update_calibration(
        CameraInfo::ConstSharedPtr &cached, const CameraInfo::ConstSharedPtr &incoming);
    void on_rgbd_frame(const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth);

    EgoMotionEstimator estimator_;
    message_filters::Subscriber<Image> rgb_image_subscription_;
    message_filters::Subscriber<Image> depth_image_subscription_;
    message_filters::Synchronizer<FrameSyncPolicy> frame_synchronizer_;
    CameraInfo::ConstSharedPtr rgb_camera_info_;
    CameraInfo::ConstSharedPtr depth_camera_info_;
    rclcpp::Subscription<CameraInfo>::SharedPtr rgb_camera_info_subscription_;
    rclcpp::Subscription<CameraInfo>::SharedPtr depth_camera_info_subscription_;
  };

} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__OBJECT_DISCOVERY_NODE_HPP_
