#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace continual_object_learning
{

class ObjectDiscoveryNode : public rclcpp::Node
{
public:
  ObjectDiscoveryNode()
  : Node("object_discovery_node")
  {
    const rclcpp::SensorDataQoS qos;

    rgb_image_subscription_ = create_subscription<sensor_msgs::msg::Image>(
      "/camera/rgb/image_raw", qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr image) {
        RCLCPP_INFO_ONCE(
          get_logger(), "Received first RGB image (%ux%u, %s)",
          image->width, image->height, image->encoding.c_str());
      });

    depth_image_subscription_ = create_subscription<sensor_msgs::msg::Image>(
      "/camera/depth/image_raw", qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr image) {
        RCLCPP_INFO_ONCE(
          get_logger(), "Received first depth image (%ux%u, %s)",
          image->width, image->height, image->encoding.c_str());
      });

    rgb_camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      "/camera/rgb/camera_info", qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) {
        RCLCPP_INFO_ONCE(
          get_logger(), "Received first RGB camera info (%ux%u, frame %s)",
          info->width, info->height, info->header.frame_id.c_str());
      });

    depth_camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      "/camera/depth/camera_info", qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) {
        RCLCPP_INFO_ONCE(
          get_logger(), "Received first depth camera info (%ux%u, frame %s)",
          info->width, info->height, info->header.frame_id.c_str());
      });
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_image_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_image_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr rgb_camera_info_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr depth_camera_info_subscription_;
};

}  // namespace continual_object_learning

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<continual_object_learning::ObjectDiscoveryNode>());
  rclcpp::shutdown();
  return 0;
}
