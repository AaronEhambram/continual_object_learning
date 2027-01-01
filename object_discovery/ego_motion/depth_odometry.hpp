#ifndef CONTINUAL_OBJECT_LEARNING__DEPTH_ODOMETRY_HPP_
#define CONTINUAL_OBJECT_LEARNING__DEPTH_ODOMETRY_HPP_

#include <array>
#include <optional>

#include "builtin_interfaces/msg/time.hpp"
#include "gtsam/geometry/Pose3.h"
#include "opencv2/core.hpp"

namespace continual_object_learning
{
  class DepthOdometry
  {
  public:
    struct Motion
    {
      gtsam::Pose3 keyframe_from_camera;
      // Covariance of a right perturbation in the current camera frame.
      gtsam::Matrix6 covariance;
      double quality;
      bool fully_constrained;
    };

    DepthOdometry(cv::Size size, const cv::Matx33d &intrinsics, const cv::Mat &distortion);

    // Call once per frame in order. The result is relative to the last committed keyframe.
    std::optional<Motion> estimate(const cv::Mat &depth, const builtin_interfaces::msg::Time &stamp);

    // Promote the latest input only when the pose graph inserts a keyframe.
    void set_keyframe();

  private:
    struct Level
    {
      cv::Matx33d intrinsics;
      cv::Mat2f remap;
    };

    struct Surface
    {
      cv::Mat3f points;
      cv::Mat3f normals;
    };

    using Pyramid = std::array<Surface, 2>;

    Pyramid make_pyramid(const cv::Mat &depth) const;
    std::optional<Motion> align(const Pyramid &keyframe, const Pyramid &current, gtsam::Pose3 seed) const;

    std::array<Level, 2> levels_;
    std::optional<Pyramid> keyframe_;
    std::optional<Pyramid> current_;
    builtin_interfaces::msg::Time previous_stamp_;
    gtsam::Pose3 seed_;
  };
}

#endif // CONTINUAL_OBJECT_LEARNING__DEPTH_ODOMETRY_HPP_
