#ifndef CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_
#define CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_

#include <cstddef>
#include <deque>
#include <optional>
#include <vector>

#include "gtsam/geometry/Pose3.h"
#include "gtsam/inference/Key.h"
#include "opencv2/core.hpp"
#include "opencv2/features2d.hpp"

namespace continual_object_learning
{
  class VisualOdometry
  {
  public:
    struct Features
    {
      cv::Mat descriptors;
      std::vector<cv::Point2f> pixels;
      std::vector<cv::Point3f> points;
    };

    struct PoseMatch
    {
      gtsam::Key reference_id;
      gtsam::Pose3 reference_from_camera;
      std::vector<int> inlier_indices;
      double quality;
      bool relocalized = false;
    };

    struct CachedKeyframe
    {
      gtsam::Key id;
      bool recent;
    };

    VisualOdometry(cv::Size size, const cv::Matx33d &intrinsics, const cv::Mat &distortion);

    Features extract(const cv::Mat &gray, const cv::Mat &depth,
                     std::vector<cv::KeyPoint> *overlay_keypoints = nullptr);
    std::optional<PoseMatch> estimate(const Features &current);

    bool can_add_keyframe(const Features &features) const;
    void add_keyframe(gtsam::Key id, Features features);
    std::vector<CachedKeyframe> cached_keyframes() const;
    std::optional<PoseMatch> find_loop_closure(
        const Features &current, gtsam::Key next_id, std::optional<gtsam::Key> visual_reference);

  private:
    struct Keyframe
    {
      gtsam::Key id;
      Features features;
    };

    std::vector<cv::KeyPoint> detect_distributed_keypoints(const cv::Mat &gray);
    std::optional<PoseMatch> match(const Keyframe &reference, const Features &current, int minimum_inliers) const;
    std::optional<PoseMatch> find_revisit(
        const Features &features, std::optional<gtsam::Key> loop_key,
        std::optional<gtsam::Key> visual_reference = std::nullopt);

    const cv::Size size_;
    const cv::Matx33d intrinsics_;
    const cv::Mat distortion_;
    const cv::Ptr<cv::ORB> orb_;
    const cv::Ptr<cv::ORB> supplemental_orb_;
    const cv::BFMatcher matcher_{cv::NORM_HAMMING};
    std::deque<Keyframe> keyframes_;
    std::size_t revisit_cursor_ = 0;
  };
}

#endif // CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_
