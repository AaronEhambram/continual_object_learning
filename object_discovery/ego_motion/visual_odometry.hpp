#ifndef CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_
#define CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "gtsam/geometry/Pose3.h"
#include "gtsam/inference/Key.h"
#include "keyframe_coverage.hpp"
#include "keyframe_index.hpp"
#include "opencv2/core.hpp"
#include "opencv2/features2d.hpp"

namespace continual_object_learning
{
  class VisualOdometry
  {
  public:
    static constexpr std::size_t keyframe_cache_limit = 1000;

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
      double redundancy;
    };

    struct LoopMatch
    {
      gtsam::Key reference_id;
      gtsam::Key keyframe_id;
      gtsam::Pose3 reference_from_camera;
    };

    VisualOdometry(cv::Size size, const cv::Matx33d &intrinsics, const cv::Mat &distortion);
    ~VisualOdometry();

    Features extract(const cv::Mat &gray, const cv::Mat &depth,
                     std::vector<cv::KeyPoint> *overlay_keypoints = nullptr);
    std::optional<PoseMatch> estimate(const Features &current);

    bool can_add_keyframe(const Features &features) const;
    void add_keyframe(gtsam::Key id, Features features);
    std::vector<CachedKeyframe> cached_keyframes() const;
    std::size_t cache_revision() const;
    std::size_t keyframe_count() const;
    void queue_loop_closure(gtsam::Key keyframe_id, std::optional<gtsam::Key> visual_reference);
    std::vector<LoopMatch> take_loop_closures();

  private:
    struct Keyframe
    {
      gtsam::Key id;
      std::shared_ptr<const Features> features;
    };

    struct CacheEntry : Keyframe
    {
      KeyframeCoverage coverage;
      bool history_pending;
    };

    struct Overlap
    {
      KeyframeCoverage::Mask reference;
      KeyframeCoverage::Mask target;
    };

    struct LoopJob
    {
      gtsam::Key keyframe_id;
      std::weak_ptr<const Features> target;
      std::optional<gtsam::Key> visual_reference;
    };

    std::vector<cv::KeyPoint> detect_distributed_keypoints(const cv::Mat &gray);
    std::optional<PoseMatch> match(const Keyframe &reference, const Features &current,
                                   int minimum_inliers, Overlap *overlap = nullptr) const;
    std::optional<PoseMatch> match_keyframes(const Keyframe &reference, const Keyframe &target);
    void record_overlap(gtsam::Key reference, gtsam::Key target, const Overlap &overlap);
    std::deque<CacheEntry>::iterator find_keyframe(gtsam::Key id);
    CacheEntry remove_redundant_keyframe();
    std::vector<Keyframe> lookup_candidates(const std::vector<gtsam::Key> &ids);
    std::vector<Keyframe> history_candidates(gtsam::Key target_id, std::size_t limit);
    std::optional<PoseMatch> find_revisit(const Features &features);
    void search_loop_closures();
    void remove_keyframes();
    void stop_workers();

    const cv::Size size_;
    const cv::Matx33d intrinsics_;
    const cv::Mat distortion_;
    const cv::Ptr<cv::ORB> orb_;
    const cv::Ptr<cv::ORB> supplemental_orb_;
    // Hashing and retrieval run without the cache lock. Resolve returned IDs under it.
    KeyframeIndex index_;
    // Both workers share the cache lock. Copy keyframe handles before matching outside it.
    mutable std::mutex cache_mutex_;
    std::deque<CacheEntry> keyframes_;
    std::size_t cache_revision_ = 0;
    std::size_t exploration_cursor_ = 0;

    std::condition_variable loop_ready_;
    std::condition_variable deletion_ready_;
    std::optional<LoopJob> pending_loop_;
    std::vector<LoopMatch> completed_loops_;
    bool stopping_ = false;
    std::thread loop_worker_;
    std::thread keyframe_deletion_worker_;
  };
}

#endif // CONTINUAL_OBJECT_LEARNING__VISUAL_ODOMETRY_HPP_
