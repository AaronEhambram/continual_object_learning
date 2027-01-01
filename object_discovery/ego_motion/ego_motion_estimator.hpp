#ifndef CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_
#define CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_

#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "gtsam/geometry/Pose3.h"
#include "gtsam/inference/Key.h"
#include "gtsam/linear/NoiseModel.h"
#include "gtsam/nonlinear/ISAM2.h"
#include "gtsam/nonlinear/NonlinearFactorGraph.h"
#include "nav_msgs/msg/path.hpp"
#include "opencv2/core.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "depth_odometry.hpp"
#include "visual_odometry.hpp"

namespace continual_object_learning
{

  class EgoMotionEstimator
  {
  public:
    struct LoopClosure
    {
      gtsam::Key reference_id;
      gtsam::Key keyframe_id;
    };

    EgoMotionEstimator();
    ~EgoMotionEstimator();

    bool set_calibration(const sensor_msgs::msg::CameraInfo &rgb_camera_info);

    // Depth must be registered to RGB. The pose maps RGB optical coordinates into the map frame.
    // Returns std::nullopt while initializing or whenever tracking is unreliable.
    std::optional<geometry_msgs::msg::Pose> estimate_pose(
        const sensor_msgs::msg::Image &rgb_image,
        const sensor_msgs::msg::Image &depth_image,
        bool render_features = false);

    sensor_msgs::msg::Image::ConstSharedPtr latest_feature_image() const;

    // Returns the optimized keyframe path after a graph update or reset.
    std::optional<nav_msgs::msg::Path> take_keyframe_path_update();

    // Both endpoints are indices into the optimized keyframe path.
    const std::vector<LoopClosure> &loop_closures() const;

    // Cached visual keyframe IDs are indices into the optimized keyframe path.
    std::vector<VisualOdometry::CachedKeyframe> cached_visual_keyframes() const;
    std::size_t visual_cache_revision() const;

  private:
    struct FeatureImageJob
    {
      sensor_msgs::msg::Image image;
      std::vector<cv::KeyPoint> keypoints;
      std::vector<int> inlier_indices;
    };

    struct DepthTrack
    {
      gtsam::Key anchor;
      gtsam::Pose3 anchor_from_camera;
      gtsam::Matrix6 covariance;
      double quality;
      bool fully_constrained;
      bool anchored_at_keyframe;
    };

    struct TrackingResult
    {
      gtsam::Pose3 map_from_camera;
      std::vector<int> inlier_indices;
    };

    struct State
    {
      explicit State(const sensor_msgs::msg::CameraInfo &info);

      const cv::Size size;
      const std::string frame_id;
      const gtsam::SharedNoiseModel odometry_noise;
      const gtsam::SharedNoiseModel loop_noise;
      VisualOdometry visual_odometry;
      DepthOdometry depth_odometry;
      std::optional<DepthTrack> depth_track;
      gtsam::ISAM2 graph;
      // Graph keys are consecutive indices into this history, including evicted tracking keyframes.
      std::vector<builtin_interfaces::msg::Time> keyframe_stamps;
      std::vector<LoopClosure> loop_closures;
      std::size_t frames_since_insertion = 0;
    };

    void render_feature_images();
    void add_keyframe(
        VisualOdometry::Features features, const builtin_interfaces::msg::Time &stamp,
        const gtsam::Pose3 &initial, const gtsam::NonlinearFactorGraph &factors, bool store_visual_features);
    void apply_loop_closures();
    void advance_depth_track(const std::optional<DepthOdometry::Motion> &motion);
    std::optional<TrackingResult> track(
        VisualOdometry::Features current, const builtin_interfaces::msg::Time &stamp,
        std::optional<VisualOdometry::PoseMatch> visual, const std::optional<DepthOdometry::Motion> &motion);

    std::unique_ptr<State> state_;
    std::optional<builtin_interfaces::msg::Time> keyframe_path_update_stamp_;
    mutable std::mutex feature_image_mutex_;
    std::condition_variable feature_image_ready_;
    std::optional<FeatureImageJob> pending_feature_image_;
    sensor_msgs::msg::Image::ConstSharedPtr feature_image_;
    bool stop_feature_renderer_ = false;
    std::thread feature_renderer_;
  };

} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__EGO_MOTION_ESTIMATOR_HPP_
