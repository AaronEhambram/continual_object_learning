#include "ego_motion_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>

#include "cv_bridge/cv_bridge.h"
#include "gtsam/slam/BetweenFactor.h"
#include "gtsam/slam/PriorFactor.h"
#include "opencv2/imgproc.hpp"
#include "sensor_msgs/image_encodings.hpp"

namespace continual_object_learning
{
  namespace
  {
    constexpr double visual_rotation_sigma = 0.035;
    constexpr double visual_translation_sigma = 0.04;

    geometry_msgs::msg::Pose to_message(const gtsam::Pose3 &pose)
    {
      geometry_msgs::msg::Pose message;
      const auto position = pose.translation();
      const auto orientation = pose.rotation().toQuaternion();
      message.position.x = position.x();
      message.position.y = position.y();
      message.position.z = position.z();
      message.orientation.w = orientation.w();
      message.orientation.x = orientation.x();
      message.orientation.y = orientation.y();
      message.orientation.z = orientation.z();
      return message;
    }

    gtsam::SharedNoiseModel pose_noise(double radians, double meters)
    {
      return gtsam::noiseModel::Diagonal::Sigmas(
          (gtsam::Vector6() << radians, radians, radians, meters, meters, meters).finished());
    }

    gtsam::Matrix6 visual_odometry_covariance()
    {
      return (gtsam::Vector6() << visual_rotation_sigma * visual_rotation_sigma,
              visual_rotation_sigma * visual_rotation_sigma, visual_rotation_sigma * visual_rotation_sigma,
              visual_translation_sigma * visual_translation_sigma, visual_translation_sigma * visual_translation_sigma,
              visual_translation_sigma * visual_translation_sigma)
          .finished()
          .asDiagonal();
    }
  } // namespace

  EgoMotionEstimator::State::State(const sensor_msgs::msg::CameraInfo &info)
      : size(static_cast<int>(info.width), static_cast<int>(info.height)),
        frame_id(info.header.frame_id),
        odometry_noise(pose_noise(visual_rotation_sigma, visual_translation_sigma)),
        loop_noise(gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(1.345), pose_noise(0.05, 0.07))),
        visual_odometry(size, cv::Matx33d(info.k.data()), cv::Mat(info.d)),
        depth_odometry(size, cv::Matx33d(info.k.data()), cv::Mat(info.d))
  {
  }

  void EgoMotionEstimator::render_feature_images()
  {
    namespace encodings = sensor_msgs::image_encodings;
    while (true)
    {
      std::unique_lock lock(feature_image_mutex_);
      feature_image_ready_.wait(lock, [this]
                                { return stop_feature_renderer_ || pending_feature_image_.has_value(); });
      if (stop_feature_renderer_)
      {
        return;
      }
      auto job = std::move(*pending_feature_image_);
      pending_feature_image_.reset();
      lock.unlock();

      try
      {
        const auto color = cv_bridge::toCvShare(job.image, {}, encodings::BGR8);
        cv::Mat annotated;
        cv::drawKeypoints(color->image, job.keypoints, annotated, cv::Scalar(0, 255, 0));
        for (const int index : job.inlier_indices)
        {
          cv::circle(annotated, job.keypoints[index].pt, 4, cv::Scalar(255, 0, 0), cv::FILLED, cv::LINE_AA);
        }
        auto image = cv_bridge::CvImage(job.image.header, encodings::BGR8, annotated).toImageMsg();
        const std::lock_guard image_lock(feature_image_mutex_);
        feature_image_ = std::move(image);
      }
      catch (const cv_bridge::Exception &)
      {
        // A visualization conversion failure does not invalidate tracking.
      }
      catch (const cv::Exception &)
      {
        // Skip frames that OpenCV cannot draw.
      }
    }
  }

  sensor_msgs::msg::Image::ConstSharedPtr EgoMotionEstimator::latest_feature_image() const
  {
    const std::lock_guard lock(feature_image_mutex_);
    return feature_image_;
  }

  void EgoMotionEstimator::add_keyframe(
      VisualOdometry::Features features, const builtin_interfaces::msg::Time &stamp,
      const gtsam::Pose3 &initial, const gtsam::NonlinearFactorGraph &factors, bool store_visual_features)
  {
    const gtsam::Key id = state_->keyframe_stamps.size();
    gtsam::Values values;
    values.insert(id, initial);
    state_->graph.update(factors, values);
    state_->keyframe_stamps.push_back(stamp);
    if (store_visual_features)
    {
      state_->visual_odometry.add_keyframe(id, std::move(features));
    }
    state_->depth_track = DepthTrack{id, gtsam::Pose3(), gtsam::Matrix6::Zero(), 1.0, true, true};
    state_->frames_since_insertion = 0;
    keyframe_path_update_stamp_ = stamp;
  }

  void EgoMotionEstimator::apply_loop_closures()
  {
    if (!state_)
    {
      return;
    }
    const auto matches = state_->visual_odometry.take_loop_closures();
    if (matches.empty())
    {
      return;
    }

    gtsam::NonlinearFactorGraph factors;
    const auto keyframe_count = state_->keyframe_stamps.size();
    std::vector<LoopClosure> closures;
    for (const auto &match : matches)
    {
      if (match.reference_id < keyframe_count && match.keyframe_id < keyframe_count)
      {
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            match.reference_id, match.keyframe_id, match.reference_from_camera, state_->loop_noise);
        closures.push_back({match.reference_id, match.keyframe_id});
      }
    }
    if (!factors.empty())
    {
      state_->graph.update(factors);
      state_->loop_closures.insert(state_->loop_closures.end(), closures.begin(), closures.end());
      keyframe_path_update_stamp_ = state_->keyframe_stamps.back();
    }
  }

  std::optional<nav_msgs::msg::Path> EgoMotionEstimator::take_keyframe_path_update()
  {
    apply_loop_closures();
    if (!keyframe_path_update_stamp_)
    {
      return std::nullopt;
    }

    nav_msgs::msg::Path path;
    path.header.frame_id = "map";
    path.header.stamp = *keyframe_path_update_stamp_;
    if (state_ && !state_->keyframe_stamps.empty())
    {
      const auto poses = state_->graph.calculateEstimate();
      path.poses.reserve(state_->keyframe_stamps.size());
      for (std::size_t i = 0; i < state_->keyframe_stamps.size(); ++i)
      {
        auto &entry = path.poses.emplace_back();
        entry.header.frame_id = path.header.frame_id;
        entry.header.stamp = state_->keyframe_stamps[i];
        entry.pose = to_message(poses.at<gtsam::Pose3>(i));
      }
    }
    keyframe_path_update_stamp_.reset();
    return path;
  }

  const std::vector<EgoMotionEstimator::LoopClosure> &EgoMotionEstimator::loop_closures() const
  {
    static const std::vector<LoopClosure> empty;
    return state_ ? state_->loop_closures : empty;
  }

  std::vector<VisualOdometry::CachedKeyframe> EgoMotionEstimator::cached_visual_keyframes() const
  {
    return state_ ? state_->visual_odometry.cached_keyframes() : std::vector<VisualOdometry::CachedKeyframe>{};
  }

  std::size_t EgoMotionEstimator::visual_cache_revision() const
  {
    return state_ ? state_->visual_odometry.cache_revision() : 0;
  }

  void EgoMotionEstimator::advance_depth_track(const std::optional<DepthOdometry::Motion> &motion)
  {
    if (!motion || !state_->depth_track)
    {
      state_->depth_track.reset();
      return;
    }
    auto &depth = *state_->depth_track;
    // Compose right-perturbation uncertainties in the current camera frame.
    const auto adjoint = motion->previous_from_camera.inverse().AdjointMap();
    depth.covariance = (adjoint * depth.covariance * adjoint.transpose() + motion->covariance).eval();
    depth.anchor_from_camera = depth.anchor_from_camera.compose(motion->previous_from_camera);
    depth.quality = std::min(depth.quality, motion->quality);
    depth.fully_constrained = depth.fully_constrained && motion->fully_constrained;
  }

  std::optional<EgoMotionEstimator::TrackingResult> EgoMotionEstimator::track(
      VisualOdometry::Features current, const builtin_interfaces::msg::Time &stamp,
      std::optional<VisualOdometry::PoseMatch> visual, const std::optional<DepthOdometry::Motion> &motion)
  {
    const gtsam::Key next_id = state_->keyframe_stamps.size();
    const bool usable_visual_keyframe = state_->visual_odometry.can_add_keyframe(current);

    if (next_id == 0)
    {
      if (!usable_visual_keyframe)
      {
        return std::nullopt;
      }
      gtsam::NonlinearFactorGraph factors;
      factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
          next_id, gtsam::Pose3(), pose_noise(1e-4, 1e-4));
      add_keyframe(std::move(current), stamp, gtsam::Pose3(), factors, true);
      return TrackingResult{gtsam::Pose3(), {}};
    }

    ++state_->frames_since_insertion;
    advance_depth_track(motion);

    gtsam::Pose3 current_pose;
    gtsam::Matrix6 depth_covariance;
    if (visual)
    {
      current_pose = state_->graph.calculateEstimate<gtsam::Pose3>(visual->reference_id)
                         .compose(visual->reference_from_camera);
    }
    if (state_->depth_track)
    {
      const auto &depth = *state_->depth_track;
      const auto depth_pose = state_->graph.calculateEstimate<gtsam::Pose3>(depth.anchor)
                                  .compose(depth.anchor_from_camera);
      const double visual_quality = visual ? visual->quality : 0.0;
      // A chain seeded by an ORB pose partly reuses its measurement.
      const double weight = depth.quality * (1.0 - 0.75 * visual_quality) *
                            (depth.anchored_at_keyframe ? 1.0 : 0.5);
      depth_covariance = depth.covariance / weight;
      if (visual)
      {
        const auto difference = gtsam::Pose3::Logmap(current_pose.between(depth_pose));
        const auto visual_covariance = visual_odometry_covariance();
        const gtsam::Matrix6 combined = depth_covariance + visual_covariance;
        const gtsam::Vector6 innovation = combined.ldlt().solve(difference);
        if (difference.dot(innovation) < 16.8 && difference.tail<3>().norm() < 0.25)
        {
          current_pose = current_pose.compose(gtsam::Pose3::Expmap(visual_covariance * innovation));
        }
        else if (!visual->relocalized && visual_quality < 0.35 && depth.quality > 0.55 &&
                 depth.fully_constrained && depth_covariance.diagonal().maxCoeff() < 0.04)
        {
          visual.reset();
          current_pose = depth_pose;
        }
        else
        {
          // A visually verified pose can re-anchor ICP after drift or foreground motion.
          state_->depth_track.reset();
        }
      }
      else if (depth.fully_constrained && depth_covariance.diagonal().maxCoeff() < 0.04)
      {
        current_pose = depth_pose;
      }
      else
      {
        return std::nullopt;
      }
    }
    else if (!visual)
    {
      return std::nullopt;
    }

    const auto latest_pose = state_->graph.calculateEstimate<gtsam::Pose3>(next_id - 1);
    const auto relative = latest_pose.between(current_pose);
    const bool moved = relative.translation().norm() > 0.10 ||
                       gtsam::Rot3::Logmap(relative.rotation()).norm() > 0.12;
    const bool visual_revisit = visual && visual->relocalized && usable_visual_keyframe;
    const bool resume_visual = !visual && usable_visual_keyframe;
    const bool insert = visual_revisit ||
                        (state_->frames_since_insertion >= 5 &&
                         (resume_visual || (moved && (usable_visual_keyframe || state_->depth_track))));
    if (insert)
    {
      gtsam::NonlinearFactorGraph factors;
      if (visual)
      {
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            visual->reference_id, next_id, visual->reference_from_camera, state_->odometry_noise);
      }
      if (state_->depth_track)
      {
        const auto &depth = *state_->depth_track;
        const auto noise = gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(1.345),
            gtsam::noiseModel::Gaussian::Covariance(depth_covariance));
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            depth.anchor, next_id, depth.anchor_from_camera, noise);
      }
      add_keyframe(std::move(current), stamp, current_pose, factors, usable_visual_keyframe);
      if (usable_visual_keyframe && !visual_revisit)
      {
        const auto reference = visual ? std::optional{visual->reference_id} : std::nullopt;
        state_->visual_odometry.queue_loop_closure(next_id, reference);
      }
      current_pose = state_->graph.calculateEstimate<gtsam::Pose3>(next_id);
    }
    else if (visual && (!state_->depth_track || !state_->depth_track->fully_constrained))
    {
      state_->depth_track = DepthTrack{visual->reference_id, visual->reference_from_camera,
                                       visual_odometry_covariance(), 1.0, true, false};
    }
    return TrackingResult{current_pose, visual ? std::move(visual->inlier_indices) : std::vector<int>{}};
  }

  EgoMotionEstimator::EgoMotionEstimator()
      : feature_renderer_(&EgoMotionEstimator::render_feature_images, this)
  {
  }

  EgoMotionEstimator::~EgoMotionEstimator()
  {
    {
      const std::lock_guard lock(feature_image_mutex_);
      stop_feature_renderer_ = true;
    }
    feature_image_ready_.notify_one();
    feature_renderer_.join();
  }

  bool EgoMotionEstimator::set_calibration(const sensor_msgs::msg::CameraInfo &info)
  {
    if (state_ && !state_->keyframe_stamps.empty())
    {
      keyframe_path_update_stamp_ = info.header.stamp;
    }
    const auto finite = [](double value)
    { return std::isfinite(value); };
    const bool valid_distortion = info.d.empty() ||
                                  (info.distortion_model == "plumb_bob" && info.d.size() == 5) ||
                                  (info.distortion_model == "rational_polynomial" && info.d.size() == 8);
    if (info.width == 0 || info.height == 0 || info.header.frame_id.empty() ||
        info.width > static_cast<unsigned int>(std::numeric_limits<int>::max()) ||
        info.height > static_cast<unsigned int>(std::numeric_limits<int>::max()) ||
        !std::all_of(info.k.begin(), info.k.end(), finite) || info.k[0] <= 0.0 || info.k[4] <= 0.0 ||
        !valid_distortion || !std::all_of(info.d.begin(), info.d.end(), finite))
    {
      state_.reset();
      return false;
    }
    state_ = std::make_unique<State>(info);
    return true;
  }

  std::optional<geometry_msgs::msg::Pose> EgoMotionEstimator::estimate_pose(
      const sensor_msgs::msg::Image &rgb_image, const sensor_msgs::msg::Image &depth_image,
      bool render_features)
  {
    namespace encodings = sensor_msgs::image_encodings;
    if (!state_ || rgb_image.header.frame_id != state_->frame_id ||
        depth_image.header.frame_id != state_->frame_id ||
        rgb_image.width != static_cast<unsigned int>(state_->size.width) ||
        rgb_image.height != static_cast<unsigned int>(state_->size.height) ||
        depth_image.width != rgb_image.width || depth_image.height != rgb_image.height ||
        (depth_image.encoding != encodings::TYPE_16UC1 && depth_image.encoding != encodings::TYPE_32FC1))
    {
      return std::nullopt;
    }

    FeatureImageJob job;
    VisualOdometry::Features features;
    std::future<std::optional<DepthOdometry::Motion>> depth_result;
    std::optional<VisualOdometry::PoseMatch> visual;

    const auto depth = cv_bridge::toCvShare(depth_image, {}, {});
    // run depth odometry
    depth_result = std::async(std::launch::async, &DepthOdometry::estimate,
                              &state_->depth_odometry, depth->image, rgb_image.header.stamp);
    const auto rgb = cv_bridge::toCvShare(rgb_image, {}, encodings::MONO8);
    // run visual odometry
    features = state_->visual_odometry.extract(rgb->image, depth->image, render_features ? &job.keypoints : nullptr);
    if (render_features)
    {
      job.image = rgb_image;
    }
    visual = state_->visual_odometry.estimate(features);

    if (!depth_result.valid())
    {
      return std::nullopt;
    }
    const auto motion = depth_result.get();
    apply_loop_closures();
    auto tracking = track(std::move(features), rgb_image.header.stamp, std::move(visual), motion);

    // feature image
    if (!job.image.data.empty())
    {
      if (tracking)
      {
        job.inlier_indices = std::move(tracking->inlier_indices);
      }
      {
        const std::lock_guard lock(feature_image_mutex_);
        // Keep only the newest frame waiting to be drawn.
        pending_feature_image_ = std::move(job);
      }
      feature_image_ready_.notify_one();
    }

    return tracking ? std::optional{to_message(tracking->map_from_camera)} : std::nullopt;
  }

} // namespace continual_object_learning
