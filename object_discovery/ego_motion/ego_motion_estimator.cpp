#include "ego_motion_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "cv_bridge/cv_bridge.h"
#include "gtsam/slam/BetweenFactor.h"
#include "gtsam/slam/PriorFactor.h"
#include "opencv2/calib3d.hpp"
#include "opencv2/imgproc.hpp"
#include "sensor_msgs/image_encodings.hpp"

namespace continual_object_learning
{
  namespace
  {
    constexpr int feature_limit = 650;
    constexpr int feature_grid_columns = 8;
    constexpr int feature_grid_rows = 6;
    constexpr int feature_grid_cells = feature_grid_columns * feature_grid_rows;
    constexpr std::size_t per_cell_target = (feature_limit + feature_grid_cells - 1) / feature_grid_cells;
    constexpr std::size_t concentrated_cell_limit = 2 * per_cell_target;
    constexpr std::size_t distributed_cell_limit = 4 * per_cell_target;
    constexpr int supplemental_fast_threshold = 12;
    constexpr int tracking_inliers = 22;
    constexpr int revisit_inliers = 36;
    constexpr int historical_candidates = 3;
    constexpr std::size_t keyframe_cache_limit = 100;
    constexpr gtsam::Key loop_keyframe_gap = 12;

    float depth_in_meters(const cv::Mat &depth, const cv::Point2f &pixel)
    {
      const int x = cvRound(pixel.x);
      const int y = cvRound(pixel.y);
      if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows)
      {
        return 0.0F;
      }
      const float z = depth.type() == CV_16UC1 ? depth.at<std::uint16_t>(y, x) * 0.001F : depth.at<float>(y, x);
      return std::isfinite(z) && z > 0.0F ? z : 0.0F;
    }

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
  } // namespace

  EgoMotionEstimator::State::State(const sensor_msgs::msg::CameraInfo &info)
      : size(static_cast<int>(info.width), static_cast<int>(info.height)),
        frame_id(info.header.frame_id),
        intrinsics(info.k.data()),
        distortion(cv::Mat(info.d).clone()),
        orb(cv::ORB::create(feature_limit)),
        supplemental_orb(cv::ORB::create(feature_limit)),
        odometry_noise(pose_noise(0.035, 0.04)),
        loop_noise(gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(1.345), pose_noise(0.05, 0.07)))
  {
    supplemental_orb->setFastThreshold(supplemental_fast_threshold);
  }

  std::vector<cv::KeyPoint> EgoMotionEstimator::detect_distributed_keypoints(const cv::Mat &gray)
  {
    std::vector<cv::KeyPoint> candidates;
    state_->orb->detect(gray, candidates);

    const auto bucket_keypoints = [&gray](const std::vector<cv::KeyPoint> &keypoints, std::size_t offset)
    {
      std::array<std::vector<std::size_t>, feature_grid_cells> cells;
      for (std::size_t i = 0; i < keypoints.size(); ++i)
      {
        const auto &keypoint = keypoints[i];
        const auto column = std::clamp(
            static_cast<int>(keypoint.pt.x * feature_grid_columns / gray.cols), 0, feature_grid_columns - 1);
        const auto row = std::clamp(
            static_cast<int>(keypoint.pt.y * feature_grid_rows / gray.rows), 0, feature_grid_rows - 1);
        cells[row * feature_grid_columns + column].push_back(offset + i);
      }
      return cells;
    };

    auto cells = bucket_keypoints(candidates, 0);
    cv::Mat1b sparse_cells(feature_grid_rows, feature_grid_columns);
    std::transform(cells.begin(), cells.end(), sparse_cells.begin(), [](const auto &cell)
                   { return cell.size() < per_cell_target / 2 ? 255 : 0; });
    const bool needs_supplemental_detection = cv::countNonZero(sparse_cells) >= feature_grid_cells / 2;
    const auto cell_limit = needs_supplemental_detection ? concentrated_cell_limit : distributed_cell_limit;
    if (!needs_supplemental_detection && candidates.size() <= feature_limit &&
        std::all_of(cells.begin(), cells.end(), [cell_limit](const auto &cell)
                    { return cell.size() <= cell_limit; }))
    {
      return candidates;
    }
    if (needs_supplemental_detection)
    {
      // Give weaker regions a detection pass without competition from strong cells.
      cv::Mat1b mask;
      cv::resize(sparse_cells, mask, gray.size(), 0, 0, cv::INTER_NEAREST);
      std::vector<cv::KeyPoint> supplemental;
      state_->supplemental_orb->detect(gray, supplemental, mask);
      auto supplemental_cells = bucket_keypoints(supplemental, candidates.size());
      candidates.insert(candidates.end(), supplemental.begin(), supplemental.end());
      for (std::size_t i = 0; i < cells.size(); ++i)
      {
        if (supplemental_cells[i].size() > cells[i].size())
        {
          cells[i] = std::move(supplemental_cells[i]);
        }
      }
    }

    for (auto &cell : cells)
    {
      const auto count = std::min(cell.size(), cell_limit);
      std::partial_sort(cell.begin(), cell.begin() + count, cell.end(),
                        [&candidates](std::size_t left, std::size_t right)
                        { return candidates[left].response > candidates[right].response; });
      cell.resize(count);
    }

    // Take one candidate from each occupied cell before allocating another to any cell.
    std::vector<std::size_t> selected_indices;
    selected_indices.reserve(feature_limit);
    for (std::size_t rank = 0; rank < cell_limit && selected_indices.size() < feature_limit; ++rank)
    {
      for (const auto &cell : cells)
      {
        if (rank < cell.size())
        {
          selected_indices.push_back(cell[rank]);
          if (selected_indices.size() == feature_limit)
          {
            break;
          }
        }
      }
    }
    // Keep detector order for the selected points so descriptor and match ordering is stable.
    std::sort(selected_indices.begin(), selected_indices.end());
    std::vector<cv::KeyPoint> selected;
    selected.reserve(selected_indices.size());
    for (const auto index : selected_indices)
    {
      selected.push_back(candidates[index]);
    }
    return selected;
  }

  EgoMotionEstimator::Features EgoMotionEstimator::extract(
      const cv::Mat &gray, const cv::Mat &depth, std::vector<cv::KeyPoint> *overlay_keypoints)
  {
    Features features;
    auto keypoints = detect_distributed_keypoints(gray);
    if (!keypoints.empty())
    {
      state_->orb->compute(gray, keypoints, features.descriptors);
    }
    if (keypoints.empty())
    {
      return features;
    }

    std::vector<cv::Point2f> raw_pixels;
    cv::KeyPoint::convert(keypoints, raw_pixels);
    // Correct only the feature coordinates, and sample depth at the original pixels.
    const auto &intrinsics = state_->intrinsics;
    cv::undistortPoints(raw_pixels, features.pixels, intrinsics, state_->distortion, cv::noArray(), intrinsics);
    features.points.reserve(raw_pixels.size());
    for (std::size_t i = 0; i < raw_pixels.size(); ++i)
    {
      const float z = depth_in_meters(depth, raw_pixels[i]);
      const auto &pixel = features.pixels[i];
      features.points.emplace_back(
          static_cast<float>((pixel.x - intrinsics(0, 2)) * z / intrinsics(0, 0)),
          static_cast<float>((pixel.y - intrinsics(1, 2)) * z / intrinsics(1, 1)), z);
    }
    if (overlay_keypoints)
    {
      *overlay_keypoints = std::move(keypoints);
    }
    return features;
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

  std::optional<EgoMotionEstimator::PoseMatch> EgoMotionEstimator::match(
      const Features &reference, const Features &current, int minimum_inliers) const
  {
    if (reference.descriptors.rows < minimum_inliers || current.descriptors.rows < minimum_inliers)
    {
      return std::nullopt;
    }

    std::vector<std::vector<cv::DMatch>> neighbors;
    state_->matcher.knnMatch(reference.descriptors, current.descriptors, neighbors, 2);
    std::vector<cv::DMatch> matches;
    for (const auto &pair : neighbors)
    {
      if (pair.size() == 2 && reference.points[pair[0].queryIdx].z > 0.0F &&
          pair[0].distance < 0.75F * pair[1].distance)
      {
        matches.push_back(pair[0]);
      }
    }
    std::sort(matches.begin(), matches.end());

    std::vector<bool> used(current.pixels.size());
    std::vector<cv::Point3f> points;
    std::vector<cv::Point2f> pixels;
    std::vector<float> depths;
    std::vector<int> current_indices;
    for (const auto &match : matches)
    {
      if (!used[match.trainIdx])
      {
        used[match.trainIdx] = true;
        points.push_back(reference.points[match.queryIdx]);
        pixels.push_back(current.pixels[match.trainIdx]);
        depths.push_back(current.points[match.trainIdx].z);
        current_indices.push_back(match.trainIdx);
      }
    }
    if (points.size() < static_cast<std::size_t>(minimum_inliers))
    {
      return std::nullopt;
    }

    cv::Vec3d rotation, translation;
    std::vector<int> inliers;
    if (!cv::solvePnPRansac(points, pixels, state_->intrinsics, cv::noArray(), rotation, translation,
                            false, 100, 2.5F, 0.99, inliers, cv::SOLVEPNP_EPNP))
    {
      return std::nullopt;
    }

    cv::Matx33d current_from_reference;
    cv::Rodrigues(rotation, current_from_reference);
    std::vector<cv::Point3f> accepted_points;
    std::vector<cv::Point2f> accepted_pixels;
    std::vector<int> accepted_indices;
    accepted_indices.reserve(inliers.size());
    for (const int index : inliers)
    {
      const auto &point = points[index];
      const cv::Vec3d reference_point(point.x, point.y, point.z);
      const double z = (current_from_reference * reference_point + translation)[2];
      const float measured = depths[index];
      // With valid depth in both frames, reject correspondences that disagree in 3D.
      if (z > 0.0 && (measured <= 0.0F || std::abs(z - measured) <= 0.04 + 0.025 * z))
      {
        accepted_points.push_back(points[index]);
        accepted_pixels.push_back(pixels[index]);
        accepted_indices.push_back(current_indices[index]);
      }
    }

    const auto count = static_cast<int>(accepted_points.size());
    if (count < minimum_inliers || accepted_points.size() * 3 < points.size())
    {
      return std::nullopt;
    }
    const cv::Rect coverage = cv::boundingRect(accepted_pixels);
    if (coverage.width < state_->size.width / 4 || coverage.height < state_->size.height / 4)
    {
      return std::nullopt;
    }

    cv::solvePnPRefineLM(accepted_points, accepted_pixels, state_->intrinsics, cv::noArray(), rotation, translation);
    if (!cv::checkRange(cv::Mat(rotation)) || !cv::checkRange(cv::Mat(translation)))
    {
      return std::nullopt;
    }
    const gtsam::Vector3 rotation_vector(rotation[0], rotation[1], rotation[2]);
    const gtsam::Point3 position(translation[0], translation[1], translation[2]);
    return PoseMatch{gtsam::Pose3(gtsam::Rot3::Expmap(rotation_vector), position).inverse(),
                     std::move(accepted_indices)};
  }

  gtsam::Pose3 EgoMotionEstimator::pose(const Keyframe &keyframe) const
  {
    return state_->graph.calculateEstimate<gtsam::Pose3>(keyframe.id);
  }

  void EgoMotionEstimator::add_keyframe(
      Features features, const builtin_interfaces::msg::Time &stamp,
      const gtsam::Pose3 &initial, const gtsam::NonlinearFactorGraph &factors)
  {
    const gtsam::Key id = state_->keyframe_stamps.size();
    gtsam::Values values;
    values.insert(id, initial);
    state_->graph.update(factors, values);
    state_->keyframe_stamps.push_back(stamp);
    state_->keyframes.push_back({id, std::move(features)});
    if (state_->keyframes.size() > keyframe_cache_limit)
    {
      // Keep the first view available for relocalization at the start of the sequence.
      state_->keyframes.erase(state_->keyframes.begin() + 1);
    }
    state_->frames_since_insertion = 0;
    keyframe_path_update_stamp_ = stamp;
  }

  std::optional<nav_msgs::msg::Path> EgoMotionEstimator::take_keyframe_path_update()
  {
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

  const EgoMotionEstimator::Keyframe *EgoMotionEstimator::find_revisit(
      const Features &features, bool loop, PoseMatch &best)
  {
    const std::size_t candidate_count = state_->keyframes.size() - 1;
    const std::size_t attempts = std::min(candidate_count, static_cast<std::size_t>(historical_candidates));
    const Keyframe *selected = nullptr;
    for (std::size_t i = 0; i < attempts; ++i)
    {
      const Keyframe &candidate = state_->keyframes[state_->revisit_cursor++ % candidate_count];
      if (loop && state_->keyframe_stamps.size() - candidate.id < loop_keyframe_gap)
      {
        continue;
      }
      auto result = match(candidate.features, features, revisit_inliers);
      if (result && result->inlier_indices.size() > best.inlier_indices.size())
      {
        best = std::move(*result);
        selected = &candidate;
      }
    }
    return selected;
  }

  std::optional<EgoMotionEstimator::TrackingResult> EgoMotionEstimator::track(
      Features current, const builtin_interfaces::msg::Time &stamp)
  {
    const gtsam::Key next_id = state_->keyframe_stamps.size();
    const auto valid_depths = std::count_if(
        current.points.begin(), current.points.end(), [](const auto &point)
        { return point.z > 0.0F; });

    // Very first key-frame
    if (state_->keyframes.empty())
    {
      if (valid_depths < revisit_inliers)
      {
        return std::nullopt;
      }
      gtsam::NonlinearFactorGraph factors;
      factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
          next_id, gtsam::Pose3(), pose_noise(1e-4, 1e-4));
      add_keyframe(std::move(current), stamp, gtsam::Pose3(), factors);
      return TrackingResult{gtsam::Pose3(), {}};
    }

    ++state_->frames_since_insertion;
    const Keyframe &latest = state_->keyframes.back();
    auto tracking = match(latest.features, current, tracking_inliers);

    // tracking failed, try to relocalize against the last few keyframes
    if (!tracking)
    {
      PoseMatch revisit{};
      const Keyframe *reference = find_revisit(current, false, revisit);
      if (!reference)
      {
        return std::nullopt;
      }
      const auto recovered = pose(*reference).compose(revisit.reference_from_camera);
      if (valid_depths >= revisit_inliers)
      {
        gtsam::NonlinearFactorGraph factors;
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            reference->id, next_id, revisit.reference_from_camera, state_->odometry_noise);
        add_keyframe(std::move(current), stamp, recovered, factors);
      }
      return TrackingResult{recovered, std::move(revisit.inlier_indices)};
    }

    const auto relative = tracking->reference_from_camera;
    const auto current_pose = pose(latest).compose(relative);
    const bool moved = relative.translation().norm() > 0.10 ||
                       gtsam::Rot3::Logmap(relative.rotation()).norm() > 0.12;
    if (state_->frames_since_insertion < 5 || !moved || valid_depths < revisit_inliers)
    {
      return TrackingResult{current_pose, std::move(tracking->inlier_indices)};
    }

    gtsam::NonlinearFactorGraph factors;
    factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
        latest.id, next_id, relative, state_->odometry_noise);
    PoseMatch loop{};
    if (const Keyframe *past = find_revisit(current, true, loop))
    {
      factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
          past->id, next_id, loop.reference_from_camera, state_->loop_noise);
    }
    add_keyframe(std::move(current), stamp, current_pose, factors);
    return TrackingResult{pose(state_->keyframes.back()), std::move(tracking->inlier_indices)};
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
    std::optional<TrackingResult> tracking;
    try
    {
      const auto rgb = cv_bridge::toCvShare(rgb_image, {}, encodings::MONO8);
      const auto depth = cv_bridge::toCvShare(depth_image, {});
      auto features = extract(rgb->image, depth->image, render_features ? &job.keypoints : nullptr);
      if (render_features)
      {
        job.image = rgb_image;
      }
      tracking = track(std::move(features), rgb_image.header.stamp);
    }
    catch (const cv_bridge::Exception &)
    {
      return std::nullopt;
    }
    catch (const cv::Exception &)
    {
      // The extracted features are still available if tracking fails inside OpenCV.
    }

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
