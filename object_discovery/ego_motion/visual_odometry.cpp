#include "visual_odometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>

#include "opencv2/calib3d.hpp"
#include "opencv2/imgproc.hpp"

namespace continual_object_learning
{
  namespace
  {
    constexpr int feature_limit = 700;
    constexpr int feature_grid_columns = 8;
    constexpr int feature_grid_rows = 6;
    constexpr int feature_grid_cells = feature_grid_columns * feature_grid_rows;
    constexpr std::size_t per_cell_target = (feature_limit + feature_grid_cells - 1) / feature_grid_cells;
    constexpr std::size_t concentrated_cell_limit = 2 * per_cell_target;
    constexpr std::size_t distributed_cell_limit = 4 * per_cell_target;
    constexpr int supplemental_fast_threshold = 12;
    constexpr int tracking_inliers = 22;
    constexpr int revisit_inliers = 25;
    constexpr float ratio_threshold = 0.82;
    constexpr std::size_t recent_keyframe_limit = 3;
    constexpr std::size_t historical_candidates = 5;
    constexpr std::size_t keyframe_cache_limit = 300;
    constexpr gtsam::Key loop_keyframe_gap = 5;
    constexpr std::size_t loop_closure_candidates_per_frame = 5;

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
  } // namespace

  VisualOdometry::VisualOdometry(cv::Size size, const cv::Matx33d &intrinsics, const cv::Mat &distortion)
      : size_(size), intrinsics_(intrinsics), distortion_(distortion.clone()),
        orb_(cv::ORB::create(feature_limit)), supplemental_orb_(cv::ORB::create(feature_limit))
  {
    supplemental_orb_->setFastThreshold(supplemental_fast_threshold);
    loop_worker_ = std::thread(&VisualOdometry::search_loop_closures, this);
    keyframe_deletion_worker_ = std::thread(&VisualOdometry::remove_keyframes, this);
  }

  VisualOdometry::~VisualOdometry()
  {
    stop_workers();
  }

  void VisualOdometry::stop_workers()
  {
    {
      const std::lock_guard lock(cache_mutex_);
      stopping_ = true;
    }
    loop_ready_.notify_one();
    eviction_ready_.notify_one();
    loop_worker_.join();
    if (keyframe_deletion_worker_.joinable())
    {
      keyframe_deletion_worker_.join();
    }
  }

  std::vector<cv::KeyPoint> VisualOdometry::detect_distributed_keypoints(const cv::Mat &gray)
  {
    std::vector<cv::KeyPoint> candidates;
    orb_->detect(gray, candidates);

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
      supplemental_orb_->detect(gray, supplemental, mask);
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

  VisualOdometry::Features VisualOdometry::extract(
      const cv::Mat &gray, const cv::Mat &depth, std::vector<cv::KeyPoint> *overlay_keypoints)
  {
    Features features;
    auto keypoints = detect_distributed_keypoints(gray);
    if (!keypoints.empty())
    {
      orb_->compute(gray, keypoints, features.descriptors);
    }
    if (keypoints.empty())
    {
      return features;
    }

    std::vector<cv::Point2f> raw_pixels;
    cv::KeyPoint::convert(keypoints, raw_pixels);
    // Correct only the feature coordinates, and sample depth at the original pixels.
    cv::undistortPoints(raw_pixels, features.pixels, intrinsics_, distortion_, cv::noArray(), intrinsics_);
    features.points.reserve(raw_pixels.size());
    for (std::size_t i = 0; i < raw_pixels.size(); ++i)
    {
      const float z = depth_in_meters(depth, raw_pixels[i]);
      const auto &pixel = features.pixels[i];
      features.points.emplace_back(
          static_cast<float>((pixel.x - intrinsics_(0, 2)) * z / intrinsics_(0, 0)),
          static_cast<float>((pixel.y - intrinsics_(1, 2)) * z / intrinsics_(1, 1)), z);
    }
    if (overlay_keypoints)
    {
      *overlay_keypoints = std::move(keypoints);
    }
    return features;
  }

  std::optional<VisualOdometry::PoseMatch> VisualOdometry::match(
      const Keyframe &keyframe, const Features &current, int minimum_inliers) const
  {
    const auto &reference = *keyframe.features;
    if (reference.descriptors.rows < minimum_inliers || current.descriptors.rows < minimum_inliers)
    {
      return std::nullopt;
    }

    std::vector<std::vector<cv::DMatch>> neighbors;
    const cv::BFMatcher matcher(cv::NORM_HAMMING);
    matcher.knnMatch(reference.descriptors, current.descriptors, neighbors, 2);
    std::vector<cv::DMatch> matches;
    for (const auto &pair : neighbors)
    {
      if (pair.size() == 2 && reference.points[pair[0].queryIdx].z > 0.0F &&
          pair[0].distance < ratio_threshold * pair[1].distance)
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
    if (!cv::solvePnPRansac(points, pixels, intrinsics_, cv::noArray(), rotation, translation,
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
    if (coverage.width < size_.width / 4 || coverage.height < size_.height / 4)
    {
      return std::nullopt;
    }

    cv::solvePnPRefineLM(accepted_points, accepted_pixels, intrinsics_, cv::noArray(), rotation, translation);
    if (!cv::checkRange(cv::Mat(rotation)) || !cv::checkRange(cv::Mat(translation)))
    {
      return std::nullopt;
    }
    const gtsam::Vector3 rotation_vector(rotation[0], rotation[1], rotation[2]);
    const gtsam::Point3 position(translation[0], translation[1], translation[2]);
    const double quality = std::min(1.0, count / 100.0) * std::min(1.0, count / (0.75 * points.size())) *
                           std::min({1.0, coverage.width / (0.65 * size_.width),
                                     coverage.height / (0.65 * size_.height)});
    return PoseMatch{keyframe.id, gtsam::Pose3(gtsam::Rot3::Expmap(rotation_vector), position).inverse(),
                     std::move(accepted_indices), quality};
  }

  bool VisualOdometry::can_add_keyframe(const Features &features) const
  {
    const auto valid_depths = std::count_if(
        features.points.begin(), features.points.end(), [](const auto &point)
        { return point.z > 0.0F; });
    return valid_depths >= revisit_inliers;
  }

  void VisualOdometry::add_keyframe(gtsam::Key id, Features features)
  {
    Keyframe keyframe{id, std::make_shared<const Features>(std::move(features))};
    {
      const std::lock_guard lock(cache_mutex_);
      keyframes_.push_back(std::move(keyframe));
      if (keyframes_.size() <= keyframe_cache_limit)
      {
        return;
      }
    }
    eviction_ready_.notify_one();
  }

  void VisualOdometry::remove_keyframes()
  {
    while (true)
    {
      std::unique_lock lock(cache_mutex_);
      eviction_ready_.wait(lock, [this] { return stopping_ || keyframes_.size() > keyframe_cache_limit; });
      if (stopping_)
      {
        return;
      }
      // Keep the first view available for relocalization at the start of the sequence.
      const auto evicted = std::move(keyframes_[1]);
      keyframes_.erase(keyframes_.begin() + 1);
      lock.unlock(); // Release the evicted features outside the cache lock.
    }
  }

  std::vector<VisualOdometry::CachedKeyframe> VisualOdometry::cached_keyframes() const
  {
    const std::lock_guard lock(cache_mutex_);
    const auto recent_begin = keyframes_.size() - std::min(keyframes_.size(), recent_keyframe_limit);
    std::vector<CachedKeyframe> cached;
    cached.reserve(keyframes_.size());
    for (std::size_t i = 0; i < keyframes_.size(); ++i)
    {
      cached.push_back({keyframes_[i].id, i >= recent_begin});
    }
    return cached;
  }

  std::optional<VisualOdometry::PoseMatch> VisualOdometry::find_revisit(const Features &features)
  {
    std::array<Keyframe, historical_candidates> candidates;
    std::size_t attempts;
    {
      const std::lock_guard lock(cache_mutex_);
      const auto candidate_count = keyframes_.size() - std::min(keyframes_.size(), recent_keyframe_limit);
      attempts = std::min(candidate_count, historical_candidates);
      for (std::size_t i = 0; i < attempts; ++i)
      {
        candidates[i] = keyframes_[revisit_cursor_++ % candidate_count];
      }
    }
    std::optional<PoseMatch> best;
    for (std::size_t i = 0; i < attempts; ++i)
    {
      auto result = match(candidates[i], features, revisit_inliers);
      if (result && (!best || result->inlier_indices.size() > best->inlier_indices.size()))
      {
        best = std::move(result);
      }
    }
    return best;
  }

  void VisualOdometry::queue_loop_closure(
      gtsam::Key keyframe_id, std::optional<gtsam::Key> visual_reference)
  {
    if (loop_closure_candidates_per_frame == 0 || keyframe_id < loop_keyframe_gap)
    {
      return;
    }
    {
      const std::lock_guard lock(cache_mutex_);
      if (keyframes_.empty() || keyframes_.back().id != keyframe_id ||
          keyframes_.front().id > keyframe_id - loop_keyframe_gap)
      {
        return;
      }
      // Keep the newest waiting search when the worker is busy.
      pending_loop_ = LoopJob{keyframe_id, keyframes_.back().features, visual_reference};
    }
    loop_ready_.notify_one();
  }

  std::vector<VisualOdometry::LoopMatch> VisualOdometry::take_loop_closures()
  {
    const std::lock_guard lock(cache_mutex_);
    return std::exchange(completed_loops_, {});
  }

  void VisualOdometry::search_loop_closures()
  {
    struct RankedMatch
    {
      LoopMatch match;
      std::size_t inlier_count;
    };

    while (true)
    {
      std::unique_lock lock(cache_mutex_);
      loop_ready_.wait(lock, [this] { return stopping_ || pending_loop_.has_value(); });
      if (stopping_)
      {
        return;
      }
      const auto job = std::move(*pending_loop_);
      pending_loop_.reset();
      const auto latest_reference = job.keyframe_id - loop_keyframe_gap;
      std::vector<RankedMatch> matches;
      gtsam::Key next_reference = 0;
      while (true)
      {
        const auto target = job.target.lock();
        if (!target)
        {
          break;
        }
        // Resume by ID because an eviction can shift indices between comparisons.
        const auto it = std::lower_bound(keyframes_.cbegin(), keyframes_.cend(), next_reference,
                                         [](const Keyframe &frame, gtsam::Key id) { return frame.id < id; });
        if (it == keyframes_.cend() || it->id > latest_reference)
        {
          break;
        }
        next_reference = it->id + 1;
        if (job.visual_reference == it->id)
        {
          continue;
        }
        const auto candidate = *it;
        lock.unlock();
        try
        {
          auto result = match(candidate, *target, revisit_inliers);
          if (result)
          {
            matches.push_back({{result->reference_id, job.keyframe_id, std::move(result->reference_from_camera)},
                               result->inlier_indices.size()});
          }
        }
        catch (const cv::Exception &)
        {
          // A failed match does not stop the rest of the search.
        }
        lock.lock();
        if (stopping_)
        {
          return;
        }
      }
      const auto count = std::min(matches.size(), loop_closure_candidates_per_frame);
      const auto selected_end = matches.begin() + count;
      std::partial_sort(matches.begin(), selected_end, matches.end(),
                        [](const RankedMatch &left, const RankedMatch &right)
                        {
                          if (left.inlier_count == right.inlier_count)
                          {
                            return left.match.reference_id < right.match.reference_id;
                          }
                          return left.inlier_count > right.inlier_count;
                        });
      std::transform(matches.begin(), selected_end, std::back_inserter(completed_loops_),
                     [](RankedMatch &candidate) { return std::move(candidate.match); });
    }
  }

  std::optional<VisualOdometry::PoseMatch> VisualOdometry::estimate(const Features &current)
  {
    std::array<Keyframe, recent_keyframe_limit> recent;
    std::size_t recent_count;
    {
      const std::lock_guard lock(cache_mutex_);
      recent_count = std::min(keyframes_.size(), recent_keyframe_limit);
      std::copy_n(keyframes_.rbegin(), recent_count, recent.begin());
    }
    std::optional<PoseMatch> best;
    for (std::size_t i = 0; i < recent_count; ++i)
    {
      auto result = match(recent[i], current, tracking_inliers);
      if (result && (!best || result->quality > best->quality))
      {
        best = std::move(result);
        // The newest match at maximum confidence already wins.
        if (best->quality == 1.0)
        {
          break;
        }
      }
    }
    if (best)
    {
      return best;
    }
    auto revisit = find_revisit(current);
    if (revisit)
    {
      revisit->relocalized = true;
    }
    return revisit;
  }
} // namespace continual_object_learning
