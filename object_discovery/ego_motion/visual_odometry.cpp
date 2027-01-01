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
    constexpr int feature_limit = KeyframeCoverage::feature_limit;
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
    constexpr std::size_t relocalization_candidates = 5;
    constexpr std::size_t max_history_candidates = 10;
    constexpr std::size_t coverage_candidates = 2;
    constexpr double age_preference_tolerance = 0.05;
    constexpr gtsam::Key loop_keyframe_gap = 5;
    constexpr std::size_t loop_closure_candidates_per_frame = 5;

    std::size_t usable_features(const VisualOdometry::Features &features)
    {
      return std::count_if(features.points.begin(), features.points.end(),
                           [](const auto &point) { return point.z > 0.0F; });
    }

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
    try
    {
      keyframe_deletion_worker_ = std::thread(&VisualOdometry::remove_keyframes, this);
    }
    catch (...)
    {
      stop_workers();
      throw;
    }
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
    deletion_ready_.notify_one();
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
      const Keyframe &keyframe, const Features &current, int minimum_inliers, Overlap *overlap) const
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
    std::vector<int> reference_indices;
    for (const auto &match : matches)
    {
      if (!used[match.trainIdx])
      {
        used[match.trainIdx] = true;
        points.push_back(reference.points[match.queryIdx]);
        pixels.push_back(current.pixels[match.trainIdx]);
        depths.push_back(current.points[match.trainIdx].z);
        current_indices.push_back(match.trainIdx);
        if (overlap)
        {
          reference_indices.push_back(match.queryIdx);
        }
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
        // Only features with depth in both views can substitute for each other as 3D references.
        if (overlap && measured > 0.0F)
        {
          overlap->reference.set(reference_indices[index]);
          overlap->target.set(current_indices[index]);
        }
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
    return usable_features(features) >= revisit_inliers;
  }

  void VisualOdometry::add_keyframe(gtsam::Key id, Features features)
  {
    const auto usable = usable_features(features);
    index_.add(id, features.descriptors);
    CacheEntry entry{{id, std::make_shared<const Features>(std::move(features))},
                     KeyframeCoverage(usable), id >= loop_keyframe_gap};
    {
      const std::lock_guard lock(cache_mutex_);
      keyframes_.push_back(std::move(entry));
      ++cache_revision_;
    }
    deletion_ready_.notify_one();
  }

  std::deque<VisualOdometry::CacheEntry>::iterator VisualOdometry::find_keyframe(gtsam::Key id)
  {
    return std::lower_bound(keyframes_.begin(), keyframes_.end(), id,
                            [](const Keyframe &frame, gtsam::Key key) { return frame.id < key; });
  }

  std::optional<VisualOdometry::PoseMatch> VisualOdometry::match_keyframes(
      const Keyframe &reference, const Keyframe &target)
  {
    Overlap overlap;
    try
    {
      auto result = match(reference, *target.features, revisit_inliers, &overlap);
      if (result)
      {
        const std::lock_guard lock(cache_mutex_);
        record_overlap(reference.id, target.id, overlap);
      }
      return result;
    }
    catch (const cv::Exception &)
    {
      // A failed comparison provides no evidence for removal or loop closure.
      return std::nullopt;
    }
  }

  void VisualOdometry::record_overlap(gtsam::Key reference, gtsam::Key target, const Overlap &overlap)
  {
    if (overlap.reference.count() < revisit_inliers)
    {
      return;
    }
    // The cache can change during matching. Discard results for removed endpoints.
    const auto a = find_keyframe(reference);
    const auto b = find_keyframe(target);
    if (a == keyframes_.end() || a->id != reference || b == keyframes_.end() || b->id != target)
    {
      return;
    }
    const double previous_a = a->coverage.redundancy();
    const double previous_b = b->coverage.redundancy();
    a->coverage.add(target, overlap.reference);
    b->coverage.add(reference, overlap.target);
    if (previous_a != a->coverage.redundancy() || previous_b != b->coverage.redundancy())
    {
      ++cache_revision_;
    }
  }

  VisualOdometry::CacheEntry VisualOdometry::remove_redundant_keyframe()
  {
    // Process bursts in insertion order. Protect the origin and the three newest processed views.
    const auto first = keyframes_.begin() + 1;
    const auto end = keyframes_.begin() + (keyframe_cache_limit + 1 - recent_keyframe_limit);
    const auto best = std::max_element(first, end, [](const auto &a, const auto &b)
                                       { return a.coverage.redundancy() < b.coverage.redundancy(); });
    const auto maximum = best->coverage.redundancy();
    auto victim = end;
    do
    {
      --victim;
    } while (victim->coverage.redundancy() + age_preference_tolerance < maximum);

    auto removed = std::move(*victim);
    keyframes_.erase(victim);
    ++cache_revision_;
    for (auto &frame : keyframes_)
    {
      frame.coverage.remove(removed.id);
    }
    return removed;
  }

  void VisualOdometry::remove_keyframes()
  {
    std::size_t processed = 0;
    while (true)
    {
      std::unique_lock lock(cache_mutex_);
      if (stopping_)
      {
        return;
      }

      // Prioritize nearby comparisons and pruning over historical overlap checks.
      if (processed < keyframes_.size())
      {
        const Keyframe target = keyframes_[processed];
        std::vector<Keyframe> nearby;
        for (auto i = processed; i > 0 && target.id - keyframes_[i - 1].id < loop_keyframe_gap; --i)
        {
          nearby.push_back(keyframes_[i - 1]);
        }
        lock.unlock();
        for (const auto &reference : nearby)
        {
          match_keyframes(reference, target);
        }
        lock.lock();
        ++processed;
        if (processed > keyframe_cache_limit)
        {
          auto removed = remove_redundant_keyframe();
          --processed;
          lock.unlock();
          index_.remove(removed.id);
        }
        continue;
      }

      // Only backfill a short list for revisits and superseded loop jobs.
      const auto entry = std::find_if(keyframes_.rbegin(), keyframes_.rend(), [this](const CacheEntry &frame)
                                      {
                                        return frame.history_pending &&
                                               (!pending_loop_ || pending_loop_->keyframe_id != frame.id);
                                      });
      if (entry == keyframes_.rend())
      {
        deletion_ready_.wait(lock);
        continue;
      }
      entry->history_pending = false;
      const Keyframe target = *entry;
      lock.unlock();
      for (const auto &reference : history_candidates(target.id, coverage_candidates))
      {
        match_keyframes(reference, target);
      }
    }
  }

  std::size_t VisualOdometry::keyframe_count() const
  {
    const std::lock_guard lock(cache_mutex_);
    return keyframes_.size();
  }

  std::size_t VisualOdometry::cache_revision() const
  {
    const std::lock_guard lock(cache_mutex_);
    return cache_revision_;
  }

  std::vector<VisualOdometry::CachedKeyframe> VisualOdometry::cached_keyframes() const
  {
    const std::lock_guard lock(cache_mutex_);
    const auto recent_begin = keyframes_.size() - std::min(keyframes_.size(), recent_keyframe_limit);
    std::vector<CachedKeyframe> cached;
    cached.reserve(keyframes_.size());
    for (std::size_t i = 0; i < keyframes_.size(); ++i)
    {
      cached.push_back({keyframes_[i].id, i >= recent_begin, keyframes_[i].coverage.redundancy()});
    }
    return cached;
  }

  std::vector<VisualOdometry::Keyframe> VisualOdometry::lookup_candidates(const std::vector<gtsam::Key> &ids)
  {
    // Caller holds cache_mutex_. A view may have been removed since the hash lookup.
    std::vector<Keyframe> candidates;
    candidates.reserve(ids.size());
    for (const auto id : ids)
    {
      const auto it = find_keyframe(id);
      if (it != keyframes_.end() && it->id == id)
      {
        candidates.push_back(*it);
      }
    }
    return candidates;
  }

  std::vector<VisualOdometry::Keyframe> VisualOdometry::history_candidates(gtsam::Key target_id, std::size_t limit)
  {
    const auto latest = target_id - loop_keyframe_gap;
    const auto ids = index_.query(target_id, limit, latest);
    const std::lock_guard lock(cache_mutex_);
    auto candidates = lookup_candidates(ids);
    // When the shortlist leaves room, rotate one probe beyond it to sample missed overlap.
    const std::size_t eligible = find_keyframe(latest + 1) - keyframes_.begin();
    if (candidates.size() < max_history_candidates && eligible > candidates.size())
    {
      for (std::size_t i = 0; i < eligible; ++i)
      {
        const auto &probe = keyframes_[exploration_cursor_++ % eligible];
        if (std::find(ids.begin(), ids.end(), probe.id) == ids.end())
        {
          candidates.push_back(probe);
          break;
        }
      }
    }
    return candidates;
  }

  std::optional<VisualOdometry::PoseMatch> VisualOdometry::find_revisit(const Features &features)
  {
    gtsam::Key latest;
    {
      const std::lock_guard lock(cache_mutex_);
      if (keyframes_.size() <= recent_keyframe_limit || features.descriptors.rows < revisit_inliers)
      {
        return std::nullopt;
      }
      latest = keyframes_[keyframes_.size() - recent_keyframe_limit - 1].id;
    }
    const auto ids = index_.query(features.descriptors, relocalization_candidates, latest);
    std::unique_lock lock(cache_mutex_);
    const auto candidates = lookup_candidates(ids);
    lock.unlock();

    std::optional<PoseMatch> best;
    for (const auto &candidate : candidates)
    {
      auto result = match(candidate, features, revisit_inliers);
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
    deletion_ready_.notify_one();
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
      const auto entry = find_keyframe(job.keyframe_id);
      if (entry == keyframes_.end() || entry->id != job.keyframe_id)
      {
        continue;
      }
      entry->history_pending = false;
      lock.unlock();
      const auto candidates = history_candidates(job.keyframe_id, max_history_candidates);
      std::vector<RankedMatch> matches;
      for (const auto &candidate : candidates)
      {
        const auto target = job.target.lock();
        if (!target)
        {
          break;
        }
        auto result = match_keyframes(candidate, {job.keyframe_id, target});
        if (result && job.visual_reference != candidate.id)
        {
          matches.push_back({{result->reference_id, job.keyframe_id, std::move(result->reference_from_camera)},
                             result->inlier_indices.size()});
        }
        const std::lock_guard guard(cache_mutex_);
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
      lock.lock();
      std::transform(matches.begin(), selected_end, std::back_inserter(completed_loops_),
                     [](RankedMatch &candidate) { return std::move(candidate.match); });
      lock.unlock();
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
