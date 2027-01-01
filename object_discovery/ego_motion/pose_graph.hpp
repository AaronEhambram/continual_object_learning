#ifndef CONTINUAL_OBJECT_LEARNING__POSE_GRAPH_HPP_
#define CONTINUAL_OBJECT_LEARNING__POSE_GRAPH_HPP_

#include <cstddef>
#include <optional>
#include <vector>

#include "builtin_interfaces/msg/time.hpp"
#include "gtsam/nonlinear/ISAM2.h"
#include "visual_odometry.hpp"

namespace continual_object_learning
{
  class PoseGraph
  {
  public:
    struct Keyframe
    {
      gtsam::Key id;
      builtin_interfaces::msg::Time stamp;
    };

    struct LoopClosure
    {
      gtsam::Key reference_id;
      gtsam::Key keyframe_id;
    };

    PoseGraph();

    // The latest pose always survives pruning. IDs are never recycled within a session.
    gtsam::Key next_id() const { return keyframes_.empty() ? 0 : keyframes_.back().id + 1; }
    const std::vector<Keyframe> &keyframes() const { return keyframes_; }
    const std::vector<LoopClosure> &loop_closures() const { return loop_closures_; }
    std::size_t path_index(gtsam::Key id) const;
    gtsam::Pose3 pose(gtsam::Key id) const { return solver_.calculateEstimate<gtsam::Pose3>(id); }
    std::size_t factor_slots() const { return solver_.getFactorsUnsafe().size(); }

    void insert(const builtin_interfaces::msg::Time &stamp, const gtsam::Pose3 &initial,
                const gtsam::NonlinearFactorGraph &factors);
    bool add_loop_closures(const std::vector<VisualOdometry::LoopMatch> &matches,
                           const gtsam::SharedNoiseModel &noise);
    bool prune(const std::vector<VisualOdometry::CachedKeyframe> &cached,
               std::optional<gtsam::Key> depth_anchor);

  private:
    void marginalize(gtsam::Key id);

    gtsam::ISAM2 solver_;
    std::vector<Keyframe> keyframes_;
    std::vector<LoopClosure> loop_closures_;
  };
} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__POSE_GRAPH_HPP_
