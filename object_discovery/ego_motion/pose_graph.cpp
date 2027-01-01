#include "pose_graph.hpp"

#include <algorithm>
#include <stdexcept>

#include "gtsam/linear/GaussianFactorGraph.h"
#include "gtsam/linear/HessianFactor.h"
#include "gtsam/nonlinear/LinearContainerFactor.h"
#include "gtsam/slam/BetweenFactor.h"

namespace continual_object_learning
{
  PoseGraph::PoseGraph()
      : solver_([] {
          gtsam::ISAM2Params params;
          params.findUnusedFactorSlots = true;
          return params;
        }())
  {
  }

  std::size_t PoseGraph::path_index(gtsam::Key id) const
  {
    const auto it = std::lower_bound(keyframes_.begin(), keyframes_.end(), id,
                                     [](const Keyframe &entry, gtsam::Key key) { return entry.id < key; });
    if (it == keyframes_.end() || it->id != id)
    {
      throw std::out_of_range("Pose is no longer in the keyframe path");
    }
    return it - keyframes_.begin();
  }

  void PoseGraph::insert(const builtin_interfaces::msg::Time &stamp, const gtsam::Pose3 &initial,
                         const gtsam::NonlinearFactorGraph &factors)
  {
    const auto id = next_id();
    gtsam::Values values;
    values.insert(id, initial);
    solver_.update(factors, values);
    keyframes_.push_back({id, stamp});
  }

  bool PoseGraph::add_loop_closures(const std::vector<VisualOdometry::LoopMatch> &matches,
                                    const gtsam::SharedNoiseModel &noise)
  {
    gtsam::NonlinearFactorGraph factors;
    for (const auto &match : matches)
    {
      // A background search may finish after either endpoint has left the graph.
      if (!solver_.valueExists(match.reference_id) || !solver_.valueExists(match.keyframe_id))
      {
        continue;
      }
      const auto duplicate = std::any_of(loop_closures_.begin(), loop_closures_.end(), [&](const LoopClosure &loop)
      {
        return loop.reference_id == match.reference_id && loop.keyframe_id == match.keyframe_id;
      });
      if (!duplicate)
      {
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            match.reference_id, match.keyframe_id, match.reference_from_camera, noise);
        loop_closures_.push_back({match.reference_id, match.keyframe_id});
      }
    }
    if (factors.empty())
    {
      return false;
    }
    solver_.update(factors);
    return true;
  }

  void PoseGraph::marginalize(gtsam::Key id)
  {
    // The redundancy policy can choose an interior node of the Bayes tree.
    // Eliminate it from just its incident factors at the current pose estimates.
    const auto &graph = solver_.getFactorsUnsafe();
    const auto &index = solver_.getVariableIndex();
    gtsam::FactorIndices removed = index[id];
    gtsam::NonlinearFactorGraph local;
    for (const auto slot : removed)
    {
      local.push_back(graph.at(slot));
    }
    auto neighbors = local.keys();
    neighbors.erase(id);

    // A leaf attached by one relative measurement contributes no information
    // about the remaining poses once its own pose is unconstrained.
    if (neighbors.empty() || (removed.size() == 1 &&
        dynamic_cast<const gtsam::BetweenFactor<gtsam::Pose3> *>(local.front().get())))
    {
      solver_.update(gtsam::NonlinearFactorGraph{}, gtsam::Values{}, removed);
      return;
    }

    // Repeated visits can leave many independent marginals on the same poses.
    // Keep at most one summary per newest surviving key, merging it in the same solve.
    const auto newest = *neighbors.rbegin();
    for (const auto slot : index[newest])
    {
      const auto &factor = graph.at(slot);
      if (dynamic_cast<const gtsam::LinearContainerFactor *>(factor.get()) &&
          factor->find(id) == factor->end() &&
          *std::max_element(factor->begin(), factor->end()) == newest)
      {
        local.push_back(factor);
        removed.push_back(slot);
      }
    }

    gtsam::Values estimates;
    for (const auto key : local.keys())
    {
      estimates.insert(key, pose(key));
    }
    const auto linear = local.linearize(estimates);
    const auto marginal = gtsam::EliminateCholesky(*linear, gtsam::Ordering{id}).second;
    gtsam::NonlinearFactorGraph replacement;
    replacement.emplace_shared<gtsam::LinearContainerFactor>(*marginal, estimates);
    solver_.update(replacement, gtsam::Values{}, removed);
  }

  bool PoseGraph::prune(const std::vector<VisualOdometry::CachedKeyframe> &cached,
                        std::optional<gtsam::Key> depth_anchor)
  {
    if (keyframes_.empty())
    {
      return false;
    }
    // Both sequences are ordered by the original, potentially sparse graph IDs.
    auto visual = cached.begin();
    const auto latest = keyframes_.back().id;
    auto kept = keyframes_.begin();
    for (const auto &frame : keyframes_)
    {
      while (visual != cached.end() && visual->id < frame.id)
      {
        ++visual;
      }
      if (frame.id == 0 || frame.id == latest || frame.id == depth_anchor ||
          (visual != cached.end() && visual->id == frame.id))
      {
        *kept++ = frame;
      }
      else
      {
        marginalize(frame.id);
      }
    }
    if (kept == keyframes_.end())
    {
      return false;
    }
    keyframes_.erase(kept, keyframes_.end());
    loop_closures_.erase(std::remove_if(loop_closures_.begin(), loop_closures_.end(), [&](const LoopClosure &loop)
    {
      return !solver_.valueExists(loop.reference_id) || !solver_.valueExists(loop.keyframe_id);
    }), loop_closures_.end());
    return true;
  }
} // namespace continual_object_learning
