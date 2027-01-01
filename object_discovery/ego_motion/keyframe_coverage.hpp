#ifndef CONTINUAL_OBJECT_LEARNING__KEYFRAME_COVERAGE_HPP_
#define CONTINUAL_OBJECT_LEARNING__KEYFRAME_COVERAGE_HPP_

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <unordered_map>

#include "gtsam/inference/Key.h"

namespace continual_object_learning
{
  // Indices refer to the features of this view, even when it was the match target.
  class KeyframeCoverage
  {
  public:
    static constexpr int feature_limit = 700;
    using Mask = std::bitset<feature_limit>;

    explicit KeyframeCoverage(std::size_t usable) : usable_(usable) {}

    void add(gtsam::Key other, const Mask &features)
    {
      if (neighbors_.emplace(other, features).second)
      {
        include(features);
      }
    }

    void remove(gtsam::Key other)
    {
      if (neighbors_.erase(other) == 0)
      {
        return;
      }
      // A feature shared with multiple views stays covered until its last support disappears.
      covered_.reset();
      strongest_ = 0;
      for (const auto &neighbor : neighbors_)
      {
        include(neighbor.second);
        if (strongest_ == usable_)
        {
          break;
        }
      }
    }

    double redundancy() const
    {
      if (usable_ == 0)
      {
        return 0.0;
      }
      // Relocalization needs enough matches in a single view, even with full union coverage.
      constexpr double single_view_weight = 0.25;
      return ((1.0 - single_view_weight) * covered_.count() + single_view_weight * strongest_) / usable_;
    }

  private:
    void include(const Mask &features)
    {
      covered_ |= features;
      strongest_ = std::max(strongest_, features.count());
    }

    std::size_t usable_;
    std::unordered_map<gtsam::Key, Mask> neighbors_;
    Mask covered_;
    std::size_t strongest_ = 0;
  };
} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__KEYFRAME_COVERAGE_HPP_
