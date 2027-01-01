#ifndef CONTINUAL_OBJECT_LEARNING__KEYFRAME_INDEX_HPP_
#define CONTINUAL_OBJECT_LEARNING__KEYFRAME_INDEX_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "gtsam/inference/Key.h"
#include "opencv2/core.hpp"

namespace continual_object_learning
{
  // Inverted file for 256-bit ORB descriptors. The index owns only hash signatures.
  class KeyframeIndex
  {
  public:
    KeyframeIndex();

    void add(gtsam::Key id, const cv::Mat &descriptors);
    void remove(gtsam::Key id);

    // Cut off recent frames before ranking so they cannot consume candidate slots.
    std::vector<gtsam::Key> query(const cv::Mat &descriptors, std::size_t limit,
                                  gtsam::Key max_id = std::numeric_limits<gtsam::Key>::max()) const;
    std::vector<gtsam::Key> query(gtsam::Key id, std::size_t limit, gtsam::Key max_id) const;

  private:
    using Signature = std::vector<std::uint32_t>;
    static Signature signature(const cv::Mat &descriptors);
    std::vector<gtsam::Key> rank(const Signature &query, std::size_t limit, gtsam::Key max_id) const;
    void erase(gtsam::Key id);

    mutable std::shared_mutex mutex_;
    std::vector<std::vector<gtsam::Key>> buckets_;
    std::unordered_map<gtsam::Key, Signature> signatures_;
  };
} // namespace continual_object_learning

#endif // CONTINUAL_OBJECT_LEARNING__KEYFRAME_INDEX_HPP_
