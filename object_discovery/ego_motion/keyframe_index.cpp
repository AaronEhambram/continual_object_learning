#include "keyframe_index.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>

namespace continual_object_learning
{
  namespace
  {
    constexpr unsigned hash_tables = 8;
    constexpr unsigned hash_bits = 16;
    constexpr unsigned buckets_per_table = 1U << hash_bits;
  }

  KeyframeIndex::KeyframeIndex() : buckets_(hash_tables * buckets_per_table) {}

  KeyframeIndex::Signature KeyframeIndex::signature(const cv::Mat &descriptors)
  {
    if (descriptors.empty())
    {
      return {};
    }
    CV_Assert(descriptors.type() == CV_8UC1 && descriptors.cols == 32);
    Signature hashes;
    hashes.reserve(hash_tables * descriptors.rows);
    for (int row = 0; row < descriptors.rows; ++row)
    {
      const auto *bytes = descriptors.ptr<std::uint8_t>(row);
      for (unsigned table = 0; table < hash_tables; ++table)
      {
        // Each table samples a disjoint set of bits spread across the descriptor.
        unsigned hash = 0;
        for (unsigned i = 0; i < hash_bits; ++i)
        {
          const auto byte = bytes[2 * i + table % 2];
          const auto bit = (3 * i + table / 2) % 8;
          hash |= ((byte >> bit) & 1U) << i;
        }
        hashes.push_back(table * buckets_per_table + hash);
      }
    }
    // A repeated pattern should contribute at most one vote per bucket per view.
    std::sort(hashes.begin(), hashes.end());
    hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
    return hashes;
  }

  void KeyframeIndex::add(gtsam::Key id, const cv::Mat &descriptors)
  {
    auto hashes = signature(descriptors);
    const std::unique_lock lock(mutex_);
    erase(id);
    for (const auto hash : hashes)
    {
      buckets_[hash].push_back(id);
    }
    signatures_.emplace(id, std::move(hashes));
  }

  void KeyframeIndex::remove(gtsam::Key id)
  {
    const std::unique_lock lock(mutex_);
    erase(id);
  }

  void KeyframeIndex::erase(gtsam::Key id)
  {
    const auto entry = signatures_.find(id);
    if (entry == signatures_.end())
    {
      return;
    }
    for (const auto hash : entry->second)
    {
      auto &bucket = buckets_[hash];
      const auto it = std::find(bucket.begin(), bucket.end(), id);
      *it = bucket.back();
      bucket.pop_back();
    }
    signatures_.erase(entry);
  }

  std::vector<gtsam::Key> KeyframeIndex::query(const cv::Mat &descriptors, std::size_t limit,
                                               gtsam::Key max_id) const
  {
    const auto hashes = signature(descriptors);
    const std::shared_lock lock(mutex_);
    return rank(hashes, limit, max_id);
  }

  std::vector<gtsam::Key> KeyframeIndex::query(gtsam::Key id, std::size_t limit, gtsam::Key max_id) const
  {
    const std::shared_lock lock(mutex_);
    const auto entry = signatures_.find(id);
    return entry == signatures_.end() ? std::vector<gtsam::Key>{} : rank(entry->second, limit, max_id);
  }

  std::vector<gtsam::Key> KeyframeIndex::rank(const Signature &query, std::size_t limit,
                                              gtsam::Key max_id) const
  {
    std::unordered_map<gtsam::Key, double> votes;
    votes.reserve(signatures_.size());
    for (const auto hash : query)
    {
      const auto &bucket = buckets_[hash];
      if (bucket.empty())
      {
        continue;
      }
      // Rare hashes are more discriminative. Normalize for different feature counts.
      const double weight = 1.0 / std::sqrt(bucket.size());
      for (const auto id : bucket)
      {
        if (id <= max_id)
        {
          votes[id] += weight;
        }
      }
    }
    std::vector<gtsam::Key> ids;
    ids.reserve(votes.size());
    for (auto &[id, score] : votes)
    {
      score /= std::sqrt(signatures_.at(id).size());
      ids.push_back(id);
    }
    const auto count = std::min(limit, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + count, ids.end(), [&](gtsam::Key a, gtsam::Key b)
    {
      const auto left = votes.at(a);
      const auto right = votes.at(b);
      return left == right ? a < b : left > right;
    });
    ids.resize(count);
    return ids;
  }
} // namespace continual_object_learning
