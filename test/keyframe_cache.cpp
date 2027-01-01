#include <chrono>
#include <thread>
#include <utility>

#include "gtest/gtest.h"
#include "visual_odometry.hpp"

namespace continual_object_learning
{
  namespace
  {
    using namespace std::chrono_literals;
    constexpr int cache_limit = VisualOdometry::keyframe_cache_limit;
    const cv::Matx33d intrinsics(525, 0, 320, 0, 525, 240, 0, 0, 1);

    // Every prefix observes a subset of the same nonplanar scene, with valid RGB-D geometry.
    VisualOdometry::Features scene(int count, unsigned seed = 501)
    {
      VisualOdometry::Features features;
      features.descriptors.create(count, 32, CV_8U);
      cv::RNG rng(seed);
      rng.fill(features.descriptors, cv::RNG::UNIFORM, 0, 256);
      for (int i = 0; i < count; ++i)
      {
        const float u = 50 + 60 * (i % 10);
        const float v = 40 + 43 * (i / 10);
        const float z = 1.0F + (i % 7) * 0.1F;
        features.pixels.emplace_back(u, v);
        features.points.emplace_back((u - 320) * z / 525, (v - 240) * z / 525, z);
      }
      return features;
    }

    template <typename Predicate>
    bool wait_for(Predicate ready)
    {
      const auto deadline = std::chrono::steady_clock::now() + 5s;
      while (!ready())
      {
        if (std::chrono::steady_clock::now() >= deadline)
        {
          return false;
        }
        std::this_thread::sleep_for(1ms);
      }
      return true;
    }

    TEST(KeyframeCoverage, CountsSharedFeaturesOnceAndRemovesOnlyLostSupport)
    {
      KeyframeCoverage view(8);
      view.add(12, KeyframeCoverage::Mask(0b00001111));
      view.add(23, KeyframeCoverage::Mask(0b00111100));
      EXPECT_DOUBLE_EQ(view.redundancy(), (0.75 * 6 + 0.25 * 4) / 8);
      view.add(34, KeyframeCoverage::Mask(0b00111111));
      EXPECT_DOUBLE_EQ(view.redundancy(), 0.75);
      view.remove(34);
      view.remove(12);
      EXPECT_DOUBLE_EQ(view.redundancy(), 0.5);
      view.remove(23);
      EXPECT_DOUBLE_EQ(view.redundancy(), 0.0);
    }

    TEST(KeyframeCache, IgnoresMissingAndInconsistentDepthForCoverage)
    {
      VisualOdometry odometry({640, 480}, intrinsics, {});
      odometry.add_keyframe(0, scene(100));
      auto target = scene(100);
      for (int i = 0; i < 20; ++i)
      {
        target.points[i].z = 0;
      }
      for (int i = 20; i < 30; ++i)
      {
        target.points[i].z += 1.0F;
      }
      odometry.add_keyframe(1, std::move(target));
      ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes()[0].redundancy > 0.0; }));
      const auto cache = odometry.cached_keyframes();
      EXPECT_DOUBLE_EQ(cache[0].redundancy, 70.0 / 100);
      EXPECT_DOUBLE_EQ(cache[1].redundancy, 70.0 / 80);
    }

    TEST(KeyframeCache, PrefersOlderViewsOnlyWithinTolerance)
    {
      for (const int count : {80, 96})
      {
        VisualOdometry odometry({640, 480}, intrinsics, {});
        odometry.add_keyframe(0, {});
        odometry.add_keyframe(1, scene(count));
        odometry.add_keyframe(2, scene(100));
        ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes()[1].redundancy == 1.0; }));
        EXPECT_DOUBLE_EQ(odometry.cached_keyframes()[2].redundancy, count / 100.0);

        // Empty views isolate this pair from other matches during a burst.
        for (int i = 3; i <= cache_limit; ++i)
        {
          odometry.add_keyframe(i, {});
        }
        ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes().size() == cache_limit; }));
        const auto cache = odometry.cached_keyframes();
        EXPECT_EQ(cache[1].id, count == 80 ? 2U : 1U);
        EXPECT_EQ(cache[1].redundancy, 0.0);
        EXPECT_EQ(cache[2].id, 3U);
      }
    }

    TEST(KeyframeCache, ProtectsOriginAndThreeRecentViews)
    {
      VisualOdometry odometry({640, 480}, intrinsics, {});
      odometry.add_keyframe(0, scene(100));
      for (int i = 1; i < cache_limit - 2; ++i)
      {
        odometry.add_keyframe(i, {});
      }
      for (int i = cache_limit - 2; i <= cache_limit; ++i)
      {
        odometry.add_keyframe(i, scene(100));
      }
      ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes().size() == cache_limit; }));
      const auto cache = odometry.cached_keyframes();
      EXPECT_EQ(cache.front().id, 0U);
      EXPECT_FALSE(cache[cache_limit - 4].recent);
      for (int i = cache_limit - 3; i < cache_limit; ++i)
      {
        EXPECT_TRUE(cache[i].recent);
        EXPECT_EQ(cache[i].id, i + 1U);
        EXPECT_EQ(cache[i].redundancy, 1.0);
      }
    }

    TEST(KeyframeCache, RelocalizesToEarlyViewsAfterManyRepeatedObservations)
    {
      VisualOdometry odometry({640, 480}, intrinsics, {});
      for (int i = 0; i < 10; ++i)
      {
        odometry.add_keyframe(i, scene(64, 100 + i));
      }
      const auto repeated = scene(64, 110);
      for (int i = 10; i < cache_limit + 20; ++i)
      {
        odometry.add_keyframe(i, repeated);
        if (i % 5 == 0)
        {
          odometry.queue_loop_closure(i, i - 1);
        }
      }
      ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes().size() == cache_limit; }));
      for (gtsam::Key id = 0; id < 10; ++id)
      {
        const auto query = scene(64, 100 + id);
        // Five historical candidates per estimate, enough attempts for a full cache pass.
        std::optional<VisualOdometry::PoseMatch> result;
        for (int attempt = 0; attempt < (cache_limit + 4) / 5 && !result; ++attempt)
        {
          result = odometry.estimate(query);
        }
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->relocalized);
        EXPECT_EQ(result->reference_id, id);
      }
    }

    TEST(KeyframeCache, BackfillsSkippedSearchesAndKeepsVisualReferenceOutOfLoopEdges)
    {
      VisualOdometry odometry({640, 480}, intrinsics, {});
      odometry.add_keyframe(0, scene(80));
      odometry.add_keyframe(20, scene(100));
      ASSERT_TRUE(wait_for([&] { return odometry.cached_keyframes()[1].redundancy == 0.8; }));
      odometry.add_keyframe(40, scene(100));
      odometry.queue_loop_closure(40, 20);
      std::vector<VisualOdometry::LoopMatch> loops;
      ASSERT_TRUE(wait_for([&] {
        loops = odometry.take_loop_closures();
        return !loops.empty();
      }));
      ASSERT_EQ(loops.size(), 1U);
      EXPECT_EQ(loops.front().reference_id, 0U);
      EXPECT_EQ(loops.front().keyframe_id, 40U);
      EXPECT_EQ(odometry.cached_keyframes()[2].redundancy, 1.0);
    }
  } // namespace
} // namespace continual_object_learning
