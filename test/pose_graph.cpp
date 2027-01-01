#include <chrono>
#include <thread>

#include "gtest/gtest.h"
#include "gtsam/slam/BetweenFactor.h"
#include "gtsam/slam/PriorFactor.h"
#include "pose_graph.hpp"

namespace continual_object_learning
{
  namespace
  {
    const auto noise = gtsam::noiseModel::Isotropic::Sigma(6, 0.02);

    gtsam::Pose3 translate(double x)
    {
      return {gtsam::Rot3(), gtsam::Point3(x, 0, 0)};
    }

    void append(PoseGraph &graph, double x, gtsam::Key reference)
    {
      const auto id = graph.next_id();
      gtsam::NonlinearFactorGraph factors;
      if (id == 0)
      {
        factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(0, translate(0), noise);
      }
      else
      {
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            reference, id, graph.pose(reference).between(translate(x)), noise);
      }
      builtin_interfaces::msg::Time stamp;
      stamp.sec = id;
      graph.insert(stamp, translate(x), factors);
    }

    TEST(PoseGraph, PreservesConstraintsAcrossNonconsecutiveRemovals)
    {
      PoseGraph full, compact;
      for (auto *graph : {&full, &compact})
      {
        for (int i = 0; i <= 6; ++i)
        {
          append(*graph, i, i ? i - 1 : 0);
        }
        ASSERT_TRUE(graph->add_loop_closures({{1, 5, translate(4)}, {0, 4, translate(4)}}, noise));
      }
      ASSERT_TRUE(compact.prune({{0}, {2}, {4}, {6}}, std::nullopt));
      EXPECT_EQ(compact.keyframes().size(), 4U);
      EXPECT_EQ(compact.path_index(4), 2U);
      EXPECT_EQ(compact.keyframes()[2].stamp.sec, 4);
      EXPECT_EQ(compact.next_id(), 7U);
      ASSERT_EQ(compact.loop_closures().size(), 1U);
      EXPECT_EQ(compact.loop_closures().front().keyframe_id, 4U);
      EXPECT_FALSE(compact.add_loop_closures({{1, 6, translate(5)}, {0, 3, translate(3)}}, noise));

      // A new measurement should still propagate through the marginalized chain and loop.
      for (auto *graph : {&full, &compact})
      {
        ASSERT_TRUE(graph->add_loop_closures({{0, 6, translate(5.94)}}, noise));
      }
      for (auto id : {0, 2, 4, 6})
      {
        EXPECT_TRUE(compact.pose(id).equals(full.pose(id), 1e-6));
      }
      EXPECT_LT(compact.pose(2).x(), 2.0);
    }

    TEST(PoseGraph, KeepsActiveDepthAnchorUntilReplaced)
    {
      PoseGraph graph;
      append(graph, 0, 0);
      append(graph, 1, 0);
      append(graph, 2, 1);
      EXPECT_FALSE(graph.prune({{0}}, 1));
      append(graph, 3, 1);
      EXPECT_TRUE(graph.prune({{0}}, 3));
      ASSERT_EQ(graph.keyframes().size(), 2U);
      EXPECT_EQ(graph.keyframes().front().id, 0U);
      EXPECT_EQ(graph.keyframes().back().id, 3U);
      EXPECT_TRUE(graph.pose(3).equals(translate(3), 1e-6));
    }

    TEST(PoseGraph, FollowsAsynchronousVisualCacheRemovals)
    {
      using namespace std::chrono_literals;
      PoseGraph graph;
      VisualOdometry visual({640, 480}, cv::Matx33d::eye(), {});
      constexpr auto capacity = VisualOdometry::keyframe_cache_limit;
      for (gtsam::Key id = 0; id < capacity + 40; ++id)
      {
        append(graph, id * 0.01, id ? id - 1 : 0);
        visual.add_keyframe(id, {});
        if (id >= capacity)
        {
          const auto deadline = std::chrono::steady_clock::now() + 5s;
          while (visual.keyframe_count() > capacity && std::chrono::steady_clock::now() < deadline)
          {
            std::this_thread::sleep_for(1ms);
          }
          const auto cached = visual.cached_keyframes();
          ASSERT_EQ(cached.size(), capacity);
          ASSERT_TRUE(graph.prune(cached, id));
          ASSERT_EQ(graph.keyframes().size(), capacity);
          ASSERT_LE(graph.factor_slots(), capacity + 3);
          EXPECT_EQ(graph.next_id(), id + 1);
          EXPECT_EQ(graph.path_index(id), capacity - 1);
          EXPECT_TRUE(graph.pose(id).equals(translate(id * 0.01), 1e-5));
          for (std::size_t i = 0; i < capacity; ++i)
          {
            ASSERT_EQ(graph.keyframes()[i].id, cached[i].id);
          }
        }
      }
    }

    TEST(PoseGraph, BoundsStorageDuringDepthOnlyTracking)
    {
      PoseGraph graph;
      append(graph, 0, 0);
      for (int i = 1; i <= 2000; ++i)
      {
        append(graph, i * 0.01, i - 1);
        graph.prune({{0}}, i);
        ASSERT_EQ(graph.keyframes().size(), 2U);
        ASSERT_LE(graph.factor_slots(), 5U);
      }
      EXPECT_TRUE(graph.pose(2000).equals(translate(20), 1e-5));
    }

    TEST(PoseGraph, MergesRepeatedVisitsToTheSameRetainedViews)
    {
      PoseGraph graph;
      append(graph, 0, 0);
      append(graph, 1, 0);
      for (gtsam::Key id = 2; id < 500; ++id)
      {
        append(graph, 2, 1);
        graph.prune({{0}, {1}}, id);
        ASSERT_TRUE(graph.add_loop_closures({{0, id, translate(2)}}, noise));
        EXPECT_FALSE(graph.add_loop_closures({{0, id, translate(2)}}, noise));
        ASSERT_EQ(graph.keyframes().size(), 3U);
        ASSERT_EQ(graph.loop_closures().size(), 1U);
        ASSERT_LE(graph.factor_slots(), 9U);
      }
      EXPECT_TRUE(graph.pose(499).equals(translate(2), 1e-6));
    }
  } // namespace
} // namespace continual_object_learning
