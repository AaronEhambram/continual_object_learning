#include "depth_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include <Eigen/Eigenvalues>

#include "opencv2/calib3d.hpp"
#include "opencv2/imgproc.hpp"

namespace continual_object_learning
{
  namespace
  {
    constexpr double max_frame_gap = 0.18;
    constexpr int min_correspondences = 120;

    double elapsed(const builtin_interfaces::msg::Time &from, const builtin_interfaces::msg::Time &to)
    {
      return (static_cast<double>(to.sec) - from.sec) +
             (static_cast<double>(to.nanosec) - from.nanosec) * 1e-9;
    }

    bool same_surface(float a, float b)
    {
      return b > 0.0F && std::abs(a - b) < 0.025F + 0.025F * a;
    }
  }

  DepthOdometry::DepthOdometry(cv::Size size, const cv::Matx33d &intrinsics, const cv::Mat &distortion)
  {
    constexpr std::array<int, 2> widths{160, 320};
    for (std::size_t i = 0; i < levels_.size(); ++i)
    {
      auto &level = levels_[i];
      const double scale = std::min({1.0, static_cast<double>(widths[i]) / size.width,
                                    0.75 * widths[i] / size.height});
      const cv::Size dimensions(std::max(1, cvRound(scale * size.width)),
                                std::max(1, cvRound(scale * size.height)));
      const double sx = static_cast<double>(dimensions.width) / size.width;
      const double sy = static_cast<double>(dimensions.height) / size.height;
      level.intrinsics = cv::Matx33d(
          intrinsics(0, 0) * sx, 0.0, (intrinsics(0, 2) + 0.5) * sx - 0.5,
          0.0, intrinsics(1, 1) * sy, (intrinsics(1, 2) + 0.5) * sy - 0.5,
          0.0, 0.0, 1.0);
      cv::initUndistortRectifyMap(intrinsics, distortion, cv::noArray(), level.intrinsics,
                                  dimensions, CV_32FC2, level.remap, cv::noArray());
    }
  }

  DepthOdometry::Pyramid DepthOdometry::make_pyramid(const cv::Mat &depth) const
  {
    Pyramid pyramid;
    for (std::size_t i = 0; i < levels_.size(); ++i)
    {
      const auto &level = levels_[i];
      cv::Mat sampled;
      cv::remap(depth, sampled, level.remap, cv::noArray(), cv::INTER_NEAREST);
      auto &surface = pyramid[i];
      surface.points = cv::Mat3f::zeros(sampled.size());
      surface.normals = cv::Mat3f::zeros(sampled.size());
      const float fx = level.intrinsics(0, 0);
      const float fy = level.intrinsics(1, 1);
      const float cx = level.intrinsics(0, 2);
      const float cy = level.intrinsics(1, 2);
      for (int y = 0; y < sampled.rows; ++y)
      {
        const float ray_y = (y - cy) / fy;
        for (int x = 0; x < sampled.cols; ++x)
        {
          const float z = depth.type() == CV_16UC1 ?
              sampled.at<std::uint16_t>(y, x) * 0.001F : sampled.at<float>(y, x);
          if (z >= 0.25F && z <= 8.0F)
          {
            surface.points(y, x) = cv::Vec3f((x - cx) * z / fx, ray_y * z, z);
          }
        }
      }
      for (int y = 1; y + 1 < sampled.rows; ++y)
      {
        for (int x = 1; x + 1 < sampled.cols; ++x)
        {
          const float z = surface.points(y, x)[2];
          const auto &left = surface.points(y, x - 1);
          const auto &right = surface.points(y, x + 1);
          const auto &above = surface.points(y - 1, x);
          const auto &below = surface.points(y + 1, x);
          if (z > 0.0F && same_surface(z, left[2]) && same_surface(z, right[2]) &&
              same_surface(z, above[2]) && same_surface(z, below[2]))
          {
            const auto normal = (right - left).cross(below - above);
            const float length = std::sqrt(normal.dot(normal));
            if (length > 1e-7F)
            {
              surface.normals(y, x) = normal / length;
            }
          }
        }
      }
    }
    return pyramid;
  }

  std::optional<DepthOdometry::Motion> DepthOdometry::align(
      const Pyramid &keyframe, const Pyramid &current, gtsam::Pose3 estimate) const
  {
    gtsam::Matrix6 covariance;
    bool fully_constrained = false;
    double quality = 0.0;
    for (std::size_t level = 0; level < levels_.size(); ++level)
    {
      const auto &target = keyframe[level];
      const auto &source = current[level];
      const auto &k = levels_[level].intrinsics;
      const int stride = level == 0 ? 2 : 4;
      const double max_distance = level == 0 ? 0.14 : 0.08;
      for (int iteration = 0; iteration < 5; ++iteration)
      {
        const auto rotation = estimate.rotation().matrix();
        const auto translation = estimate.translation();
        gtsam::Matrix6 hessian = gtsam::Matrix6::Zero();
        gtsam::Vector6 gradient = gtsam::Vector6::Zero();
        double error = 0.0;
        int valid = 0;
        int count = 0;
        int left = source.points.cols;
        int right = 0;
        int top = source.points.rows;
        int bottom = 0;
        for (int y = 1; y + 1 < source.points.rows; y += stride)
        {
          for (int x = 1; x + 1 < source.points.cols; x += stride)
          {
            const auto &normal = source.normals(y, x);
            if (normal == cv::Vec3f{})
            {
              continue;
            }
            ++valid;
            const auto &vertex = source.points(y, x);
            const gtsam::Vector3 point = rotation * gtsam::Vector3(vertex[0], vertex[1], vertex[2]) + translation;
            if (point.z() <= 0.0)
            {
              continue;
            }
            const double u = k(0, 0) * point.x() / point.z() + k(0, 2);
            const double v = k(1, 1) * point.y() / point.z() + k(1, 2);
            if (u < 1.0 || v < 1.0 || u >= target.points.cols - 1 || v >= target.points.rows - 1)
            {
              continue;
            }
            const auto &target_normal = target.normals(cvRound(v), cvRound(u));
            const gtsam::Vector3 n(target_normal[0], target_normal[1], target_normal[2]);
            if (n.dot(rotation * gtsam::Vector3(normal[0], normal[1], normal[2])) < 0.8)
            {
              continue;
            }
            const auto &target_vertex = target.points(cvRound(v), cvRound(u));
            const gtsam::Vector3 difference = point - gtsam::Vector3(
                target_vertex[0], target_vertex[1], target_vertex[2]);
            if (difference.squaredNorm() > max_distance * max_distance)
            {
              continue;
            }

            const double residual = n.dot(difference);
            const double weight = std::min(1.0, 0.02 / std::max(1e-9, std::abs(residual)));
            gtsam::Vector6 jacobian;
            jacobian << point.cross(n), n;
            hessian.selfadjointView<Eigen::Lower>().rankUpdate(jacobian, weight);
            gradient += weight * residual * jacobian;
            error += weight * residual * residual;
            ++count;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
          }
        }

        if (count < min_correspondences || count < 0.35 * valid ||
            right - left < source.points.cols / 4 || bottom - top < source.points.rows / 4)
        {
          return std::nullopt;
        }
        const Eigen::SelfAdjointEigenSolver<gtsam::Matrix6> eigen(hessian);
        if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        {
          return std::nullopt;
        }
        const double cutoff = std::max(1e-6, 0.0002 * eigen.eigenvalues().maxCoeff());
        gtsam::Vector6 inverse = gtsam::Vector6::Zero();
        gtsam::Vector6 variance;
        const double residual_variance = std::max(error / count, 0.012 * 0.012);
        int constrained = 0;
        for (int i = 0; i < 6; ++i)
        {
          if (eigen.eigenvalues()[i] > cutoff)
          {
            inverse[i] = 1.0 / eigen.eigenvalues()[i];
            // Adjacent depth pixels share noise. Use a conservative information scale.
            variance[i] = 20.0 * residual_variance * inverse[i];
            ++constrained;
          }
          else
          {
            variance[i] = 1.0;
          }
        }
        if (constrained < 3)
        {
          return std::nullopt;
        }

        const auto &directions = eigen.eigenvectors();
        const gtsam::Vector6 step = -directions * inverse.asDiagonal() * directions.transpose() * gradient;
        if (!step.allFinite() || step.head<3>().norm() > 0.18 || step.tail<3>().norm() > 0.15)
        {
          return std::nullopt;
        }
        if (level + 1 == levels_.size() && iteration == 4 && step.norm() > 0.02)
        {
          return std::nullopt;
        }
        estimate = gtsam::Pose3::Expmap(step).compose(estimate);
        const auto adjoint = estimate.inverse().AdjointMap();
        covariance = adjoint * directions * variance.asDiagonal() * directions.transpose() * adjoint.transpose();
        covariance.diagonal().array() += 0.0001;
        fully_constrained = constrained == 6;
        quality = (static_cast<double>(count) / valid) *
                  std::clamp(1.0 - std::sqrt(error / count) / 0.04, 0.1, 1.0);
        if (step.norm() < 0.0005)
        {
          break;
        }
      }
    }
    if (quality < 0.20 || estimate.translation().norm() > 0.30 ||
        gtsam::Rot3::Logmap(estimate.rotation()).norm() > 0.35)
    {
      return std::nullopt;
    }
    return Motion{estimate, covariance, quality, fully_constrained};
  }

  std::optional<DepthOdometry::Motion> DepthOdometry::estimate(
      const cv::Mat &depth, const builtin_interfaces::msg::Time &stamp)
  {
    std::optional<Motion> motion;
    try
    {
      current_ = make_pyramid(depth);
      const double gap = elapsed(previous_stamp_, stamp);
      if (keyframe_ && gap >= 0.0 && gap <= max_frame_gap)
      {
        motion = align(*keyframe_, *current_, seed_);
      }
      previous_stamp_ = stamp;
    }
    catch (const cv::Exception &)
    {
      current_.reset();
    }
    // The last pose is already in the keyframe's coordinates.
    seed_ = motion ? motion->keyframe_from_camera : gtsam::Pose3();
    return motion;
  }

  void DepthOdometry::set_keyframe()
  {
    keyframe_ = std::move(current_);
    current_.reset();
    seed_ = gtsam::Pose3();
  }
}
