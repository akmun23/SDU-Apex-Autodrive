#pragma once

#include <Eigen/Core>

#include <algorithm>

namespace gpu_amcl_cpp::localization_math {

inline Eigen::Matrix3d grow_pose_covariance(
    const Eigen::Matrix3d& covariance,
    double dt_s,
    double process_xy_m2_per_s,
    double process_yaw2_per_s) {
    Eigen::Matrix3d result = covariance;
    if (!result.allFinite()) {
        result.setZero();
    }
    const double dt = std::max(0.0, dt_s);
    result(0, 0) += std::max(0.0, process_xy_m2_per_s) * dt;
    result(1, 1) += std::max(0.0, process_xy_m2_per_s) * dt;
    result(2, 2) += std::max(0.0, process_yaw2_per_s) * dt;
    result = 0.5 * (result + result.transpose());
    for (int i = 0; i < 3; ++i) {
        result(i, i) = std::max(0.0, result(i, i));
    }
    return result;
}

}  // namespace gpu_amcl_cpp::localization_math
