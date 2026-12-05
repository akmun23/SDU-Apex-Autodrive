#include <gtest/gtest.h>
#include "algorithms/follow_the_gap.hpp"
#include "common/types.hpp"
#include <cmath>
#include <vector>

using namespace f1tenth_control;

class FollowTheGapTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_.wheelbase = 0.324;
        config_.car_width = 0.273;
        config_.max_speed = 0.40;
        config_.min_speed = 0.12;
        config_.speed_full_range = 2.0;
        config_.steer_slowdown_gain = 1.0;
        config_.max_steering = 0.5236;
        config_.steering_gain = 1.0;
        config_.max_steering_rate = 100.0;  // Very high for deterministic tests
        config_.target_ema_alpha = 1.0;     // No smoothing for deterministic tests
        config_.emergency_brake_distance = 0.1;

        config_.heading_weight = 0.2;
        config_.score_power = 1.5;
        config_.clearance_cone_scale = 1.05;
        config_.min_score_range = 0.25;
        config_.gap_switch_margin = 0.15;
        config_.gap_switch_scans = 2;
        config_.rollout_distance = 0.50;  // Keep synthetic turn fixtures local
        config_.rollout_step = 0.025;
        config_.trajectory_candidate_count = 31;
        // These gap-selection fixtures model abstract rays rather than
        // a physical vehicle. Physical footprint behavior is covered below by
        // dedicated rollout tests using the real AutoDRIVE geometry.
        config_.car_length = 0.0;
        config_.rear_overhang = 0.0;
        config_.car_width = 0.0;
        config_.footprint_margin = 0.0;

        config_.disparity_threshold = 0.5;
        config_.wall_margin = 0.0;  // Disable for tests
        config_.min_gap_width = 0.10;

        config_.lidar_config.range_min = 0.1;
        config_.lidar_config.range_max = 12.0;
        config_.lidar_config.angle_min = -constants::PI / 2;
        config_.lidar_config.angle_max = constants::PI / 2;
        config_.lidar_config.apply_median_filter = false;  // Deterministic tests

        ftg_ = std::make_unique<FollowTheGap>(config_);
    }

    std::vector<float> createOpenScan(size_t num_points) {
        return std::vector<float>(num_points, 8.0f);
    }

    std::vector<float> createObstacleAheadScan(size_t num_points, float obstacle_dist) {
        std::vector<float> ranges(num_points, 6.0f);
        size_t center = num_points / 2;
        size_t width = num_points / 10;
        for (size_t i = center - width; i <= center + width; ++i) {
            ranges[i] = obstacle_dist;
        }
        return ranges;
    }

    // Standard scan parameters for 180-degree scan with 1-degree resolution
    static constexpr size_t NUM_POINTS = 181;
    static constexpr double ANGLE_MIN = -constants::PI / 2;
    static constexpr double ANGLE_MAX = constants::PI / 2;
    static constexpr double ANGLE_INC = constants::PI / 180.0;

    FTGConfig config_;
    std::unique_ptr<FollowTheGap> ftg_;
};


TEST_F(FollowTheGapTest, OpenPathDrivesStraight) {
    auto ranges = createOpenScan(NUM_POINTS);
    auto output = ftg_->compute(ranges, ANGLE_MIN, ANGLE_MAX, ANGLE_INC);
    // In a symmetric open path the weighted centroid should be near zero
    EXPECT_NEAR(output.command.steering_angle, 0.0, 0.05);
    EXPECT_GT(output.command.speed, 0.0);
}

TEST_F(FollowTheGapTest, EmergencyStopWhenObstacleTooClose) {
    // All obstacles very close
    std::vector<float> ranges(NUM_POINTS, 0.05f);
    auto output = ftg_->compute(ranges, ANGLE_MIN, ANGLE_MAX, ANGLE_INC);
    EXPECT_TRUE(output.emergency_stop);
    EXPECT_DOUBLE_EQ(output.command.speed, 0.0);
}

TEST_F(FollowTheGapTest, SteersTowardOpenSpace) {
    // Gap only on the right (indices 0..quarter), walls elsewhere
    std::vector<float> ranges(NUM_POINTS, 0.5f);  // close walls
    size_t quarter = NUM_POINTS / 4;
    for (size_t i = 0; i < quarter; ++i) {
        ranges[i] = 6.0f;  // Open on the right (negative angles)
    }
    auto output = ftg_->compute(ranges, ANGLE_MIN, ANGLE_MAX, ANGLE_INC);
    EXPECT_LT(output.command.steering_angle, -0.01);
}

TEST_F(FollowTheGapTest, SweptFootprintRejectsRayClearForwardObstacle) {
    config_.car_length = 0.510;
    config_.rear_overhang = 0.080;
    config_.car_width = 0.273;
    config_.lidar_to_rear_axle = 0.2733;
    config_.footprint_margin = 0.03;
    config_.rollout_distance = 1.0;
    config_.rollout_step = 0.02;
    ftg_->setConfig(config_);
    ftg_->reset();

    auto ranges = createOpenScan(NUM_POINTS);
    // This return is outside the current footprint and therefore not an
    // emergency, but a straight rollout would reach it after about 0.25 m.
    ranges[NUM_POINTS / 2] = 0.45f;

    const auto output = ftg_->compute(ranges, ANGLE_MIN, ANGLE_MAX, ANGLE_INC);

    EXPECT_FALSE(output.emergency_stop);
    EXPECT_TRUE(output.trajectory_collision_free);
    EXPECT_GT(std::abs(output.command.steering_angle), 0.01);
}
