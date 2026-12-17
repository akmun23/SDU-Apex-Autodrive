#include "algorithms/follow_the_gap.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

namespace {
using namespace f1tenth_control;
constexpr int kScanPoints = 181;

FTGOutput command_for(std::vector<float> scan)
{
    FTGConfig config;
    config.lidar_config.angle_min = -constants::PI / 2;
    config.lidar_config.angle_max = constants::PI / 2;
    config.lidar_config.apply_median_filter = false;  // Keep the isolated return.
    config.rollout_distance = 1.;
    config.rollout_step = .02;
    return FollowTheGap(config).compute(scan, -constants::PI / 2, constants::PI / 2,
                                        constants::PI / (kScanPoints - 1));
}

TEST(FollowTheGap, DrivesOnClearScanButStopsAtImmediateObstacle)
{
    const auto clear = command_for(std::vector<float>(kScanPoints, 8.f));
    EXPECT_GT(clear.command.speed, 0.);
    EXPECT_NEAR(clear.command.steering_angle, 0., .05);
    const auto blocked = command_for(std::vector<float>(kScanPoints, .05f));
    EXPECT_TRUE(blocked.emergency_stop);
    EXPECT_DOUBLE_EQ(blocked.command.speed, 0.);
}

TEST(FollowTheGap, SweptFootprintRejectsRayClearForwardObstacle)
{
    std::vector<float> scan(kScanPoints, 8.f);
    scan[kScanPoints / 2] = .45f;  // Outside the current footprint, inside a straight rollout.
    const auto output = command_for(scan);
    EXPECT_FALSE(output.emergency_stop);
    EXPECT_TRUE(output.trajectory_collision_free);
    EXPECT_GT(std::abs(output.command.steering_angle), .01);
}
}
