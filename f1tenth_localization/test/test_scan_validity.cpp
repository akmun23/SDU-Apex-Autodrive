#include "gpu_amcl_cpp/helpers/scan_validity.hpp"
#include "mpc_state_synchronizer.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

namespace {
struct Scan {
  struct Header { long stamp{}; std::string frame_id{"laser"}; } header;
  float angle_min{-1.0f}, angle_max{1.0f}, angle_increment{0.1f};
  float range_min{0.1f}, range_max{10.0f};
  std::vector<float> ranges{1.0f, std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(), 2.0f};
};

TEST(ScanValidity, FreshStampDoesNotChangeHeldMeasurement)
{
  Scan first, second = first;
  second.header.stamp = 25;
  EXPECT_TRUE(gpu_amcl_cpp::scan_validity::same_observation(first, second));
  second.ranges.back() = std::nextafter(second.ranges.back(), 3.0f);
  EXPECT_FALSE(gpu_amcl_cpp::scan_validity::same_observation(first, second));
  second = first;
  second.angle_increment *= 2.0f;
  EXPECT_FALSE(gpu_amcl_cpp::scan_validity::same_observation(first, second));
  second = first;
  second.header.frame_id = "other_laser";
  EXPECT_FALSE(gpu_amcl_cpp::scan_validity::same_observation(first, second));
  first.ranges.clear(); second.ranges.clear();
  EXPECT_FALSE(gpu_amcl_cpp::scan_validity::same_observation(first, second));
}

TEST(ScanValidity, CountsOnlyActualUsableRangeEvidence)
{
  const Scan scan;
  const auto counts = gpu_amcl_cpp::scan_validity::count_sampled_valid_ranges(
      scan.ranges, 4, 0.1, 10.0);
  EXPECT_EQ(counts.sampled, 4u);
  EXPECT_EQ(counts.valid, 2u);
}

TEST(ScanValidity, FastTangentCorrectionCanBeLessThanSlowCorrection)
{
  using gpu_amcl_cpp::scan_validity::along_track_correction_gain;
  EXPECT_DOUBLE_EQ(along_track_correction_gain(false, 2.9, 3., .15, .01), .15);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(false, 3., 3., .15, .01), .01);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(false, 7., 3., .15, .01), .01);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(false, 7., 0., .15, .01), .15);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(true, 1., 3., .15, .01), 0.);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(true, 7., 3., .15, .01), 0.);
  EXPECT_DOUBLE_EQ(along_track_correction_gain(false, 7., 3., .03, .03), .03);
}

struct WallMap {
  WallMap() : distances(width() * height()) {
    for (int row = 0; row < height(); ++row)
      for (int col = 0; col < width(); ++col)
        distances[row * width() + col] = std::abs(col - 50) * resolution();
  }
  double origin_x() const { return 0.; }
  double origin_y() const { return -2.; }
  double resolution() const { return .025; }
  int width() const { return 100; }
  int height() const { return 160; }
  const std::vector<double>& distance_field() const { return distances; }
  std::vector<double> distances;
};

TEST(ScanValidity, ObservableTangentCorrectionBoundsTurnEntryLateralError)
{
  using gpu_amcl_cpp::scan_validity::tangent_correction_supported;
  using f1tenth_mpc::MpcStateSynchronizer;
  using f1tenth_mpc::MpcSynchronizedState;
  using f1tenth_mpc::MpcSyncStatus;
  const WallMap map;
  const struct {
    int max_beams = 270;
    double sigma_hit = .05, laser_min_range = .06, laser_max_range = 10.;
    double laser_offset_x = .2733, laser_offset_y = 0.;
  } model;
  Scan scan;
  scan.angle_min = -.5f;
  scan.angle_increment = .05f;
  scan.ranges.resize(21);
  struct Pose { double x, y, theta; };
  MpcStateSynchronizer sync;
  constexpr std::int64_t initial_ns = 1'000'000'000;
  ASSERT_EQ(sync.push_odometry({initial_ns, 0., 0., 0.}), MpcSyncStatus::kOk);
  ASSERT_EQ(sync.set_map_pose({initial_ns, -.36, 0., 0.}), MpcSyncStatus::kOk);
  double map_offset_m = -.36;
  const double curve_heading = .6;
  ASSERT_GT(std::abs(map_offset_m * std::sin(curve_heading)), .20);
  for (int packet = 1; packet <= 5; ++packet) {
    const double x = .04 * packet;
    const std::int64_t stamp = initial_ns + packet * 25'000'000;
    for (std::size_t i = 0; i < scan.ranges.size(); ++i) {
      const double angle = scan.angle_min + i * scan.angle_increment;
      scan.ranges[i] = (1.25 - x - model.laser_offset_x) / std::cos(angle);
    }
    if (tangent_correction_supported(
            scan, map, model, Pose{x + map_offset_m, 0., 0.}, 1., 0., -map_offset_m))
      map_offset_m = 0.;
    ASSERT_EQ(sync.push_odometry({stamp, x, 0., 0.}), MpcSyncStatus::kOk);
    ASSERT_EQ(sync.set_map_pose({stamp, x + map_offset_m, 0., 0.}), MpcSyncStatus::kOk);
    MpcSynchronizedState state;
    ASSERT_EQ(sync.synchronize(stamp, &state), MpcSyncStatus::kOk);
    EXPECT_LT(std::abs((state.map_x - x) * std::sin(curve_heading)), .02);
  }

  // Small phase innovations and unsupported translations keep the nominal gain.
  const Pose attenuated{.20 - .36, 0., 0.};
  EXPECT_FALSE(tangent_correction_supported(scan, map, model, attenuated, 1., 0., .15));
  EXPECT_FALSE(tangent_correction_supported(scan, map, model, attenuated, 1., 0., -.36));
  EXPECT_FALSE(tangent_correction_supported(scan, map, model, Pose{.20, 0., 0.}, 0., 1., .36));
  std::fill_n(scan.ranges.begin(), 11, std::numeric_limits<float>::infinity());
  EXPECT_FALSE(tangent_correction_supported(scan, map, model, attenuated, 1., 0., .36));
}

TEST(ScanValidity, AcquisitionEpochPreservesNanosecondsAndRetryInput)
{
  using gpu_amcl_cpp::scan_validity::acquisition_stamp_ns;
  std::int64_t corrected = 0;
  constexpr std::int64_t packet = 1793256688296807675LL;
  ASSERT_TRUE(acquisition_stamp_ns(packet, 17500000, corrected));
  EXPECT_EQ(corrected, packet - 17500000);
  // Deferred callback retries use the original header and remain idempotent.
  ASSERT_TRUE(acquisition_stamp_ns(packet, 17500000, corrected));
  EXPECT_EQ(corrected, packet - 17500000);
  ASSERT_TRUE(acquisition_stamp_ns(packet, 0, corrected));
  EXPECT_EQ(corrected, packet);
  EXPECT_FALSE(acquisition_stamp_ns(100, 101, corrected));
  EXPECT_FALSE(acquisition_stamp_ns(packet, -1, corrected));
}
}  // namespace
