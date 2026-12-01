#include "mpc_publication_deadline.hpp"

#include <gtest/gtest.h>

#include <limits>

TEST(MpcPublicationDeadline, UsesLiveRequestPhaseWithAFullBudget)
{
  using f1tenth_mpc::mpc_next_bridge_request_epoch;
  constexpr int64_t period = 25'000'000;
  constexpr int64_t complete = 1'099'000'000; // callback + compute and transport
  EXPECT_EQ(mpc_next_bridge_request_epoch(1'075'000'000, complete, period),
    1'100'000'000);
  EXPECT_EQ(mpc_next_bridge_request_epoch(1'084'000'000, complete, period),
    1'109'000'000);
  EXPECT_EQ(mpc_next_bridge_request_epoch(1'070'000'000, complete, period),
    1'120'000'000);
  EXPECT_EQ(mpc_next_bridge_request_epoch(1'100'000'000, complete, period), 0);
}

TEST(MpcPublicationDeadline, AcceptsOnlyStrictlyUnderBudget)
{
  EXPECT_TRUE(f1tenth_mpc::mpc_cycle_within_publication_deadline(19.999, 20.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(20.0, 20.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(20.001, 20.0));
}

TEST(MpcPublicationDeadline, AcceptsTwentyTwoMsButNotTheTwentyFiveMsControlPeriod)
{
  EXPECT_TRUE(f1tenth_mpc::mpc_cycle_within_publication_deadline(21.999, 22.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(22.0, 22.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(22.001, 22.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_publication_budget_valid(25.0));
  int publications = 0;
  constexpr int64_t start_ns = 1'000'000'000;
  EXPECT_TRUE(f1tenth_mpc::mpc_publish_before_deadline(
    start_ns, 22.0, nullptr,
    [] { return int64_t{1'021'999'000}; },
    [&] { ++publications; }));
  EXPECT_FALSE(f1tenth_mpc::mpc_publish_before_deadline(
    start_ns, 22.0, nullptr,
    [] { return int64_t{1'022'000'000}; },
    [&] { ++publications; }));
  EXPECT_EQ(publications, 1);
}

TEST(MpcPublicationDeadline, InvokesPublisherOnlyAfterPassingBoundaryCheck)
{
  int publications = 0;
  double elapsed_ms = -1.0;
  constexpr int64_t callback_start_ns = 1'000'000'000;
  const bool published = f1tenth_mpc::mpc_publish_before_deadline(
    callback_start_ns, 20.0, &elapsed_ms,
    [] { return int64_t{1'019'999'000}; },
    [&] { ++publications; });
  EXPECT_TRUE(published);
  EXPECT_NEAR(elapsed_ms, 19.999, 1.0e-12);
  EXPECT_EQ(publications, 1);
}

TEST(MpcPublicationDeadline, RejectsInvalidMeasurementsAndBudgets)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(nan, 20.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(inf, 20.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(-0.1, 20.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(1.0, 0.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(1.0, nan));
  EXPECT_TRUE(f1tenth_mpc::mpc_publication_budget_valid(20.0));
  EXPECT_TRUE(f1tenth_mpc::mpc_publication_budget_valid(5.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_publication_budget_valid(0.0));
  EXPECT_TRUE(f1tenth_mpc::mpc_publication_budget_valid(20.001));
  EXPECT_TRUE(f1tenth_mpc::mpc_publication_budget_valid(22.0));
  EXPECT_FALSE(f1tenth_mpc::mpc_publication_budget_valid(22.001));
  EXPECT_FALSE(f1tenth_mpc::mpc_publication_budget_valid(inf));
  EXPECT_FALSE(f1tenth_mpc::mpc_publication_budget_valid(nan));
  EXPECT_FALSE(f1tenth_mpc::mpc_cycle_within_publication_deadline(
    1.0, 22.001));
}
