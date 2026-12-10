// End-to-end controller cycles on the checked-in practice raceline: the SQP
// must return a feasible plan, the published command must be that plan's first
// command, and consecutive receding-horizon cycles must keep succeeding.
#include "mpc_cycle.h"
#include "mpc_control_time_predictor.hpp"
#include "mpc_publication_deadline.hpp"
#include "mpc_source_qp.hpp"
#include "mpc_trajectory_io.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>

#ifndef MPC_TEST_RACELINE
#error "MPC_TEST_RACELINE must name the practice raceline CSV"
#endif

namespace {
MpcCycleConfiguration_t practice_configuration()
{
    MpcCycleConfiguration_t cfg{};
    auto &m = cfg.model;
    m.weight_e_y = 4500.f; m.weight_e_psi = 1450.f; m.weight_u = 65.f;
    m.weight_u_overspeed = 20.f; m.overspeed_curvature_gain_m = .5f;
    m.underspeed_curvature_gain_m = .6f; m.weight_grip_loss = 200.f; m.grip_loss_tolerance = .2f;
    m.weight_v = 5.f; m.weight_r = 7.8125f; m.weight_steering_command = 4.5f;
    m.weight_steering_target = 5.f; m.weight_throttle_command = .1f;
    m.weight_steering_slew = 1500.f; m.weight_throttle_slew = 50.f;
    m.startup_nominal_throttle_seed = .25f; m.terminal_multiplier = 3.f;
    m.max_speed_mps = 16.f; m.active_speed_ceiling_mps = 16.f;
    m.max_steering_rad = .5235987756f;
    m.corridor_margin_m = .02f; m.first_prediction_corridor_margin_m = .02f;
    m.corridor_preview_halfwidth_m = .1f; m.jacobian_threads = 2;
    cfg.sqp_iterations = 3;
    cfg.sqp_violation_penalty = 1.e6f;
    cfg.sqp_accuracy_tolerance = 0.05f;
    return cfg;
}
} // namespace

namespace {
void straight_track(MpcTrajectorySample_t (&track)[6], size_t &count, double &lap)
{
    const double x[6] = {0., 100., 100., 0., -100., -100.};
    const double y[6] = {0., 0., 100., 100., 100., 0.};
    for (int i = 0; i < 6; ++i) {
        track[i].s = 100. * i;
        track[i].x = x[i]; track[i].y = y[i];
        track[i].speed = 3.;
        track[i].left_bound = track[i].right_bound = .3;
    }
    count = 6;
    ASSERT_TRUE(mpc_trajectory_prepare(track, &count, &lap));
}
} // namespace

TEST(MpcCycle, StationaryLaunchHasTheSamePlanWithDifferentComputeBudgets)
{
    MpcTrajectorySample_t track[6]{};
    size_t count;
    double lap;
    straight_track(track, count, lap);
    auto cfg = practice_configuration();
    cfg.solve_to_stationarity = 1;
    cfg.command_epoch_ns = 1'000'000'000;
    cfg.derivative_force_substeps = 1;
    MpcCycleState_t state{};
    auto first = std::make_unique<MpcCycleCycleResult_t>();
    auto second = std::make_unique<MpcCycleCycleResult_t>();
    auto memory = std::make_unique<MpcCycleMemory_t>();
    cfg.model.jacobian_threads = 1;
    cfg.sqp_iterations = 1;
    cfg.absolute_deadline_monotonic_us = mpc_cycle_monotonic_time_us() - 1.;
    ASSERT_EQ(mpc_cycle_solve(&state, 5., track, count, lap, PREDICTION_DT_SECONDS,
        PREDICTION_HORIZON, &cfg, memory.get(), first.get()), MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE);
    EXPECT_TRUE(first->source_exact_nlp_kkt_converged);
    EXPECT_GT(first->sqp_iterations_attempted, cfg.sqp_iterations);
    mpc_cycle_memory_reset(memory.get());
    cfg.model.jacobian_threads = 4;
    cfg.sqp_iterations = 16;
    cfg.absolute_deadline_monotonic_us = mpc_cycle_monotonic_time_us() + 22'000.;
    ASSERT_EQ(mpc_cycle_solve(&state, 5., track, count, lap, PREDICTION_DT_SECONDS,
        PREDICTION_HORIZON, &cfg, memory.get(), second.get()), MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE);
    EXPECT_EQ(first->sqp_iterations_attempted, second->sqp_iterations_attempted);
    EXPECT_EQ(first->source_exact_nlp_final_source_cost, second->source_exact_nlp_final_source_cost);
    ASSERT_EQ(first->candidate_control_count, second->candidate_control_count);
    for (int k = 0; k < first->candidate_control_count; ++k) {
        EXPECT_EQ(first->candidate_controls[k].steering_target_rad,
                  second->candidate_controls[k].steering_target_rad);
        EXPECT_EQ(first->candidate_controls[k].throttle_command,
                  second->candidate_controls[k].throttle_command);
    }
}

TEST(MpcCycle, RejectedUnalignedEpochKeepsLastAcceptedPlan)
{
    double lap = 0.;
    std::ifstream csv(MPC_TEST_RACELINE);
    const auto track = f1tenth_mpc::read_mpc_controller_trajectory(csv, &lap);
    ASSERT_GE(track.size(), 30u);
    ASSERT_GT(lap, 20.);
    auto cfg = practice_configuration();
    cfg.command_epoch_ns = 1'000'000'000;
    cfg.derivative_force_substeps = 0;
    cfg.sqp_iterations = 16;
    cfg.model.weight_u_overspeed = 40.f;
    cfg.model.grip_loss_tolerance = .36f;

    MpcCycleState_t state{};
    state.plant.u = 3.f;
    state.plant.e_y = .06f;
    state.plant.e_psi = .12f;
    state.plant.delayed_throttle_command_1 = state.plant.delayed_throttle_command_2 = .50f;
    ASSERT_TRUE(vehicle_model_initialize_plant_state(&state.plant));

    const double progress = 5. + 2. * lap / 8. - .61;
    auto warm = std::make_unique<MpcCycleMemory_t>();
    auto result = std::make_unique<MpcCycleCycleResult_t>();
    ASSERT_EQ(mpc_cycle_solve(&state, progress, track.data(), track.size(), lap,
        PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &cfg, warm.get(), result.get()),
        MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE);
    ASSERT_TRUE(warm->warm_start_controls_valid);
    ASSERT_EQ(warm->command_epoch_ns, cfg.command_epoch_ns);
    ASSERT_TRUE(warm->nominal.valid);

    auto invalid = state;
    invalid.plant.actual_steering_angle = cfg.model.max_steering_rad + .01f;
    for (const int64_t delta : {-25'000'000LL, 800'000'000LL}) {
        auto after = std::make_unique<MpcCycleMemory_t>();
        std::memcpy(after.get(), warm.get(), sizeof(*after));
        auto unaligned = cfg;
        unaligned.command_epoch_ns += delta;
        ASSERT_LT(mpc_cycle_command_epoch_shift(warm->command_epoch_ns,
            unaligned.command_epoch_ns, PREDICTION_DT_SECONDS), 0);
        ASSERT_EQ(mpc_cycle_solve(&invalid, progress, track.data(), track.size(), lap,
            PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &unaligned, after.get(), result.get()),
            MPC_CYCLE_CYCLE_REJECTED_INPUT);
        EXPECT_EQ(result->candidate_control_count, 0);
        EXPECT_EQ(after->command_epoch_ns, warm->command_epoch_ns);
        EXPECT_TRUE(after->nominal.valid);
        EXPECT_EQ(after->warm_start_control_count, PREDICTION_HORIZON);
        EXPECT_TRUE(after->warm_start_controls_valid);
        EXPECT_EQ(after->sqp_radius, warm->sqp_radius);
        EXPECT_EQ(after->sqp_exact_derivative_cycles, warm->sqp_exact_derivative_cycles);
        EXPECT_EQ(after->curvature_cache.epoch_ns, warm->curvature_cache.epoch_ns);
        for (int k = 0; k < PREDICTION_HORIZON; ++k) {
            EXPECT_EQ(after->warm_start_controls[k].steering_target_rad,
                      warm->warm_start_controls[k].steering_target_rad);
            EXPECT_EQ(after->warm_start_controls[k].throttle_command,
                      warm->warm_start_controls[k].throttle_command);
            EXPECT_EQ(after->curvature_cache.valid[k], warm->curvature_cache.valid[k]);
        }
    }
}

TEST(MpcCycle, ReserveRestorationKeepsPhysicalWallsHard)
{
    MpcTrajectorySample_t track[6]{};
    size_t count;
    double lap;
    straight_track(track, count, lap);
    auto cfg = practice_configuration();
    cfg.model.corridor_margin_m = cfg.model.first_prediction_corridor_margin_m = .05f;
    for (float ey : {.1435f, 3.f}) {
        auto state = std::make_unique<MpcCycleState_t>();
        state->plant.u = ey < 1.f ? 3.f : 0.f;
        state->plant.e_y = ey;
        ASSERT_TRUE(vehicle_model_initialize_plant_state(&state->plant));
        auto memory = std::make_unique<MpcCycleMemory_t>();
        auto result = std::make_unique<MpcCycleCycleResult_t>();
        const auto status = mpc_cycle_solve(state.get(), 5., track, count, lap,
            PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &cfg, memory.get(), result.get());
        if (ey == .1435f) {
            // Only 20 mm physical clearance: the 50 mm reserve cannot be
            // acquired instantly, but the entire physical plan must be safe.
            ASSERT_EQ(status, MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE);
            EXPECT_FALSE(result->source_exact_nlp_final_reserve_satisfied);
            EXPECT_GE(result->source_exact_nlp_final_physical_margin_m, 0.);
            auto physical = cfg;
            physical.model.corridor_margin_m = physical.model.first_prediction_corridor_margin_m = 0.f;
            auto checked = std::make_unique<MpcCycleNominal_t>();
            int failed;
            EXPECT_EQ(mpc_cycle_validate_candidate_plan(state.get(), 5., result->candidate_controls,
                track, count, lap, PREDICTION_HORIZON, PREDICTION_DT_SECONDS, &physical,
                checked.get(), nullptr, &failed), MPC_CYCLE_ROLLOUT_OK);
        } else {
            EXPECT_EQ(status, MPC_CYCLE_CYCLE_REJECTED_NONLINEAR_ROLLOUT);
            EXPECT_LT(result->source_exact_nlp_final_physical_margin_m, 0.);
            EXPECT_EQ(result->candidate_control_count, 0);
            EXPECT_EQ(result->nonlinear_rollout_status, MPC_CYCLE_ROLLOUT_CORRIDOR);
            EXPECT_GE(result->nonlinear_failure_stage, 0);
            EXPECT_FALSE(memory->warm_start_controls_valid);
        }
    }
}

TEST(MpcCycle, ExecutablePlanEndsBeforeAFarStageWallViolation)
{
    MpcTrajectorySample_t track[6]{};
    size_t count;
    double lap;
    straight_track(track, count, lap);
    auto cfg = practice_configuration();
    cfg.model.corridor_margin_m = cfg.model.first_prediction_corridor_margin_m = 0.f;
    cfg.model.far_stage_tolerance_start_stage = 12;
    cfg.model.far_stage_corridor_tolerance_m = .10f;
    MpcCycleState_t state{};
    state.plant.u = 3.f;
    state.plant.e_y = .136f;
    state.plant.e_psi = .014f;
    ASSERT_TRUE(vehicle_model_initialize_plant_state(&state.plant));
    MpcModelControl_t controls[PREDICTION_HORIZON]{};
    for (auto &control : controls) control.throttle_command = .12f;
    auto checked = std::make_unique<MpcCycleNominal_t>();
    MpcCyclePlanMetrics_t metrics{};
    int failed;
    ASSERT_EQ(mpc_cycle_validate_candidate_plan(&state, 5., controls, track, count, lap,
        PREDICTION_HORIZON, PREDICTION_DT_SECONDS, &cfg, checked.get(), &metrics, &failed),
        MPC_CYCLE_ROLLOUT_OK) << "stage " << failed;
    EXPECT_GE(metrics.executable_control_count, 12);
    EXPECT_LT(metrics.executable_control_count, PREDICTION_HORIZON);
    cfg.model.far_stage_corridor_tolerance_m = 0.f;
    EXPECT_EQ(mpc_cycle_validate_candidate_plan(&state, 5., controls, track, count, lap,
        PREDICTION_HORIZON, PREDICTION_DT_SECONDS, &cfg, checked.get(), nullptr, &failed),
        MPC_CYCLE_ROLLOUT_CORRIDOR);
    EXPECT_EQ(failed, metrics.executable_control_count);
}

TEST(MpcCycle, GapAndRepeatDoNotBlockReentryFromOutsideTheCorridor)
{
    using f1tenth_mpc::mpc_observation_uses_warm_start;
    MpcTrajectorySample_t track[6]{};
    size_t count;
    double lap;
    straight_track(track, count, lap);
    auto cfg = practice_configuration();
    auto state = std::make_unique<MpcCycleState_t>();
    auto memory = std::make_unique<MpcCycleMemory_t>();
    auto result = std::make_unique<MpcCycleCycleResult_t>();
    constexpr int64_t period = 25'000'000;
    constexpr int64_t start = 1'000'000'000;
    constexpr int64_t repeat = start + 4 * period;
    cfg.command_epoch_ns = start + period;
    state->plant.u = 3.f;
    ASSERT_TRUE(vehicle_model_initialize_plant_state(&state->plant));
    double progress = 5.;
    ASSERT_EQ(mpc_cycle_solve(state.get(), progress, track, count, lap,
        PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &cfg, memory.get(), result.get()),
        MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE);

    EXPECT_FALSE(mpc_observation_uses_warm_start(false, repeat, start));
    EXPECT_FALSE(mpc_observation_uses_warm_start(true, start, start));
    int64_t source = repeat + period;
    EXPECT_TRUE(mpc_observation_uses_warm_start(true, source, start));
    mpc_cycle_memory_reset(memory.get());

    // First corrected observation after the gap and repeat. The footprint
    // overlaps the left boundary, with inward heading and initial momentum.
    state->plant.e_y = .178f;
    state->plant.e_psi = -.075f;
    bool physically_clear = false;
    for (int cycle = 0; cycle < 10 && !physically_clear; ++cycle) {
        cfg.command_epoch_ns = source + period;
        ASSERT_EQ(mpc_cycle_solve(state.get(), progress, track, count, lap,
            PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &cfg, memory.get(), result.get()),
            MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE) << "cycle " << cycle;
        if (cycle == 0) {
            EXPECT_LT(result->source_exact_nlp_final_physical_margin_m, 0.);
            EXPECT_FALSE(result->source_exact_nlp_final_source_feasible);
        }
        MpcCycleState_t next{};
        ASSERT_TRUE(mpc_cycle_source_exact_stage(state.get(), progress,
            &result->candidate_controls[0], track, count, lap, PREDICTION_DT_SECONDS,
            &next, &progress));
        *state = next;
        physically_clear = result->source_exact_nlp_final_source_feasible;
        source += period;
    }
    EXPECT_TRUE(physically_clear);
}

TEST(MpcCycle, ReceedingHorizonCyclesPublishTheirFirstCommand)
{
    std::ifstream csv(MPC_TEST_RACELINE);
    ASSERT_TRUE(csv.good());
    double lap_length = 0.;
    const auto trajectory = f1tenth_mpc::read_mpc_controller_trajectory(csv, &lap_length);
    ASSERT_GT(lap_length, 20.);

    auto state = std::make_unique<MpcCycleState_t>();
    state->plant.u = 5.f;
    ASSERT_TRUE(vehicle_model_initialize_plant_state(&state->plant));
    auto memory = std::make_unique<MpcCycleMemory_t>();
    mpc_cycle_memory_reset(memory.get());
    auto cfg = practice_configuration();
    double progress = 5.;
    constexpr std::int64_t kStageNs = 25000000;
    for (int cycle = 0; cycle < 6; ++cycle) {
        cfg.command_epoch_ns = (cycle + 1) * kStageNs;
        auto result = std::make_unique<MpcCycleCycleResult_t>();
        const auto status = mpc_cycle_solve(
            state.get(), progress, trajectory.data(), trajectory.size(), lap_length,
            PREDICTION_DT_SECONDS, PREDICTION_HORIZON, &cfg, memory.get(), result.get());
        ASSERT_EQ(status, MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE) << "cycle " << cycle;
        ASSERT_EQ(result->candidate_control_count, PREDICTION_HORIZON);
        const auto &first = result->candidate_controls[0];
        EXPECT_EQ(result->published_steering_command, first.steering_target_rad);
        EXPECT_EQ(result->published_throttle, first.throttle_command);
        EXPECT_GE(result->published_throttle, MPC_THROTTLE_MIN_DRIVE);
        EXPECT_LE(result->published_throttle, MPC_THROTTLE_MAX);
        EXPECT_LE(std::abs(result->published_steering_command), cfg.model.max_steering_rad);
        EXPECT_TRUE(result->source_exact_nlp_final_source_feasible);
        // Every accepted racing step not marked as the exact-decrease fallback
        // predicted its exact reduction within the accuracy tolerance (5% of
        // the starting cost).
        for (int i = 0; i < result->source_iteration_metrics_count; ++i) {
            const auto &m = result->source_iteration_metrics[i];
            if (!m.feasible_before || !m.accepted || !m.accurate) continue;
            const double exact = m.cost_before - m.cost_trial;
            EXPECT_LE(std::abs(m.predicted_reduction - exact), .05 * m.cost_before)
                << "cycle " << cycle << " iteration " << i;
        }
        // Advance the simulated plant by the published command.
        MpcCycleState_t next{};
        double next_progress = 0.;
        ASSERT_TRUE(mpc_cycle_source_exact_stage(state.get(), progress, &first, trajectory.data(),
            trajectory.size(), lap_length, PREDICTION_DT_SECONDS, &next, &next_progress));
        *state = next;
        progress = next_progress;
    }
}

using sdu_apex::source_sqp::ConvexQp;
using sdu_apex::source_sqp::ConvexQpResult;
using sdu_apex::source_sqp::solve_convex_qp;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {
ConvexQp unconstrained(const VectorXd &diagonal, const VectorXd &gradient)
{
    const int n = static_cast<int>(diagonal.size());
    ConvexQp qp;
    qp.hessian = MatrixXd(diagonal.asDiagonal());
    qp.gradient = gradient;
    qp.lower = VectorXd::Constant(n, -100.);
    qp.upper = VectorXd::Constant(n, 100.);
    qp.hard_jacobian.resize(0, n);
    qp.hard_margin.resize(0);
    qp.elastic_jacobian.resize(0, n);
    qp.elastic_margin.resize(0);
    qp.elastic_weight.resize(0);
    qp.elastic_linear_cost.resize(0);
    return qp;
}
} // namespace

TEST(SourceQp, PredictorCorrectorHandlesHardAndElasticRowsTogether)
{
    ConvexQp qp = unconstrained(Eigen::Vector2d(1., 1.), Eigen::Vector2d(.3, -2.));
    qp.hard_jacobian.resize(1, 2);
    qp.hard_jacobian << 1., 0.;
    qp.hard_margin = VectorXd::Constant(1, -.8);
    qp.elastic_jacobian.resize(1, 2);
    qp.elastic_jacobian << 0., -1.;
    qp.elastic_margin = VectorXd::Zero(1);
    qp.elastic_weight = VectorXd::Constant(1, 2.);
    qp.elastic_linear_cost = VectorXd::Zero(1);
    ConvexQpResult result;
    ASSERT_TRUE(solve_convex_qp(qp, 60, 1.e-9, &result));
    ASSERT_TRUE(result.converged);
    EXPECT_NEAR(result.step(0), .8, 1.e-8);
    EXPECT_NEAR(result.step(1), 2. / 3., 1.e-8);
    EXPECT_LE(result.primal_residual, 1.e-8);
    EXPECT_LE(result.dual_residual, 1.e-9);
}

TEST(SourceQp, DegenerateBoundAndInfeasibleHardSet)
{
    auto qp = unconstrained(Eigen::Vector2d(2., 8.), Eigen::Vector2d(-4., 8.));
    qp.lower(0) = qp.upper(0) = .25;
    ConvexQpResult result;
    ASSERT_TRUE(solve_convex_qp(qp, 100, 1.e-6, &result));
    ASSERT_TRUE(result.converged);
    EXPECT_DOUBLE_EQ(result.step(0), .25);
    EXPECT_NEAR(result.step(1), -1., 1.e-6);
    qp.hard_jacobian = MatrixXd::Zero(1, 2);
    qp.hard_jacobian(0, 0) = 1.;
    qp.hard_margin = VectorXd::Constant(1, -2.);
    ASSERT_TRUE(solve_convex_qp(qp, 100, 1.e-6, &result));
    EXPECT_FALSE(result.converged);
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
