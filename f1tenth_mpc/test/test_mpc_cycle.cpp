// End-to-end controller cycles on the checked-in practice raceline: the SQP
// must return a feasible plan, the published command must be that plan's first
// command, and consecutive receding-horizon cycles must keep succeeding.
#include "mpc_cycle.h"
#include "mpc_source_qp.hpp"
#include "unity_source_plant.hpp"
#include "unity_source_plant_c.h"
#include "mpc_control_time_predictor.hpp"
#include "mpc_publication_deadline.hpp"
#include "mpc_trajectory_preparation.hpp"

#include <gtest/gtest.h>
#include <cmath>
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
    state->plant.u = 3.f;
    ASSERT_TRUE(vehicle_model_initialize_plant_state(&state->plant));
    double progress = 5.;
    EXPECT_FALSE(mpc_observation_uses_warm_start(false, repeat, start));
    EXPECT_FALSE(mpc_observation_uses_warm_start(true, start, start));
    int64_t source = repeat + period;
    EXPECT_TRUE(mpc_observation_uses_warm_start(true, source, start));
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

TEST(MpcCycle, RecedingHorizonPublishesBoundedFirstCommand)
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
    for (int cycle = 0; cycle < 3; ++cycle) {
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
        if (cycle == 0) for (int i = 0; i < result->source_iteration_metrics_count; ++i) {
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

TEST(SourceQp, FixedBoundAndElasticOptimumNeverOverrideHardConstraint)
{
    using namespace sdu_apex::source_sqp;
    ConvexQp qp;
    qp.hessian = Eigen::Matrix2d::Identity();
    qp.gradient = Eigen::Vector2d(0., -2.);
    qp.lower = Eigen::Vector2d(.25, -2.);
    qp.upper = Eigen::Vector2d(.25, 2.);
    qp.hard_jacobian = Eigen::RowVector2d(0., 1.);
    qp.hard_margin = Eigen::VectorXd::Constant(1, -.5);
    qp.elastic_jacobian = Eigen::RowVector2d(0., -1.);
    qp.elastic_margin = qp.elastic_linear_cost = Eigen::VectorXd::Zero(1);
    qp.elastic_weight = Eigen::VectorXd::Constant(1, 2.);
    ConvexQpResult result;
    ASSERT_TRUE(solve_convex_qp(qp, 60, 1.e-9, &result));
    ASSERT_TRUE(result.converged);
    EXPECT_DOUBLE_EQ(result.step(0), .25);
    EXPECT_NEAR(result.step(1), 2. / 3., 1.e-8);
    qp.hard_margin[0] = -3.;
    ASSERT_TRUE(solve_convex_qp(qp, 60, 1.e-9, &result));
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

namespace {
using namespace f1tenth_mpc;

UnitySourcePlantState state_at_speed(double speed)
{
    UnitySourcePlantState state;
    state.u_mps = speed;
    state.wheel_omega_radps.fill(speed / .059);
    return state;
}

TEST(UnitySourcePlant, FullMinimalAndBatchedRolloutAgree)
{
    const auto initial = state_at_speed(4.2);
    const UnitySourcePlantInput input{.18, .35};
    const auto same_state = [](auto &expected, auto &actual) {
        const auto a = unity_source_plant_state_coordinates(expected);
        const auto b = unity_source_plant_state_coordinates(actual);
        for (size_t i = 0; i < a.size(); ++i)
            EXPECT_DOUBLE_EQ(*a[i], *b[i]) << "coordinate " << i;
        EXPECT_EQ(expected.wheel_rotation_angle_rad, actual.wheel_rotation_angle_rad);
        EXPECT_EQ(expected.suspension_history_initialized, actual.suspension_history_initialized);
    };
    UnitySourcePlantOutput full{}, minimal{}, batch{};
    ASSERT_TRUE(unity_source_plant_step_1ms(initial, input, &full));
    ASSERT_TRUE(unity_source_plant_step_1ms_minimal(initial, input, &minimal));
    same_state(full.state, minimal.state);
    EXPECT_EQ(full.maximum_positive_longitudinal_slip, minimal.maximum_positive_longitudinal_slip);
    EXPECT_EQ(full.maximum_grip_loss, minimal.maximum_grip_loss);

    ASSERT_TRUE(unity_source_plant_step(initial, input, .025, &batch));
    auto state = initial;
    std::array<double, 4> slip{}, grip{};
    for (int tick = 0; tick < 25; ++tick) {
        ASSERT_TRUE(unity_source_plant_step_1ms(state, input, &full));
        state = full.state;
        for (size_t wheel = 0; wheel < slip.size(); ++wheel) {
            slip[wheel] = std::max(slip[wheel], full.maximum_positive_longitudinal_slip[wheel]);
            grip[wheel] = std::max(grip[wheel], full.maximum_grip_loss[wheel]);
        }
    }
    same_state(full.state, batch.state);
    EXPECT_EQ(slip, batch.maximum_positive_longitudinal_slip);
    EXPECT_EQ(grip, batch.maximum_grip_loss);
    EXPECT_EQ(full.longitudinal_slip, batch.longitudinal_slip);
    EXPECT_EQ(full.lateral_slip, batch.lateral_slip);
}

TEST(UnitySourcePlant, PinnedBrakeSteeringAndSubstepContract)
{
    EXPECT_EQ(unity_source_wheel_substep_count(4.999), 5U);
    EXPECT_EQ(unity_source_wheel_substep_count(5.), 1U);
    EXPECT_EQ(unity_source_wheel_substep_count(-5.), 1U);
    const auto state = state_at_speed(5.);
    UnitySourcePlantOutput output{};
    ASSERT_TRUE(unity_source_plant_step_1ms(state, {0., 0.}, &output));
    for (double omega : output.state.wheel_omega_radps)
        EXPECT_NEAR(omega, 0., 1.e-12);
    for (const double sign : {-1., 1.}) {
        ASSERT_TRUE(unity_source_plant_step(state, {sign * .25, .2}, .025, &output));
        EXPECT_GT(sign * output.lateral_acceleration_mps2, 0.);
        EXPECT_GT(sign * output.yaw_acceleration_radps2, 0.);
        EXPECT_GT(sign * output.lateral_slip[0], 0.);
        EXPECT_GT(sign * output.tire_lateral_force_n[0], 0.);
        EXPECT_NEAR(output.state.physical_steering_rad, sign * .025 * 3.2, 2.e-4);
    }
}

TEST(UnitySourcePlant, RolloutDerivativesAgreeWithNumericalOracle)
{
    auto state = state_at_speed(6.2);
    state.v_mps = .14;
    state.yaw_rate_radps = .72;
    state.physical_steering_rad = .24;
    state.suspension_history_initialized = true;
    for (size_t wheel = 2; wheel < 4; ++wheel)
        state.wheel_omega_radps[wheel] = (state.u_mps + .12) / .059;
    const UnitySourcePlantInput input{.50, .42};
    constexpr double dt = .025;
    constexpr int coordinates[]{UNITY_SOURCE_U, UNITY_SOURCE_YAW_RATE,
                               UNITY_SOURCE_WHEEL_OMEGA_RL, UNITY_SOURCE_PHYSICAL_STEERING};
    constexpr double eps[]{1.e-3, 1.e-3, 1.e-2, 1.e-4};
    UnitySourcePlantSensitivitySeeds seeds{};
    for (size_t i = 0; i < std::size(coordinates); ++i) seeds.state[coordinates[i]][i] = 1.;
    UnitySourcePlantSensitivity g{};
    ASSERT_TRUE(unity_source_plant_step_with_sensitivities(state, input, dt, seeds, &g));
    for (size_t i = 0; i < std::size(coordinates); ++i) {
        auto up = state, down = state;
        *unity_source_plant_state_coordinates(up)[coordinates[i]] += eps[i];
        *unity_source_plant_state_coordinates(down)[coordinates[i]] -= eps[i];
        UnitySourcePlantOutput a{}, b{};
        ASSERT_TRUE(unity_source_plant_step(up, input, dt, &a));
        ASSERT_TRUE(unity_source_plant_step(down, input, dt, &b));
        const auto check = [&](double predicted, double plus, double minus, double absolute) {
            const double finite = (plus - minus) / (2. * eps[i]);
            EXPECT_NEAR(predicted, finite, absolute + 2.e-3 * std::abs(finite)) << "direction " << i;
        };
        const auto ac = unity_source_plant_state_coordinates(a.state);
        const auto bc = unity_source_plant_state_coordinates(b.state);
        for (const int o : {UNITY_SOURCE_U, UNITY_SOURCE_V, UNITY_SOURCE_YAW_RATE,
                            UNITY_SOURCE_WHEEL_OMEGA_RL})
            check(g.state[o][i], *ac[o], *bc[o], 2.e-4);
        check(g.body_forward_displacement[i], a.integrated_body_forward_displacement_m,
              b.integrated_body_forward_displacement_m, 2.e-5);
        check(g.body_lateral_displacement[i], a.integrated_body_lateral_displacement_m,
              b.integrated_body_lateral_displacement_m, 2.e-5);
        check(g.yaw_delta[i], a.integrated_yaw_delta_rad, b.integrated_yaw_delta_rad, 2.e-5);
        for (size_t wheel = 0; wheel < 4; ++wheel)
            check(g.maximum_grip_loss_derivative[wheel][i], a.maximum_grip_loss[wheel],
                  b.maximum_grip_loss[wheel], 2.e-4);
    }

    // Same exact selected branch; check mixed state/input curvature and symmetry.
    state = state_at_speed(6.2);
    state.v_mps = .14;
    state.yaw_rate_radps = .72;
    state.physical_steering_rad = .24;
    const UnitySourcePlantInput smooth_input{.4, .3};
    UnitySourcePlantHessian h{}, up{}, down{};
    ASSERT_TRUE(unity_source_plant_step_with_hessian(state, smooth_input, dt, &h));
    seeds = {};
    for (size_t i = 0; i < 3; ++i) seeds.state[i][i] = 1.;
    seeds.steering_target[3] = 1.;
    seeds.throttle[4] = 1.;
    ASSERT_TRUE(unity_source_plant_step_with_sensitivities(state, smooth_input, dt, seeds, &g));
    const auto gradients = {&g.state[UNITY_SOURCE_U], &g.state[UNITY_SOURCE_V],
        &g.state[UNITY_SOURCE_YAW_RATE], &g.state[UNITY_SOURCE_PHYSICAL_STEERING],
        &g.body_forward_displacement, &g.body_lateral_displacement, &g.yaw_delta,
        &g.maximum_grip_loss_derivative[0], &g.maximum_grip_loss_derivative[1],
        &g.maximum_grip_loss_derivative[2], &g.maximum_grip_loss_derivative[3]};
    size_t output = 0;
    for (const auto *gradient : gradients) {
        for (size_t i = 0; i < kUnityPlantHessianInputs; ++i) {
            const double reference = (*gradient)[i];
            EXPECT_NEAR(h.gradient[output][i], reference, 2.e-6 * std::max(1., std::abs(reference)));
        }
        ++output;
    }

    constexpr double epsilon = 1.e-6;
    for (size_t j = 0; j < kUnityPlantHessianInputs; ++j) {
        auto a = state, b = state;
        auto ua = smooth_input, ub = smooth_input;
        const auto coordinate = [j](auto &s, auto &u) -> double & {
            if (j < 3) return *unity_source_plant_state_coordinates(s)[j];
            return j == 3 ? u.steering_target_rad : u.throttle_normalized;
        };
        coordinate(a, ua) += epsilon;
        coordinate(b, ub) -= epsilon;
        ASSERT_TRUE(unity_source_plant_step_with_hessian(a, ua, dt, &up));
        ASSERT_TRUE(unity_source_plant_step_with_hessian(b, ub, dt, &down));
        for (size_t o = 0; o < kUnityPlantHessianOutputs; ++o)
            for (size_t i = 0; i < kUnityPlantHessianInputs; ++i) {
                EXPECT_DOUBLE_EQ(h.hessian[o][i][j], h.hessian[o][j][i]);
                const double finite = (up.gradient[o][i] - down.gradient[o][i]) / (2. * epsilon);
                EXPECT_NEAR(h.hessian[o][i][j], finite, 1.e-5 * std::max(1., std::abs(finite)));
            }
    }
}
}
