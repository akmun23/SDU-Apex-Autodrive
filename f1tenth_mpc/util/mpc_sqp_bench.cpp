// Offline benchmark of the production SQP on frozen controller problems.
//
//   mpc_sqp_bench solve CASE [ITERATIONS=4] [RADIUS=0.5] [SOLVER_DEADLINE_MS=0]
//       One SQP solve from the case's nominal controls; prints per-iteration
//       model-versus-exact data as JSON.
//   mpc_sqp_bench drive CASE CYCLES [ITERATIONS=4] [DEADLINE_MS=22] [RADIUS=0.5]
//                       [MEASUREMENT_E_Y_SD_M=0] [MEASUREMENT_E_PSI_SD_RAD=0] [SEED=1]
//       Closed loop through mpc_cycle_solve on the source plant itself:
//       the first command of each published plan is applied for 25 ms, a
//       deferred cycle holds the previous command, and the run ends at the
//       first wall contact. Wall-clock timing is real. The controller sees
//       the plant state with errors added to e_y and e_psi each cycle
//       (localization error); the plant itself does not. The errors are
//       independent Gaussians, or, when NOISE_FILE names a file of
//       "e_y_error e_psi_error" lines (blank line between recordings), a
//       randomly chosen recording replayed from a random offset: the real
//       localization error with its tails and time structure.
//       MPC_DISTURBANCE selects the scheduled competition drive. See README.md.
//
// CASE is a file written by mpc_export_case. This tool never touches ROS or the simulator.
#include "mpc_case.hpp"
#include "mpc_batch_replay.hpp"
#include "mpc_control_time_predictor.hpp"
#include "mpc_publication_deadline.hpp"
#include "mpc_source_sqp.hpp"
#include "mpc_trajectory_io.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

using nlohmann::json;
namespace fs = std::filesystem;
using sdu_apex::mpc_util::Case;

namespace {
bool load_case(const fs::path &path, Case *ctx,
               MpcModelControl_t controls[PREDICTION_HORIZON])
{
    if (!sdu_apex::mpc_util::read_case(path.string(), ctx)) return false;
    std::copy_n(ctx->controls, PREDICTION_HORIZON, controls);
    return true;
}

// MPC_OVERRIDE="corridor_margin_m=0.05,weight_grip_loss=0" replaces the
// captured objective weights and margins for this run.
void apply_overrides(MpcSolverConfiguration_t *model, const json &recorded)
{
    const std::pair<const char *, float MpcSolverConfiguration_t::*> fields[] = {
        {"weight_e_y", &MpcSolverConfiguration_t::weight_e_y},
        {"weight_e_psi", &MpcSolverConfiguration_t::weight_e_psi},
        {"weight_u", &MpcSolverConfiguration_t::weight_u},
        {"weight_u_overspeed", &MpcSolverConfiguration_t::weight_u_overspeed},
        {"overspeed_curvature_gain_m", &MpcSolverConfiguration_t::overspeed_curvature_gain_m},
        {"underspeed_curvature_gain_m", &MpcSolverConfiguration_t::underspeed_curvature_gain_m},
        {"lateral_curvature_gain_m", &MpcSolverConfiguration_t::lateral_curvature_gain_m},
        {"heading_curvature_gain_m", &MpcSolverConfiguration_t::heading_curvature_gain_m},
        {"weight_grip_loss", &MpcSolverConfiguration_t::weight_grip_loss},
        {"grip_loss_tolerance", &MpcSolverConfiguration_t::grip_loss_tolerance},
        {"weight_v", &MpcSolverConfiguration_t::weight_v},
        {"weight_r", &MpcSolverConfiguration_t::weight_r},
        {"weight_steering_command", &MpcSolverConfiguration_t::weight_steering_command},
        {"weight_steering_target", &MpcSolverConfiguration_t::weight_steering_target},
        {"weight_throttle_command", &MpcSolverConfiguration_t::weight_throttle_command},
        {"weight_steering_slew", &MpcSolverConfiguration_t::weight_steering_slew},
        {"weight_throttle_slew", &MpcSolverConfiguration_t::weight_throttle_slew},
        {"startup_nominal_throttle_seed", &MpcSolverConfiguration_t::startup_nominal_throttle_seed},
        {"terminal_multiplier", &MpcSolverConfiguration_t::terminal_multiplier},
        {"max_speed_mps", &MpcSolverConfiguration_t::max_speed_mps},
        {"max_steering_rad", &MpcSolverConfiguration_t::max_steering_rad},
        {"corridor_margin_m", &MpcSolverConfiguration_t::corridor_margin_m},
        {"first_prediction_corridor_margin_m", &MpcSolverConfiguration_t::first_prediction_corridor_margin_m},
        {"corridor_preview_halfwidth_m", &MpcSolverConfiguration_t::corridor_preview_halfwidth_m},
        {"nonlinear_corridor_tolerance_m", &MpcSolverConfiguration_t::nonlinear_corridor_tolerance_m}};
    if (!recorded.empty()) {
        for (const auto &[name, member] : fields) model->*member = recorded.at(name).get<float>();
        model->active_speed_ceiling_mps = model->max_speed_mps;
        model->jacobian_threads = recorded.at("jacobian_threads");
    }
    if (const char *threads = std::getenv("MPC_THREADS")) model->jacobian_threads = std::atoi(threads);
    const char *text = std::getenv("MPC_OVERRIDE");
    if (!text) return;
    std::string list = text;
    for (size_t begin = 0; begin < list.size();) {
        size_t end = list.find(',', begin);
        if (end == std::string::npos) end = list.size();
        const std::string item = list.substr(begin, end - begin);
        const size_t eq = item.find('=');
        bool known = false;
        for (const auto &[name, member] : fields)
            if (eq != std::string::npos && item.substr(0, eq) == name) {
                model->*member = std::stof(item.substr(eq + 1));
                known = true;
            }
        if (!known) throw std::runtime_error("unknown MPC_OVERRIDE entry: " + item);
        begin = end + 1;
    }
}

MpcCycleConfiguration_t make_configuration(const Case &ctx,
                                              int iterations, const json &recorded = json::object())
{
    MpcCycleConfiguration_t cfg{};
    cfg.model = ctx.model;
    apply_overrides(&cfg.model, recorded);
    cfg.sqp_violation_penalty = recorded.value("sqp_violation_penalty", 1.e6f);
    if (const char *r = std::getenv("SQP_PENALTY")) cfg.sqp_violation_penalty = std::stof(r);
    cfg.sqp_accuracy_tolerance = recorded.value("sqp_accuracy_tolerance", 0.05f);
    if (const char *r = std::getenv("SQP_ACCURACY")) cfg.sqp_accuracy_tolerance = std::stof(r);
    cfg.sqp_iterations = iterations;
    // The production configurations cap the derivative passes at one force substep.
    cfg.derivative_force_substeps = recorded.value("derivative_force_substeps", 1);
    if (const char *cap = std::getenv("DERIVATIVE_SUBSTEPS")) cfg.derivative_force_substeps = std::atoi(cap);
    return cfg;
}

void competition_publication(MpcCycleConfiguration_t &cfg)
{
    cfg.publication_far_tolerance_m = 0.10f;
    cfg.publication_tolerance_start_stage = 12;
}

json percentile_summary(std::vector<double> v)
{
    if (v.empty()) return nullptr;
    std::sort(v.begin(), v.end());
    const auto at = [&](double q) { return v[static_cast<size_t>(q * (v.size() - 1))]; };
    return {{"p50", at(.5)}, {"p95", at(.95)}, {"p99", at(.99)}, {"max", v.back()}};
}

double physical_clearance(const Case &c, const MpcModelState_t &plant, double progress,
                          const MpcSolverConfiguration_t &model)
{
    auto physical = model;
    physical.corridor_margin_m = physical.first_prediction_corridor_margin_m = 0.f;
    physical.far_stage_corridor_tolerance_m = physical.nonlinear_corridor_tolerance_m = 0.f;
    MpcCycleSourceCorridorCorners_t corners{};
    if (!mpc_cycle_source_exact_corridor_corners(&plant, c.trajectory.data(),
            c.trajectory.size(), c.lap_length_m, progress, &physical, 1, &corners))
        throw std::runtime_error("invalid physical corridor");
    return std::min(*std::min_element(corners.left, corners.left + 4),
                    *std::min_element(corners.right, corners.right + 4));
}

int solve_case(const fs::path &dir, int iterations, double radius, double deadline_ms)
{
    auto ctx = std::make_unique<Case>();
    MpcModelControl_t controls[PREDICTION_HORIZON]{};
    if (!load_case(dir, ctx.get(), controls)) return 3;
    auto cfg = make_configuration(*ctx, iterations);
    cfg.objective_schedule = &ctx->objective;
    MpcCycleObjectiveSchedule_t overridden_objective{};
    const auto &source = ctx->model;
    const auto &model = cfg.model;
    if (model.weight_u != source.weight_u || model.weight_u_overspeed != source.weight_u_overspeed ||
        model.overspeed_curvature_gain_m != source.overspeed_curvature_gain_m ||
        model.underspeed_curvature_gain_m != source.underspeed_curvature_gain_m ||
        model.lateral_curvature_gain_m != source.lateral_curvature_gain_m ||
        model.heading_curvature_gain_m != source.heading_curvature_gain_m ||
        model.weight_e_y != source.weight_e_y || model.weight_e_psi != source.weight_e_psi) {
        MpcCycleNominal_t nominal{};
        nominal.valid = 1;
        nominal.horizon = PREDICTION_HORIZON;
        nominal.states[0] = ctx->initial_state;
        nominal.progress[0] = ctx->progress_m;
        for (int k = 0; k < nominal.horizon; ++k)
            if (!mpc_cycle_source_exact_stage(&nominal.states[k], nominal.progress[k], &controls[k],
                    ctx->trajectory.data(), ctx->trajectory.size(), ctx->lap_length_m,
                    ctx->prediction_dt, &nominal.states[k + 1], &nominal.progress[k + 1])) return 4;
        if (!mpc_cycle_build_objective_schedule(&nominal, ctx->objective.references,
                &model, &overridden_objective)) return 4;
        cfg.objective_schedule = &overridden_objective;
    }
    sdu_apex::source_sqp::Options options{};
    options.maximum_iterations = iterations;
    options.radius = radius;
    if (deadline_ms > 0.)
        options.deadline_us = mpc_cycle_monotonic_time_us() + 1000. * deadline_ms;
    if (const char *r = std::getenv("SQP_PENALTY")) options.violation_penalty = std::atof(r);
    options.accuracy_tolerance = cfg.sqp_accuracy_tolerance;
    auto result = std::make_unique<sdu_apex::source_sqp::Result>();
    const bool ok = sdu_apex::source_sqp::solve(
        ctx->initial_state, ctx->progress_m, ctx->trajectory.data(),
        ctx->trajectory.size(), ctx->lap_length_m, ctx->prediction_dt, cfg,
        controls, options, result.get());
    json out = {{"case", dir.string()}, {"ok", ok}};
    if (ok) {
        json history = json::array();
        for (const auto &it : result->history)
            history.push_back({
                {"accepted", it.accepted}, {"accurate", it.accurate},
                {"feasible_before", it.feasible_before},
                {"violation_before", it.violation_before}, {"violation_trial", it.violation_trial},
                {"qp_converged", it.qp_converged},
                {"qp_iterations", it.qp_iterations}, {"qp_rounds", it.qp_rounds},
                {"step_inf", it.step_inf}, {"radius", it.radius}, {"active", it.radius_active},
                {"cost_before", it.cost_before}, {"cost_trial", it.cost_trial},
                {"predicted", it.predicted_reduction}, {"actual", it.actual_reduction},
                {"ratio", it.ratio}, {"rejected", it.rejected_trials},
                {"slip_before", it.grip_cost_before}, {"slip_trial", it.grip_cost_trial},
                {"slip_predicted", it.grip_cost_predicted},
                {"new_slip", it.newly_active_grip}, {"lin_ms", it.linearization_ms}, {"model_ms", it.model_ms},
                {"qp_ms", it.qp_ms}, {"roll_ms", it.rollout_ms}, {"ms", it.total_ms},
                {"corrections", it.corrections}, {"attempts", it.attempts}});
        out["initial_feasible"] = result->initial_feasible;
        out["final_feasible"] = result->final_feasible;
        out["final_publishable"] = result->final_publishable;
        out["converged"] = result->converged;
        out["restarted"] = result->restarted;
        out["termination"] = static_cast<int>(result->termination);
        out["initial_cost"] = result->initial_cost;
        out["final_cost"] = result->final_cost;
        out["initial_violation"] = result->initial_violation;
        out["final_violation"] = result->final_violation;
        out["final_margin"] = result->final_minimum_corridor_m;
        out["rollouts"] = result->rollouts;
        out["radius"] = result->radius;
        out["history"] = std::move(history);
        out["controls"] = json::array();
        for (const auto &control : result->optimal.controls)
            out["controls"].push_back({control.steering_target_rad, control.throttle_command});
        out["rollout"] = json::array();
        double min_physical = INFINITY;
        for (int k = 1; k <= PREDICTION_HORIZON; ++k) {
            const auto &state = result->optimal.states[k].plant;
            MpcCycleSourceCorridorCorners_t g{};
            if (!mpc_cycle_source_exact_corridor_corners(&state, ctx->trajectory.data(),
                    ctx->trajectory.size(), ctx->lap_length_m, result->optimal.progress[k],
                    &ctx->model, k, &g)) return 4;
            const double physical = physical_clearance(*ctx, state, result->optimal.progress[k], ctx->model);
            min_physical = std::min(min_physical, physical);
            out["rollout"].push_back({{"stage", k}, {"s", result->optimal.progress[k]},
                {"u", state.u}, {"e_y", state.e_y}, {"e_psi", state.e_psi},
                {"steering", state.actual_steering_angle},
                {"physical_margin", physical},
                {"margin", std::min(*std::min_element(g.left, g.left + 4),
                                    *std::min_element(g.right, g.right + 4))}});
        }
        out["physical_margin"] = min_physical;
        if (std::getenv("MPC_OVERRIDE")) {
            auto captured = cfg;
            captured.model = source;
            captured.objective_schedule = &ctx->objective;
            double cost;
            float margin, corridor[PREDICTION_HORIZON + 1][2]{};
            if (!mpc_cycle_score_candidate_plan_and_corridor_for_diagnostics(
                    &result->optimal, ctx->trajectory.data(), ctx->trajectory.size(),
                    ctx->lap_length_m, &captured, &cost, &margin, corridor, nullptr)) return 4;
            out["captured_objective_cost"] = cost;
        }
        if (const char *limit = std::getenv("SQP_PROBE_ITERATIONS")) {
            auto probe = std::make_unique<sdu_apex::source_sqp::Result>();
            options.maximum_iterations = std::stoi(limit);
            options.deadline_us = 0.;
            if (!sdu_apex::source_sqp::solve(ctx->initial_state, ctx->progress_m,
                    ctx->trajectory.data(), ctx->trajectory.size(), ctx->lap_length_m,
                    ctx->prediction_dt, cfg, controls, options, probe.get())) return 4;
            auto state = ctx->initial_state;
            double progress = ctx->progress_m;
            out["one_action_probe"] = json::array();
            for (int k = 0; k < 25; ++k) {
                const auto &action = k == 0 ? probe->optimal.controls[k] : result->optimal.controls[k];
                if (!mpc_cycle_source_exact_stage(&state, progress, &action, ctx->trajectory.data(),
                        ctx->trajectory.size(), ctx->lap_length_m, ctx->prediction_dt,
                        &state, &progress)) return 4;
                const auto &reference = result->optimal.states[k + 1].plant;
                out["one_action_probe"].push_back({
                    {"delta_ey", state.plant.e_y - reference.e_y},
                    {"delta_u", state.plant.u - reference.u},
                    {"delta_yaw", state.plant.e_psi - reference.e_psi},
                    {"delta_progress", progress - result->optimal.progress[k + 1]},
                    {"margin", physical_clearance(*ctx, state.plant, progress, ctx->model)}});
            }
        }
    }
    std::cout << out.dump() << '\n';
    return 0;
}

// Recorded localization errors, one vector per recording.
std::vector<std::vector<std::pair<double, double>>> load_noise_recordings(const char *path)
{
    std::vector<std::vector<std::pair<double, double>>> recordings(1);
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("cannot open NOISE_FILE ") + path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            if (!recordings.back().empty()) recordings.emplace_back();
            continue;
        }
        std::istringstream fields(line);
        double e_y = 0., e_psi = 0.;
        fields >> e_y >> e_psi;
        recordings.back().emplace_back(e_y, e_psi);
    }
    if (recordings.back().empty()) recordings.pop_back();
    if (recordings.empty()) throw std::runtime_error("empty NOISE_FILE");
    return recordings;
}

int drive(const fs::path &dir, int cycles, int iterations, double deadline_ms, double radius,
          double e_y_sd, double e_psi_sd, unsigned noise_seed)
{
    std::mt19937 generator(noise_seed);
    std::normal_distribution<double> unit(0., 1.);
    std::vector<std::vector<std::pair<double, double>>> recordings;
    const std::pair<double, double> *recording = nullptr;
    size_t recording_size = 0, recording_offset = 0;
    double recording_sign = 1.;
    if (const char *path = std::getenv("NOISE_FILE")) {
        recordings = load_noise_recordings(path);
        const auto &chosen = recordings[generator() % recordings.size()];
        recording = chosen.data();
        recording_size = chosen.size();
        recording_offset = generator() % recording_size;
        recording_sign = (generator() & 1u) ? 1. : -1.;
    }
    auto ctx = std::make_unique<Case>();
    MpcModelControl_t seed[PREDICTION_HORIZON]{};
    if (!load_case(dir, ctx.get(), seed)) return 3;
    auto cfg = make_configuration(*ctx, iterations);
    auto memory = std::make_unique<MpcCycleMemory_t>();
    memory->sqp_radius = radius;
    memory->command_epoch_ns = ctx->command_epoch_ns;
    memory->warm_start_controls_valid = 1;
    memory->warm_start_control_count = PREDICTION_HORIZON;
    std::copy_n(seed, PREDICTION_HORIZON, memory->warm_start_controls);
    auto state = ctx->initial_state;
    double progress = ctx->progress_m;
    const auto epoch_step = static_cast<std::int64_t>(std::llround(1.e9 * ctx->prediction_dt));
    MpcModelControl_t held = seed[0];
    int published = 0, deferred = 0, longest_deferral = 0, run = 0, crashed_at = -1;
    int slow = 0, unconverged = 0, rejected_horizons = 0;
    std::vector<double> solve_ms, margins;
    json cycle_log = json::array();
    std::vector<double> racing_errors;     // |predicted - exact| / cost_before, accepted racing steps
    std::vector<double> rejected_errors;   // the same for trials that were not taken
    auto physical_corridor = ctx->model;
    physical_corridor.corridor_margin_m = physical_corridor.first_prediction_corridor_margin_m = 0.f;
    physical_corridor.nonlinear_corridor_tolerance_m = 0.f;
    for (int tick = 0; tick < cycles; ++tick) {
        cfg.command_epoch_ns = ctx->command_epoch_ns + epoch_step * tick;
        cfg.absolute_deadline_monotonic_us = mpc_cycle_monotonic_time_us() + deadline_ms * 1000.;
        auto result = std::make_unique<MpcCycleCycleResult_t>();
        auto measured = state;
        if (recording) {
            const auto &error = recording[(recording_offset + tick) % recording_size];
            measured.plant.e_y += recording_sign * error.first;
            measured.plant.e_psi += recording_sign * error.second;
        } else {
            measured.plant.e_y += e_y_sd * unit(generator);
            measured.plant.e_psi += e_psi_sd * unit(generator);
        }
        const auto status = mpc_cycle_solve(
            &measured, progress, ctx->trajectory.data(), ctx->trajectory.size(),
            ctx->lap_length_m, ctx->prediction_dt, PREDICTION_HORIZON, &cfg,
            memory.get(), result.get());
        for (int i = 0; i < result->source_iteration_metrics_count; ++i) {
            const auto &m = result->source_iteration_metrics[i];
            if (m.feasible_before && m.cost_before > 0. && std::isfinite(m.cost_trial) &&
                m.predicted_reduction > 0.)
                (m.accepted ? racing_errors : rejected_errors).push_back(std::abs(m.predicted_reduction -
                                                 (m.cost_before - m.cost_trial)) / m.cost_before);
        }
        const double ms = result->total_cycle_us / 1000.;
        solve_ms.push_back(ms);
        slow += ms >= deadline_ms;
        const bool ok = status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE;
        rejected_horizons += status == MPC_CYCLE_CYCLE_REJECTED_NONLINEAR_ROLLOUT;
        if (ok) {
            // Exactly what the controller node would publish.
            held.steering_target_rad = result->published_steering_command;
            held.throttle_command = result->published_throttle;
            ++published;
            run = 0;
            unconverged += !result->source_exact_nlp_kkt_converged;
        } else {
            ++deferred;
            longest_deferral = std::max(longest_deferral, ++run);
        }
        MpcCycleState_t next{};
        double next_progress = 0.;
        if (!mpc_cycle_source_exact_stage(&state, progress, &held, ctx->trajectory.data(),
                ctx->trajectory.size(), ctx->lap_length_m, ctx->prediction_dt, &next,
                &next_progress)) {
            crashed_at = tick;
            break;
        }
        MpcCycleSourceCorridorCorners_t g{};
        double margin = INFINITY;
        if (mpc_cycle_source_exact_corridor_corners(&next.plant, ctx->trajectory.data(),
                ctx->trajectory.size(), ctx->lap_length_m, next_progress, &ctx->model, 1, &g))
            for (int c = 0; c < 4; ++c) margin = std::min({margin, g.left[c], g.right[c]});
        double clearance = INFINITY;
        if (!mpc_cycle_source_exact_corridor_corners(&next.plant, ctx->trajectory.data(),
                ctx->trajectory.size(), ctx->lap_length_m, next_progress, &physical_corridor, 1, &g))
            return 4;
        for (int c = 0; c < 4; ++c) clearance = std::min({clearance, g.left[c], g.right[c]});
        margins.push_back(margin);
        cycle_log.push_back({{"t", tick}, {"s", progress}, {"u", state.plant.u},
                             {"status", static_cast<int>(status)}, {"seed_failure", result->sqp_seed_failure}, {"ms", ms},
                             {"margin", margin},
                             {"physical_clearance", clearance},
                             {"steering", state.plant.actual_steering_angle},
                             {"e_y", state.plant.e_y}, {"e_psi", state.plant.e_psi},
                             {"initial_feasible", bool(result->source_exact_nlp_initial_source_feasible)},
                             {"final_feasible", bool(result->source_exact_nlp_final_source_feasible)},
                             {"horizon_margin", result->source_exact_nlp_final_original_margin_m},
                             {"violation", result->source_exact_nlp_final_original_violation},
                             {"initial_cost", result->source_exact_nlp_initial_source_cost},
                             {"final_cost", result->source_exact_nlp_final_source_cost},
                             {"iters", result->sqp_iterations_attempted}});
        state = next;
        progress = next_progress;
        if (clearance < 0.) {
            crashed_at = tick;
            break;
        }
    }
    json out = {{"cycles", cycles}, {"ran", static_cast<int>(solve_ms.size())},
                {"published", published}, {"rejected_horizons", rejected_horizons}, {"deferred", deferred},
                {"longest_deferral", longest_deferral}, {"slow_cycles", slow},
                {"unconverged_published", unconverged}, {"crashed_at", crashed_at},
                {"final_progress", progress}, {"solve_ms", percentile_summary(solve_ms)},
                {"racing_errors", racing_errors}, {"rejected_errors", rejected_errors},
                {"log", std::move(cycle_log)}};
    std::cout << out.dump() << '\n';
    return crashed_at >= 0 ? 1 : 0;
}
using namespace f1tenth_mpc;
constexpr int kDrivePeriodMs = 25;

struct DriveSnapshot {
    MpcModelState_t plant{};
    double progress{};
};

struct ScheduledDrive {
    std::map<int, MpcModelControl_t> controls;

    MpcModelControl_t at(int ms) const
    {
        auto stage = controls.upper_bound(ms + kDrivePeriodMs / 2);
        if (stage == controls.begin() || ms - (--stage)->first > kDrivePeriodMs / 2) return {};
        auto command = stage->second;
        constexpr double steer_tick = SOURCE_MAX_STEERING_RAD / 1000.;
        command.steering_target_rad = std::round(command.steering_target_rad / steer_tick) * steer_tick;
        command.throttle_command = std::round(command.throttle_command * 1000.) / 1000.;
        return command;
    }

    void publish(int target, const MpcCycleCycleResult_t &result, int last_request)
    {
        controls.erase(controls.begin(), controls.upper_bound(last_request));
        controls.erase(controls.lower_bound(target), controls.end());
        for (int k = 0; k < result.candidate_control_count; ++k)
            controls.emplace(target + k * kDrivePeriodMs, result.candidate_controls[k]);
    }
};

MpcOdomSample odometry(const Case &c, const DriveSnapshot &snapshot, int64_t stamp)
{
    MpcTrajectorySample_t sample{};
    if (!mpc_trajectory_sample(c.trajectory.data(), c.trajectory.size(), c.lap_length_m,
            snapshot.progress, &sample))
        throw std::runtime_error("invalid odometry reference");
    const auto &p = snapshot.plant;
    return {stamp, sample.x - std::sin(sample.heading) * p.e_y,
            sample.y + std::cos(sample.heading) * p.e_y,
            sample.heading + p.e_psi, p.u, p.v, p.r};
}

int disturbed_drive(const Case &c, int cycles, int iterations, double deadline_ms,
                    unsigned seed, const json &profile, const json &recording)
{
    constexpr int period_ms = kDrivePeriodMs;
    constexpr int64_t offset_ns = 1'000'000'000;
    const auto stamp = [](int ms) { return offset_ns + ms * 1'000'000LL; };
    const auto scale = [&](const char *key, double fallback = 0.) {
        return profile.value(key, fallback);
    };
    const double age = scale("age_ms", 9.);
    const double jitter = scale("jitter_ms");
    const double repeat = scale("repeat");
    const double gap = scale("gap_probability");
    const double stall = scale("stall_probability");
    const double side = scale("pose_lateral_m");
    const double p95 = scale("pose_p95_m");
    const double peak = scale("pose_max_m");
    const double min_compute = scale("compute_min", 1.);
    const bool timed = profile.value("wall_clock", false);
    const bool trace = profile.value("trace", false);
    const int compare_stride = profile.value("compare_stride", 0);
    const bool perfect_state = profile.value("perfect_state", false);
    const int flying_laps = profile.value("flying_laps", 3);
    const double finish_progress = scale("finish_progress_m", INFINITY);
    const int actuator_delay = profile.value("actuator_delay_ms", 0);
    if (std::lround(c.prediction_dt * 1000.) != period_ms || actuator_delay < 0)
        throw std::runtime_error("competition drive requires 25 ms stages and nonnegative actuator delay");
    const bool recorded = !recording.empty();
    if (recorded) {
        const auto &rows = recording.at("packets");
        if (rows.size() < 2 || rows.front().at("ms") != 0)
            throw std::runtime_error("packet trace requires at least two packets starting at zero");
        for (size_t i = 1; i < rows.size(); ++i)
            if (rows[i].at("ms") <= rows[i - 1].at("ms") || rows[i].at("span").get<int>() < 0)
                throw std::runtime_error("packet trace has unordered or invalid spans");
    }
    const bool drive_from_rest = std::abs(c.initial_state.plant.u) < 0.1f;
    // The competition logs reference the first hairpin at progress 58 m.
    constexpr double hairpin = 58.;
    std::mt19937 rng(seed);
    const auto random = [&] { return (rng() + .5) / 4294967296.; };
    const int phase = std::lround((2. * random() - 1.) * scale("phase_ms"));
    std::mt19937 pose_rng(seed ^ 0x9e3779b9U);
    const double lag = scale("pose_lag_m") + scale("pose_lag_spread_m") *
        (2. * (pose_rng() + .5) / 4294967296. - 1.);

    const auto recorded_config = recording.value("mpc_configuration", json::object());
    auto cfg = make_configuration(c, iterations, recorded_config);
    if (recorded) {
        cfg.publication_far_tolerance_m = recorded_config.value("publication_far_tolerance_m", 0.f);
        cfg.publication_tolerance_start_stage = recorded_config.value("publication_tolerance_start_stage", 0);
    } else {
        competition_publication(cfg);
    }
    const auto scheduling_lead_ns = static_cast<int64_t>(1e6 * std::min(
        recorded_config.value("end_to_end_cycle_budget_ms", 22.),
        recorded_config.value("cycle_budget_ms", 22.))) + 2'000'000;
    MpcControlTimePredictorConfig predictor;
    predictor.command_actuation_delay_s = recorded_config.value("command_actuation_delay_s", 0.);
    auto memory = std::make_unique<MpcCycleMemory_t>();
    auto result = std::make_unique<MpcCycleCycleResult_t>();
    auto candidate_memory = std::make_unique<MpcCycleMemory_t>();
    auto entry_memory = compare_stride > 0 ? std::make_unique<MpcCycleMemory_t>() : nullptr;
    DriveSnapshot truth{c.initial_state.plant, c.progress_m};
    if (!vehicle_model_initialize_plant_state(&truth.plant)) return 4;

    ScheduledDrive schedule;
    cfg.command_epoch_ns = stamp(0);
    cfg.solve_to_stationarity = drive_from_rest;
    mpc_cycle_memory_set_warm_start_controls_at_epoch(
        memory.get(), c.controls, PREDICTION_HORIZON, stamp(0));
    const auto solve = [&](const MpcCycleState_t &state, double progress) {
        return mpc_cycle_solve(&state, progress, c.trajectory.data(), c.trajectory.size(),
            c.lap_length_m, c.prediction_dt, PREDICTION_HORIZON, &cfg, candidate_memory.get(),
            result.get());
    };
    if (drive_from_rest) {
        *candidate_memory = *memory;
        if (solve(c.initial_state, c.progress_m) != MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE) {
            std::cout << json{{"startup_failed", true}, {"iters", result->sqp_iterations_attempted}} << '\n';
            return 1;
        }
        *memory = *candidate_memory;
        schedule.publish(0, *result, -period_ms);
    }
    cfg.solve_to_stationarity = false;
    const int startup_iterations = drive_from_rest ? result->sqp_iterations_attempted : 0;

    struct Packet {
        int request, acquisition, receipt;
        bool repeated;
        double compute, pose;
        MpcOdomSample odom{};
        MpcModelState_t plant{};
    };
    std::deque<Packet> packets;
    std::deque<std::pair<int, MpcModelControl_t>> pending_controls;
    std::array<DriveSnapshot, 512> samples{};
    MpcCommandHistory requests;
    MpcSyncConfig sync_config;
    sync_config.map_pose_gain = scale("map_pose_gain", sync_config.map_pose_gain);
    MpcStateSynchronizer sync(sync_config), map_odometry;
    sdu_apex::mpc_util::BatchDriveSensors sensors;
    size_t packet_index = 0, anchor_index = 0;
    const auto &trace_packets = recorded ? recording.at("packets") : recording;
    const auto &trace_anchors = recorded ? recording.at("anchors") : recording;
    std::vector<std::pair<double, std::array<double, 3>>> anchor_residuals;
    double progress_offset = 0.;
    if (recorded) {
        if (trace_anchors.empty())
            throw std::runtime_error("packet trace has no map anchors");
        for (const auto &anchor : trace_anchors)
            anchor_residuals.emplace_back(anchor.at("progress").get<double>(),
                anchor.at("body_error").get<std::array<double, 3>>());
        std::stable_sort(anchor_residuals.begin(), anchor_residuals.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
        progress_offset = std::round((trace_anchors.front().at("progress").get<double>() -
            truth.progress) / c.lap_length_m) * c.lap_length_m;
    }
    int last_request = -period_ms, last_receipt = -1, gap_until = -1, warm_source = -period_ms;
    int published = 0, attempts = 0, repeated = 0, requested = 0, lost = 0, coalesced = 0;
    int converged = 0, iteration_sum = 0, rejected = 0, contact_ms = -1, timing_misses = 0;
    int due_ms = 0, physics_ms = 0;
    double min_margin = INFINITY;
    double split_s = drive_from_rest ? c.lap_length_m : c.progress_m;
    double prior_split_ms = NAN;
    std::vector<double> laps, solve_ms, ages, innovations;
    json first_violation, first_rejection, log = json::array(), truth_log = json::array();
    for (int ms = 0; ms < period_ms * cycles; ++ms) {
        if (recorded && packet_index < trace_packets.size() &&
                ms == trace_packets[packet_index].at("ms")) {
            const auto &row = trace_packets[packet_index++];
            last_request = ms;
            const auto control = schedule.at(ms);
            requests.push({stamp(ms), control.steering_target_rad, control.throttle_command, true});
            pending_controls.emplace_back(ms + actuator_delay, control);
            const int receipt = std::max(last_receipt, ms + row.at("receipt_ms").get<int>());
            const auto budget = row.value("solve_budget_ms", json());
            const double compute = budget.is_null() ? deadline_ms : budget.get<double>();
            Packet packet{ms, ms, receipt, false, compute, 0.};
            const auto pose = odometry(c, truth, stamp(ms));
            packet.repeated = !sensors.observe(pose.stamp_ns, pose, truth.plant, control,
                row.at("observed").get<bool>(), packet.odom, packet.plant);
            packets.push_back(packet);
            last_receipt = receipt;
            ++requested;
            if (trace) {
                truth_log.push_back({{"ms", ms}, {"physics_ms", physics_ms},
                    {"s", truth.progress}, {"ey", truth.plant.e_y},
                    {"epsi", truth.plant.e_psi}, {"x", pose.x}, {"y", pose.y}, {"yaw", pose.yaw},
                    {"u", pose.u}, {"v", pose.v}, {"r", pose.yaw_rate},
                    {"steering_target", control.steering_target_rad}, {"throttle", control.throttle_command}});
            }
        } else if (!recorded && ms % period_ms == 0) {
            last_request = ms;
            const auto control = schedule.at(ms);
            requests.push({stamp(ms), static_cast<double>(control.steering_target_rad),
                          control.throttle_command, true});
            pending_controls.emplace_back(ms + actuator_delay, control);
            ++requested;
            const double gap_draw = random(), duration = random(), stale = random();
            const double age_jitter = (2. * random() - 1.) * jitter;
            const double compute = min_compute + (1. - min_compute) * random();
            const double pose = 2. * random() - 1.;
            if (ms >= gap_until && gap_draw < stall + gap) {
                gap_until = ms + (gap_draw < stall ? 350 : 50 + std::lround(90. * duration));
            }
            if (ms < gap_until) {
                ++lost;
            } else {
                const int acquired = std::max(0, ms + phase);
                const int receipt = std::max({last_receipt, acquired,
                    ms + static_cast<int>(std::lround(age + age_jitter))});
                packets.push_back({ms, acquired, receipt, stale < repeat, compute, pose});
                last_receipt = receipt;
            }
        }

        samples[ms % samples.size()] = truth;
        while (!pending_controls.empty() && pending_controls.front().first == ms) {
            const auto [time, control] = pending_controls.front();
            if (!vehicle_model_queue_command(&truth.plant, control.steering_target_rad,
                    control.throttle_command, 1)) return 4;
            samples[ms % samples.size()] = truth;
            pending_controls.pop_front();
        }

        while (!packets.empty() && packets.front().receipt <= ms) {
            const auto packet = packets.front();
            packets.pop_front();
            const auto &observed = samples[packet.acquisition % samples.size()];
            const auto odom = recorded ? packet.odom : odometry(c, observed, stamp(packet.request));
            const auto &source_plant = recorded && !perfect_state ? packet.plant : observed.plant;
            const bool corrected = !packet.repeated;
            sync.push_odometry(odom);
            repeated += !corrected;
            if (recorded) {
                map_odometry.push_odometry(odom);
                while (anchor_index < trace_anchors.size()) {
                    const auto &anchor = trace_anchors[anchor_index];
                    const double source_ms = anchor.at("source_ms");
                    if (anchor.at("receipt_ms") > ms || source_ms > packet.request) break;
                    ++anchor_index;
                    const int sampled = std::lround(source_ms);
                    if (sampled < 0 || ms - sampled >= static_cast<int>(samples.size())) continue;
                    const auto &anchor_sample = samples[sampled % samples.size()];
                    const auto truth_pose = odometry(c, anchor_sample, stamp(sampled));
                    const double progress = anchor_sample.progress + progress_offset;
                    auto nearest = std::lower_bound(anchor_residuals.begin(), anchor_residuals.end(), progress,
                        [](const auto &row, double s) { return row.first < s; });
                    if (nearest != anchor_residuals.begin() &&
                        (nearest == anchor_residuals.end() ||
                         progress - std::prev(nearest)->first < nearest->first - progress)) --nearest;
                    const auto &error = nearest->second;
                    const double co = std::cos(truth_pose.yaw), si = std::sin(truth_pose.yaw);
                    map_odometry.set_map_pose({offset_ns + std::llround(source_ms * 1e6),
                        truth_pose.x + co * error[0] - si * error[1],
                        truth_pose.y + si * error[0] + co * error[1],
                        truth_pose.yaw + error[2]});
                }
                MpcSynchronizedState map_pose;
                if (map_odometry.state_at_odometry_epoch(odom.stamp_ns, &map_pose) == MpcSyncStatus::kOk)
                    sync.set_map_pose({odom.stamp_ns, map_pose.map_x, map_pose.map_y, map_pose.map_yaw});
            }
            if (!corrected) continue;
            if (!packets.empty() && packets.front().receipt <= ms) {
                ++coalesced;
                continue;
            }

            if (!recorded) {
                // Synthetic pose disturbance for controlled sensitivity tests.
                const double from_corner = std::remainder(observed.progress - hairpin, c.lap_length_m);
                const double envelope = std::exp(-0.5 * std::pow((from_corner + 0.45) / 1.15, 2));
                const double magnitude = std::abs(packet.pose);
                const double offset = std::copysign(magnitude <= .95 ? p95 * magnitude / .95 :
                    p95 + (std::max(peak, p95) - p95) * (magnitude - .95) / .05, packet.pose);
                DriveSnapshot map = observed;
                map.progress -= lag * envelope;
                map.plant.e_y += (side + offset) * envelope;
                const auto pose = odometry(c, map, odom.stamp_ns);
                MpcSynchronizedState unfiltered;
                if (sync.synchronize(stamp(ms), &unfiltered) == MpcSyncStatus::kOk && envelope > .2)
                    innovations.push_back(std::hypot(pose.x - unfiltered.map_x, pose.y - unfiltered.map_y));
                sync.set_map_pose({odom.stamp_ns, pose.x, pose.y, odom.yaw});
            }

            if (ms == 0 && drive_from_rest) continue;
            MpcSynchronizedState source;
            if (sync.synchronize(stamp(ms), &source) != MpcSyncStatus::kOk) continue;
            if (perfect_state) {
                const auto exact = odometry(c, observed, stamp(packet.request));
                source.map_x = exact.x;
                source.map_y = exact.y;
                source.map_yaw = exact.yaw;
                source.u = exact.u;
                source.v = exact.v;
                source.yaw_rate = exact.yaw_rate;
            }
            ages.push_back(ms - packet.request);
            auto planned_requests = requests;
            const auto target_ns = mpc_next_bridge_request_epoch(stamp(last_request),
                stamp(ms) + scheduling_lead_ns, stamp(period_ms) - offset_ns);
            const int target = (target_ns - offset_ns) / 1'000'000;
            for (int t = last_request + period_ms; t < target; t += period_ms) {
                const auto control = schedule.at(t);
                planned_requests.push({stamp(t), static_cast<double>(control.steering_target_rad),
                                       control.throttle_command, true});
            }

            MpcControlTimePrediction prediction;
            if (predict_to_control_time(MpcControlTimeMode::kAcceptedModelCommandHistory,
                    source, target_ns, planned_requests, c.trajectory.data(), c.trajectory.size(),
                    c.lap_length_m, c.trajectory.size(), nullptr, &source_plant,
                    source.source_stamp_ns, observed.progress, predictor, &prediction) != MpcControlTimeStatus::kOk)
                return 4;
            MpcCycleState_t state{};
            state.plant = prediction.plant_state;
            state.plant.e_y = prediction.projection.lateral_error;
            state.plant.e_psi = prediction.projection.heading_error;
            const bool warm = mpc_observation_uses_warm_start(true, stamp(packet.request),
                stamp(warm_source));
            *candidate_memory = warm ? *memory : MpcCycleMemory_t{};
            const bool compare = trace && entry_memory && (attempts + 1) % compare_stride == 0;
            if (compare) *entry_memory = *candidate_memory;
            cfg.command_epoch_ns = target_ns;
            cfg.sqp_iterations = timed || recorded ? iterations : std::max(1, static_cast<int>(
                std::lround(iterations * packet.compute)));
            cfg.absolute_deadline_monotonic_us = deadline_ms > 0. && (timed || recorded)
                ? mpc_cycle_monotonic_time_us() +
                1000. * (recorded ? std::min(deadline_ms, packet.compute) : deadline_ms * packet.compute) : 0.;
            const auto status = solve(state, prediction.progress_m);
            ++attempts;
            solve_ms.push_back(result->total_cycle_us / 1000.);
            iteration_sum += result->sqp_iterations_attempted;
            converged += result->source_exact_nlp_kkt_converged;
            timing_misses += status == MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET;
            if (status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE) {
                ++published;
                schedule.publish(target, *result, last_request);
                *memory = *candidate_memory;
                warm_source = packet.request;
            } else if (status == MPC_CYCLE_CYCLE_REJECTED_NONLINEAR_ROLLOUT) {
                ++rejected;
                if (first_rejection.is_null()) {
                    first_rejection = {{"ms", ms}, {"s", truth.progress},
                        {"estimated_s", prediction.progress_m},
                        {"stage", result->nonlinear_failure_stage},
                        {"margin", result->source_exact_nlp_final_physical_margin_m}};
                }
            }
            if (trace) {
                MpcTrajectorySample_t reference{};
                if (!mpc_trajectory_sample(c.trajectory.data(), c.trajectory.size(),
                        c.lap_length_m, prediction.progress_m, &reference)) return 4;
                log.push_back({{"ms", ms}, {"s", truth.progress}, {"u", truth.plant.u},
                    {"source_ms", packet.request}, {"target_ms", target},
                    {"ey", truth.plant.e_y}, {"epsi", truth.plant.e_psi},
                    {"estimated_s", prediction.progress_m}, {"estimated_ey", state.plant.e_y},
                    {"estimated_epsi", state.plant.e_psi}, {"estimated_r", state.plant.r},
                    {"estimated_u", state.plant.u}, {"status", status},
                    {"stage", result->nonlinear_failure_stage},
                    {"plan_margin", result->source_exact_nlp_final_physical_margin_m},
                    {"reserve", bool(result->source_exact_nlp_final_reserve_satisfied)},
                    {"target_u", reference.speed},
                    {"solve_ms", result->total_solve_us / 1000.},
                    {"nominal_ms", result->nominal_build_us / 1000.},
                    {"validation_ms", result->validation_us / 1000.},
                    {"converged", bool(result->source_exact_nlp_kkt_converged)},
                    {"first_steering", result->first_control.steering_target_rad},
                    {"first_throttle", result->first_control.throttle_command},
                    {"iters", result->sqp_iterations_attempted},
                    {"cost", result->source_exact_nlp_final_source_cost}});
                if (compare) {
                    // Copy the same entry memory, including the carried radius and
                    // curvature. Capture it before the live solve commits its plan.
                    const auto budgeted_cost = result->source_exact_nlp_final_source_cost;
                    const auto budgeted_throttle = result->source_optimized_controls[0].throttle_command;
                    const auto live = cfg;
                    cfg.absolute_deadline_monotonic_us = 0.;
                    cfg.sqp_iterations = MPC_CYCLE_MAX_SQP_ITERATIONS;
                    *candidate_memory = *entry_memory;
                    const auto offline_status = solve(state, prediction.progress_m);
                    log.back()["long_solve"] = {{"status", offline_status},
                        {"converged", bool(result->source_exact_nlp_kkt_converged)},
                        {"reserve", bool(result->source_exact_nlp_final_reserve_satisfied)},
                        {"iters", result->sqp_iterations_attempted},
                        {"cost", result->source_exact_nlp_final_source_cost},
                        {"cost_delta", result->source_exact_nlp_final_source_cost - budgeted_cost},
                        {"throttle_delta", result->source_optimized_controls[0].throttle_command -
                            budgeted_throttle}};
                    cfg = live;
                }
            }
        }

        const double margin = physical_clearance(c, truth.plant, truth.progress, cfg.model);
        min_margin = std::min(min_margin, margin);
        due_ms = ms;
        if (margin < 0.) {
            first_violation = {{"ms", ms}, {"s", truth.progress}, {"stage", 0}, {"margin", margin}};
            contact_ms = ms;
            break;
        }
        if (truth.progress >= finish_progress) break;
        if (truth.progress >= split_s) {
            if (std::isfinite(prior_split_ms)) laps.push_back((ms - prior_split_ms) * .001);
            prior_split_ms = ms;
            split_s += c.lap_length_m;
            if (static_cast<int>(laps.size()) == flying_laps) break;
        }
        int ticks = 1;
        if (recorded) {
            if (packet_index == trace_packets.size()) break;
            const int next_request = trace_packets[packet_index].at("ms");
            const int span = trace_packets[packet_index].at("span");
            const int interval = next_request - last_request;
            const int offset = ms - last_request;
            ticks = ((offset + 1) * span + interval / 2) / interval -
                (offset * span + interval / 2) / interval;
        }
        for (int tick = 0; tick < ticks; ++tick) {
            if (recorded) sensors.start_tick(truth.plant);
            const auto step = mpc_vehicle_model_propagate(&truth.plant, .001f, 0.f);
            if (!step.valid || !mpc_trajectory_advance_tracking(c.trajectory.data(), c.trajectory.size(),
                    c.lap_length_m, truth.progress, truth.plant.e_y, truth.plant.e_psi,
                    step.body_forward_delta_m, step.body_lateral_delta_m, step.body_yaw_delta_rad,
                    truth.progress + step.delta_s_m, &truth.progress, &truth.plant.e_y, &truth.plant.e_psi,
                    nullptr)) return 4;
            auto next = step.next;
            next.e_y = truth.plant.e_y;
            next.e_psi = truth.plant.e_psi;
            if (recorded) sensors.end_tick(truth.plant, next);
            truth.plant = next;
        }
        physics_ms += ticks;
    }
    const double sum_ms = std::accumulate(solve_ms.begin(), solve_ms.end(), 0.);
    std::cout << json{{"seed", seed}, {"phase_ms", phase}, {"pose_lag_m", lag}, {"duration_ms", due_ms},
        {"startup_iterations", startup_iterations}, {"laps", laps}, {"contact_ms", contact_ms},
        {"first_violation", first_violation}, {"first_rejection", first_rejection},
        {"final_progress", truth.progress}, {"min_margin", min_margin},
        {"requested", requested}, {"attempts", attempts}, {"accepted", published},
        {"converged", converged}, {"rejected", rejected}, {"repeated", repeated}, {"lost", lost},
        {"coalesced", coalesced},
        {"timing_misses", timing_misses}, {"iterations", iteration_sum}, {"solve_total_ms", sum_ms},
        {"solve_ms", percentile_summary(solve_ms)}, {"age_ms", percentile_summary(ages)},
        {"map_innovation_m", percentile_summary(innovations)}, {"trace", std::move(log)},
        {"truth_trace", std::move(truth_log)}}.dump() << '\n';
    return contact_ms >= 0 ? 1 : 0;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::cerr << "usage: mpc_sqp_bench {solve|drive} CASE ... | recorded TRAJECTORY ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    const fs::path dir = argv[2];
    const auto number = [&](int i, double fallback) {
        return argc > i ? std::stod(argv[i]) : fallback;
    };
    if (mode == "solve")
        return solve_case(dir, static_cast<int>(number(3, 4)), number(4, .5), number(5, 0.));
    if ((mode == "drive" || mode == "recorded") && std::getenv("MPC_DISTURBANCE")) {
        Case c;
        const auto profile = json::parse(std::getenv("MPC_DISTURBANCE"));
        json recording = json::object();
        if (profile.contains("packet_trace")) {
            std::ifstream input(profile.at("packet_trace").get<std::string>());
            if (!input) throw std::runtime_error("cannot open packet trace");
            input >> recording;
        }
        if (mode == "recorded") {
            sdu_apex::mpc_util::read_recorded_seed(recording.at("initial"), c);
            std::ifstream input(dir);
            if (!input) throw std::runtime_error("cannot open bench trajectory");
            c.trajectory = f1tenth_mpc::read_mpc_controller_trajectory(input, &c.lap_length_m);
        } else if (!sdu_apex::mpc_util::read_case(dir.string(), &c)) return 3;
        return disturbed_drive(c, static_cast<int>(number(3, 1600)),
            static_cast<int>(number(4, 5)), number(5, 22.),
            static_cast<unsigned>(number(9, 1)), profile, recording);
    }
    if (mode == "drive")
        return drive(dir, static_cast<int>(number(3, 400)), static_cast<int>(number(4, 4)),
                     number(5, 22.), number(6, .5), number(7, 0.), number(8, 0.),
                     static_cast<unsigned>(number(9, 1.)));
    return 2;
}
