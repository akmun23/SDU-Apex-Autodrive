#pragma once
// A frozen controller problem: everything one mpc_cycle_solve call needs.
// Written by mpc_export_case from a live diagnostics record and read by the
// benchmark. The file is a same-build POD dump (sizes are checked on read);
// regenerate cases after any change to the MPC data structures.
#include "mpc_cycle.h"

#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sdu_apex::mpc_util {

struct Case {
    std::int64_t command_epoch_ns{};
    double progress_m{};
    double lap_length_m{};
    float prediction_dt{};
    MpcCycleState_t initial_state{};
    MpcSolverConfiguration_t model{};
    MpcCycleObjectiveSchedule_t objective{};
    MpcModelControl_t controls[PREDICTION_HORIZON]{};
    std::vector<MpcTrajectorySample_t> trajectory;
};

static_assert(std::is_trivially_copyable<MpcCycleState_t>::value &&
              std::is_trivially_copyable<MpcSolverConfiguration_t>::value &&
              std::is_trivially_copyable<MpcCycleObjectiveSchedule_t>::value &&
              std::is_trivially_copyable<MpcTrajectorySample_t>::value,
              "cases are POD dumps");

inline void read_recorded_seed(const nlohmann::json &live, Case &c)
{
    const auto &state = live.at("state"), &internal = live.at("plant_internal_state");
    if (state.size() != 10 || internal.size() != MPC_PLANT_INTERNAL_STATE_COUNT)
        throw std::runtime_error("record lacks the plant state channels");
    auto &s = c.initial_state.plant;
    s.e_y = state[0].get<float>(); s.e_psi = state[1].get<float>();
    s.u = state[2].get<float>(); s.v = state[3].get<float>(); s.r = state[4].get<float>();
    s.delayed_steering_command_1 = state[5].get<float>();
    s.delayed_steering_command_2 = state[6].get<float>();
    s.actual_steering_angle = state[7].get<float>();
    s.delayed_throttle_command_1 = state[8].get<float>();
    s.delayed_throttle_command_2 = state[9].get<float>();
    for (size_t i = 0; i < MPC_PLANT_INTERNAL_STATE_COUNT; ++i)
        s.source_plant_internal_state[i] = internal[i].get<double>();
    const auto &f = live.at("plant_state_flags");
    s.source_plant_initialized = f.at(0).get<int>();
    s.source_suspension_history_initialized = f.at(1).get<int>();
    s.source_imu_state_initialized = f.at(2).get<int>();
    c.progress_m = live.at("progress_m").get<double>();
    c.command_epoch_ns = live.at("candidate_command_stamp_ns").get<std::int64_t>();
    c.prediction_dt = PREDICTION_DT_SECONDS;
    const auto &nominal = live.at("nominal_controls");
    for (int k = 0; k < PREDICTION_HORIZON; ++k) {
        c.controls[k].steering_target_rad = nominal.at(k).at(0).get<float>();
        c.controls[k].throttle_command = nominal.at(k).at(1).get<float>();
    }
}

inline constexpr char kCaseMagic[8] = {'M', 'P', 'C', 'C', 'A', 'S', 'E', '6'};

inline bool write_case(const std::string &path, const Case &c)
{
    if (c.trajectory.size() < 3) return false;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const std::uint32_t sizes[5] = {sizeof(MpcCycleState_t), sizeof(MpcSolverConfiguration_t),
                                    sizeof(MpcCycleObjectiveSchedule_t),
                                    sizeof(MpcTrajectorySample_t),
                                    static_cast<std::uint32_t>(c.trajectory.size())};
    out.write(kCaseMagic, sizeof(kCaseMagic));
    out.write(reinterpret_cast<const char *>(sizes), sizeof(sizes));
    const auto put = [&](const auto &v) {
        out.write(reinterpret_cast<const char *>(&v), sizeof(v));
    };
    put(c.command_epoch_ns); put(c.progress_m); put(c.lap_length_m);
    put(c.prediction_dt); put(c.initial_state); put(c.model); put(c.objective);
    put(c.controls);
    out.write(reinterpret_cast<const char *>(c.trajectory.data()),
              static_cast<std::streamsize>(c.trajectory.size() * sizeof(MpcTrajectorySample_t)));
    return out.good();
}

inline bool read_case(const std::string &path, Case *c)
{
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    std::uint32_t sizes[5];
    if (!in.read(magic, sizeof(magic)) || !in.read(reinterpret_cast<char *>(sizes), sizeof(sizes)) ||
        std::string(magic, 8) != std::string(kCaseMagic, 8) ||
        sizes[0] != sizeof(MpcCycleState_t) || sizes[1] != sizeof(MpcSolverConfiguration_t) ||
        sizes[2] != sizeof(MpcCycleObjectiveSchedule_t) || sizes[3] != sizeof(MpcTrajectorySample_t) ||
        sizes[4] < 3 || sizes[4] > 1000000)
        return false;
    const auto get = [&](auto &v) { in.read(reinterpret_cast<char *>(&v), sizeof(v)); };
    get(c->command_epoch_ns); get(c->progress_m); get(c->lap_length_m);
    get(c->prediction_dt); get(c->initial_state); get(c->model); get(c->objective);
    get(c->controls);
    c->trajectory.resize(sizes[4]);
    in.read(reinterpret_cast<char *>(c->trajectory.data()),
            static_cast<std::streamsize>(sizes[4] * sizeof(MpcTrajectorySample_t)));
    return in.good();
}
} // namespace sdu_apex::mpc_util
