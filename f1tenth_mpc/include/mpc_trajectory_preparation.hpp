#ifndef MPC_TRAJECTORY_PREPARATION_HPP
#define MPC_TRAJECTORY_PREPARATION_HPP

#include "mpc_reference.h"

#include <algorithm>
#include <cmath>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace f1tenth_mpc {

// Startup/offline I/O only. Share the exact schema between production and
// solver replay: silently dropping the source reference changes the problem
// being benchmarked, even when the same CSV filename is supplied.
inline std::vector<MpcTrajectorySample_t> read_mpc_trajectory(
    std::istream &input, double *lap_length)
{
    std::vector<MpcTrajectorySample_t> points;
    std::string line;
    bool witness = false;
    std::size_t number = 0;
    while (std::getline(input, line)) {
        ++number;
        const auto start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos) continue;
        line.erase(0, start);
        const auto end = line.find_last_not_of(" \t\r");
        line.erase(end+1);
        if (line == "# sdu_apex_source_witness/v1") {
            if (!points.empty())
                throw std::runtime_error("source schema after trajectory data");
            witness = true;
            continue;
        }
        if (line.front() == '#') continue;
        std::vector<double> row;
        std::stringstream fields(line);
        std::string field;
        bool valid = line.back() != ',';
        while (valid && std::getline(fields, field, ',')) {
            try {
                std::size_t consumed = 0;
                const double value = std::stod(field, &consumed);
                valid = std::isfinite(value) &&
                    field.find_first_not_of(" \t\r", consumed) == std::string::npos;
                row.push_back(value);
            } catch (const std::exception &) {
                valid = false;
            }
        }
        if (!valid || row.size() != (witness ? 15u : 9u))
            throw std::runtime_error("invalid trajectory row " +
                std::to_string(number) + ": require 9 columns or schema-marked 15 columns");
        MpcTrajectorySample_t point{};
        point.s=row[0]; point.x=row[1]; point.y=row[2];
        point.heading=row[3]; point.curvature=row[4]; point.speed=row[5];
        point.acceleration=row[6]; point.left_bound=row[7]; point.right_bound=row[8];
        if (witness) {
            point.source_witness_valid=1;
            point.source_heading_error=row[9]; point.source_v_rear=row[10];
            point.source_yaw_rate=row[11]; point.source_physical_steering=row[12];
            point.source_steering_target=row[13]; point.source_throttle=row[14];
        }
        points.push_back(point);
    }
    if (input.bad()) throw std::runtime_error("trajectory read failure");
    std::size_t count = points.size();
    if (!mpc_trajectory_prepare(points.data(), &count, lap_length))
        throw std::runtime_error("trajectory validation failed");
    points.resize(count);
    return points;
}

// Production controller contract: accept a 15-column optimizer file only
// as geometry. Offline IPOPT commands, yaw/side-slip, actual steering
// and the open-loop physics witness are excluded from controller inputs.
// The physical predictor uses the measured car state and its own source plant.
inline std::vector<MpcTrajectorySample_t> read_mpc_controller_trajectory(
    std::istream &input, double *lap_length)
{
    auto points=read_mpc_trajectory(input,lap_length);
    for(auto &p:points) {
        p.source_witness_valid=0;
        p.source_heading_error=0.;
        p.source_v_rear=0.;
        p.source_yaw_rate=0.;
        p.source_physical_steering=0.;
        p.source_steering_target=0.;
        p.source_throttle=0.;
    }
    return points;
}

struct SpeedEnvelopeSummary {
    std::size_t reduced_points{};
    double minimum_speed_mps{};
    double maximum_speed_mps{};
    bool witness_invalidated{};
};

// Apply a distance-domain speed envelope once at track load, outside the
// control callback.
// The lateral-acceleration envelope limits speed as sqrt(ay/|curvature|).
// A backward pass bounds braking, v(s)^2 <= v(s+ds)^2 + 2*deceleration*ds, and
// a forward pass bounds acceleration, v(s+ds)^2 <= v(s)^2 + 2*acceleration*ds.
// Braking preview alone leaves unbounded acceleration where a curvature cap
// releases on a corner exit.
// Every plan still requires nonlinear source-plant and collision validation.
// A source witness (actuator/motion state) certifies its specific timing;
// modifying that timing invalidates the entire witness, not just one sample.
inline SpeedEnvelopeSummary apply_curvature_speed_envelope(
    std::vector<MpcTrajectorySample_t> &samples, double lap_length_m,
    double lateral_acceleration_mps2, double deceleration_mps2,
    double acceleration_mps2)
{
    if (samples.size()<3 || !std::isfinite(lap_length_m) || lap_length_m<=0 ||
        !std::isfinite(lateral_acceleration_mps2) || lateral_acceleration_mps2<=0 ||
        !std::isfinite(deceleration_mps2) || deceleration_mps2<=0 ||
        !std::isfinite(acceleration_mps2) || acceleration_mps2<=0)
        throw std::invalid_argument("invalid curvature speed envelope input");
    std::vector<double> original(samples.size());
    for (std::size_t i=0;i<samples.size();++i) {
        const auto &p=samples[i];
        if (!std::isfinite(p.s) || !std::isfinite(p.curvature) ||
            !std::isfinite(p.speed) || p.speed<=0 ||
            (i && p.s<=samples[i-1].s))
            throw std::invalid_argument("invalid trajectory speed or stations");
        original[i]=p.speed;
    }
    const double seam = lap_length_m - (samples.back().s-samples.front().s);
    if (!(seam>0)) throw std::invalid_argument("non-positive closed-loop seam");
    for (auto &point:samples)
        point.speed=std::min(point.speed,
            std::sqrt(lateral_acceleration_mps2/
                std::max(1e-5,std::abs(point.curvature))));
    // Two backwards passes resolve the cyclic last->first dependence. The
    // first pass propagates through the linear array; the second propagates
    // the wrap constraint through the whole lap.
    for (int pass=0;pass<2;++pass)
        for (std::size_t backwards=samples.size();backwards>0;--backwards) {
            const std::size_t i=backwards-1;
            const std::size_t j=(i+1)%samples.size();
            const double ds=j ? samples[j].s-samples[i].s : seam;
            if (!(ds>0)) throw std::invalid_argument("bad segment distance");
            const double safe=std::sqrt(samples[j].speed*samples[j].speed+
                2*deceleration_mps2*ds);
            samples[i].speed=std::min(samples[i].speed,safe);
        }
    // Two forward passes propagate the periodic seam, as above. Lowering a
    // forward endpoint preserves the already established backward bounds.
    for (int pass=0;pass<2;++pass)
        for (std::size_t i=0;i<samples.size();++i) {
            const std::size_t j=(i+1)%samples.size();
            const double ds=j ? samples[j].s-samples[i].s : seam;
            const double safe=std::sqrt(samples[i].speed*samples[i].speed+
                2*acceleration_mps2*ds);
            samples[j].speed=std::min(samples[j].speed,safe);
        }
    SpeedEnvelopeSummary out{};
    out.minimum_speed_mps=samples.front().speed;
    out.maximum_speed_mps=samples.front().speed;
    for (std::size_t i=0;i<samples.size();++i) {
        auto &point=samples[i];
        if (point.speed < original[i]-1e-6) ++out.reduced_points;
        out.minimum_speed_mps=std::min(out.minimum_speed_mps,point.speed);
        out.maximum_speed_mps=std::max(out.maximum_speed_mps,point.speed);
    }
    if (out.reduced_points) {
        for (auto &point:samples) point.source_witness_valid=0;
        out.witness_invalidated=true;
    }
    return out;
}

}  // namespace f1tenth_mpc
#endif
