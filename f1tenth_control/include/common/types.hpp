#ifndef F1TENTH_CONTROL_TYPES_HPP_
#define F1TENTH_CONTROL_TYPES_HPP_

/** Shared geometry and scan data; angles are radians and positions are metres. */

#include <vector>
#include <cstddef>

namespace f1tenth_control {


struct DriveCommand {
    double speed{0.0};          // Target speed (m/s)
    double steering_angle{0.0}; // Target steering angle (rad)

    DriveCommand() = default;
    
    DriveCommand(double speed_, double angle_) : speed(speed_), steering_angle(angle_) {}
};


struct ProcessedScan {
    std::vector<double> filtered_ranges;
    std::vector<double> angles;
    std::vector<bool> valid;
    std::vector<bool> disparity_blocked;    // Shadow of a closer obstacle.

    double angle_increment{0.0};
};


namespace constants {
    constexpr double PI = 3.14159265358979323846;
}

}  // namespace f1tenth_control

#endif  // F1TENTH_CONTROL_TYPES_HPP_
