#include "common/lidar_processor.hpp"


namespace f1tenth_control {

LidarProcessor::LidarProcessor(const LidarProcessorConfig& config)
    : config_(config) {}

void LidarProcessor::setConfig(const LidarProcessorConfig& config) {
    config_ = config;
}

ProcessedScan LidarProcessor::processScan(
    const std::vector<float>& ranges,
    double angle_min,
    double angle_increment
) {
    ProcessedScan scan;
    scan.angle_increment = angle_increment;
    
    const size_t n = ranges.size();
    scan.filtered_ranges.resize(n);
    scan.angles.resize(n);
    scan.valid.resize(n);
    
    for (size_t i = 0; i < n; ++i) {
        double angle = angle_min + i * angle_increment;
        double range = static_cast<double>(ranges[i]);
        
        bool in_range = (angle >= config_.angle_min && angle <= config_.angle_max);
        
        // Returns above range_max remain valid and are clipped below.
        bool valid_range = std::isfinite(range) && range >= config_.range_min;
        
        scan.filtered_ranges[i] = range;
        scan.angles[i] = angle;
        scan.valid[i] = (in_range && valid_range);
    }
    
    if (config_.apply_median_filter && config_.median_window_size > 1) {
        applyMedianFilter(scan.filtered_ranges);
    }
    
    validateRanges(scan);
    
    return scan;
}

void LidarProcessor::applyMedianFilter(std::vector<double>& ranges) {
    ranges = math::medianFilter(ranges, config_.median_window_size);
}

void LidarProcessor::validateRanges(ProcessedScan& scan) {
    for (size_t i = 0; i < scan.filtered_ranges.size(); ++i) {
        double& range = scan.filtered_ranges[i];
        
        if (!std::isfinite(range) || range < config_.range_min) {
            range = config_.range_min;
            scan.valid[i] = false;
        } else if (range > config_.range_max) {
            // Treat out-of-range returns as obstacles at range_max.
            range = config_.range_max;
        }
    }
}

}  // namespace f1tenth_control
