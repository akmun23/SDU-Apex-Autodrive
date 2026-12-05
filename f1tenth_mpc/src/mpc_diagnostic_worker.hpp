#pragma once

// A newer pending frame replaces an older one. Serialization and publish run
// on the worker so they stay outside the control cycle.
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <variant>

namespace f1tenth_mpc {

inline int64_t steady_time_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class DiagnosticPublisherWorker
{
public:
    using Frame = std::variant<std::string, std::ostringstream>;

    explicit DiagnosticPublisherWorker(
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher);
    ~DiagnosticPublisherWorker();

    void enqueue(Frame frame);

private:
    void run();

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::optional<Frame> pending_;
    bool stopping_{};
    std::thread worker_;
};

} // namespace f1tenth_mpc
