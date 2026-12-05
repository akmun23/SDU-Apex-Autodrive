#include "mpc_diagnostic_worker.hpp"

#include <utility>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace f1tenth_mpc {

DiagnosticPublisherWorker::DiagnosticPublisherWorker(
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher)
    : publisher_(std::move(publisher)), worker_([this] { run(); })
{
}

DiagnosticPublisherWorker::~DiagnosticPublisherWorker()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    condition_.notify_one();
    worker_.join();
}

void DiagnosticPublisherWorker::enqueue(Frame frame)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) return;
        pending_.emplace(std::move(frame));
    }
    condition_.notify_one();
}

void DiagnosticPublisherWorker::run()
{
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 5);
#endif
    for (;;) {
        std::optional<Frame> frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this] { return stopping_ || pending_; });
            if (!pending_) return;
            frame.swap(pending_);
        }

        try {
            std_msgs::msg::String message;
            if (auto *text = std::get_if<std::string>(&*frame)) {
                message.data = std::move(*text);
            } else {
                message.data = std::move(std::get<std::ostringstream>(*frame)).str();
            }
            publisher_->publish(message);
        } catch (...) {
            // Drop this telemetry frame and continue serving later updates.
        }
    }
}

} // namespace f1tenth_mpc
