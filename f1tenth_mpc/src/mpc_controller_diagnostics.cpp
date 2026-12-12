// Single-source nonlinear SQP diagnostics.  The asynchronous recorder is
// deliberately outside the control deadline.
#include "mpc_controller_node.hpp"
#include "mpc_diagnostic_worker.hpp"
#include <utility>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace f1tenth_mpc {
void MpcControllerNode::publish_cycle_diagnostics(
    const MpcCycleState_t &state,
    const MpcSynchronizedState &synchronized,
    const MpcControlTimePrediction &control_prediction,
    double control_prediction_us,double progress,double source_dt_s,
    const MpcCycleCycleResult_t &result,double solve_us,
    int64_t control_ros_stamp_ns,int64_t candidate_command_stamp_ns,
    int64_t callback_steady_ns,int64_t synchronize_steady_ns)
{
    if(!diagnostics_pub_)return;
    const auto finite_json=[](std::ostringstream &os,double x){
        if(std::isfinite(x))os<<x;else os<<"null";
    };
    const auto &plant=state.plant;
    std::ostringstream json;
    json<<std::setprecision(17)
        <<"{\"status\":\""<<cycle_status_name(result.status)
        <<"\",\"solver\":{"
        <<"\"backend\":\"source_exact_full_step_sqp\"";
    const char *termination="invalid_model";
    switch(result.source_solver_status) {
    case MPC_SOURCE_DEADLINE_EXCEEDED:termination="deadline_exceeded";break;
    case MPC_SOURCE_PRIMAL_INFEASIBLE:termination="primal_infeasible";break;
    case MPC_SOURCE_KKT_NOT_CONVERGED:termination="KKT_not_converged";break;
    case MPC_SOURCE_INVALID_MODEL:break;
    case MPC_SOURCE_FEASIBLE_SOLUTION_AVAILABLE:termination="feasible_solution_available";break;
    }
    json<<",\"termination\":\""<<termination<<'"'
        <<",\"feasible_solution_available\":"<<(result.source_exact_nlp_final_source_feasible?"true":"false")
        <<",\"sqp_iterations_attempted\":"
        <<result.sqp_iterations_attempted
        <<",\"sqp_restarted\":"
        <<result.sqp_restarted
        <<",\"seed_failure\":"
        <<result.sqp_seed_failure
        <<",\"radius_collapsed\":"<<(result.sqp_radius_collapsed?"true":"false")
        <<",\"sqp_iterations_accepted\":"
        <<result.source_exact_nlp_accepted_iterations
        <<",\"source_exact_nlp_source_trials\":"
        <<result.source_exact_nlp_source_trial_evaluations
        <<",\"source_exact_nlp_deadline_exhausted\":"
        <<(result.source_exact_nlp_deadline_exhausted?"true":"false")
        <<",\"source_exact_nlp_initial_source_feasible\":"
        <<(result.source_exact_nlp_initial_source_feasible?"true":"false")
        <<",\"source_exact_nlp_final_source_feasible\":"
        <<(result.source_exact_nlp_final_source_feasible?"true":"false")
        <<",\"source_exact_nlp_kkt_converged\":"
        <<(result.source_exact_nlp_kkt_converged?"true":"false")
        <<",\"source_exact_nlp_original_cost_initial\":";
    finite_json(json,result.source_exact_nlp_initial_source_cost);
    json<<",\"source_exact_nlp_original_cost_final\":";
    finite_json(json,result.source_exact_nlp_final_source_cost);
    json<<",\"source_exact_nlp_original_minimum_corner_margin_m\":";
    finite_json(json,result.source_exact_nlp_final_original_margin_m);
    json<<",\"source_exact_nlp_original_constraint_violation\":";
    finite_json(json,result.source_exact_nlp_final_original_violation);
    json<<",\"desired_clearance_reserve_satisfied\":"
        <<(result.source_exact_nlp_final_reserve_satisfied?"true":"false");
    json<<",\"physical_minimum_corner_clearance_m\":";
    finite_json(json,result.source_exact_nlp_final_physical_margin_m);
    json<<",\"source_iterations\":[";
    for(int i=0;i<result.source_iteration_metrics_count;++i) {
        if(i)json<<',';
        const auto &in=result.source_iteration_metrics[i];
        json<<"{\"iteration\":"<<i
            <<",\"feasible_before\":"<<(in.feasible_before?"true":"false")
            <<",\"accurate\":"<<(in.accurate?"true":"false")
            <<",\"accepted\":"<<(in.accepted?"true":"false")
            <<",\"full_step_evaluated\":"<<(in.trial_evaluated?"true":"false")
            <<",\"rejected_trials\":"<<in.rejected_trials
            <<",\"radius_active\":"<<(in.radius_active?"true":"false")
            <<",\"qp_iterations\":"<<in.qp_iterations
            <<",\"qp_rounds\":"<<in.qp_rounds
            <<",\"newly_activated_grip_wheels\":"<<in.newly_activated_grip_wheels;
        const auto field=[&](const char *name,double value) {
            json<<",\""<<name<<"\":";finite_json(json,value);
        };
        field("radius",in.radius);
        field("linearization_ms",in.linearization_ms);
        field("qp_ms",in.qp_ms);
        field("rollout_ms",in.rollout_ms);
        field("total_ms",in.total_ms);
        field("cost_before",in.cost_before);
        field("cost_after",in.cost_after);
        // Predicted and achieved reductions are in the iteration's own merit
        // (racing cost plus the configured L1 penalty during restoration).
        field("predicted_cost_change",-in.predicted_reduction);
        field("full_step_cost",in.trial_evaluated?in.cost_trial:NAN);
        field("full_step_cost_prediction_error",in.trial_evaluated?
            in.predicted_reduction*(1.-in.actual_over_predicted):NAN);
        field("actual_over_predicted",in.trial_evaluated?in.actual_over_predicted:NAN);
        field("grip_cost_before",in.grip_cost_before);
        field("grip_cost_trial",in.trial_evaluated?in.grip_cost_trial:NAN);
        json<<'}';
    }
    json<<']';
    const char *validation = "ok";
    switch (result.nonlinear_rollout_status) {
    case MPC_CYCLE_ROLLOUT_OK: break;
    case MPC_CYCLE_ROLLOUT_INVALID_INPUT: validation = "invalid_input"; break;
    case MPC_CYCLE_ROLLOUT_INVALID_MODEL: validation = "invalid_model"; break;
    case MPC_CYCLE_ROLLOUT_COMMAND_LIMIT: validation = "command_limit"; break;
    case MPC_CYCLE_ROLLOUT_STATE_LIMIT: validation = "state_limit"; break;
    case MPC_CYCLE_ROLLOUT_CORRIDOR: validation = "corridor"; break;
    }
    json << "},\"nonlinear_failure_reason\":\"" << validation
         << "\",\"nonlinear_failure_stage\":" << result.nonlinear_failure_stage;
    json<<",\"source_stamp_ns\":"<<synchronized.source_stamp_ns
        <<",\"odom_source_stamp_ns\":"<<synchronized.odom_source_stamp_ns
        <<",\"map_pose_source_stamp_ns\":"
        <<synchronized.map_pose_source_stamp_ns
        <<",\"control_ros_stamp_ns\":"<<control_ros_stamp_ns
        <<",\"candidate_command_stamp_ns\":"
        <<candidate_command_stamp_ns
        <<",\"issued_command_stamp_ns\":"
        <<(command_published_this_cycle_?
               last_published_command_stamp_ns_:0)
        <<",\"command_published\":"
        <<(command_published_this_cycle_?"true":"false")
        <<",\"consecutive_no_publication_cycles\":"<<consecutive_no_publication_cycles_
        <<",\"maximum_no_publication_cycles\":"<<maximum_no_publication_cycles_
        <<",\"same_stage_epoch_revisions\":"<<same_stage_epoch_revisions_
        <<",\"last_issued_command_age_ms\":";
    finite_json(json,last_published_command_stamp_ns_>0?
        std::max(0.,double(control_ros_stamp_ns-last_published_command_stamp_ns_)*1.e-6):NAN);
    json<<",\"bridge_request_unchanged_command_age_ms\":";
    finite_json(json,bridge_request_unchanged_command_age_ms_);
    json
        <<",\"source_dt_s\":";
    finite_json(json,source_dt_s);
    json<<",\"progress_m\":";
    finite_json(json,progress);
    json<<",\"state\":[";
    const double state_values[]={
        plant.e_y,plant.e_psi,plant.u,plant.v,plant.r,
        plant.delayed_steering_command_1,plant.delayed_steering_command_2,
        plant.actual_steering_angle,
        plant.delayed_throttle_command_1,plant.delayed_throttle_command_2};
    for(size_t k=0;k<std::size(state_values);++k) {
        if(k)json<<',';
        finite_json(json,state_values[k]);
    }
    json<<"],\"plant_state_flags\":["<<plant.source_plant_initialized<<','
        <<plant.source_suspension_history_initialized<<','<<plant.source_imu_state_initialized
        <<"],\"plant_internal_state\":[";
    for(int k=0;k<MPC_PLANT_INTERNAL_STATE_COUNT;++k){
        if(k)json<<',';
        finite_json(json,plant.source_plant_internal_state[k]);
    }
    json<<"],\"first_action\":[";
    finite_json(json,result.published_steering_command);
    json<<',';
    finite_json(json,result.published_throttle);
    json<<"],\"nominal_first_action\":[";
    finite_json(json,result.nominal_first_control.steering_target_rad);
    json<<',';
    finite_json(json,result.nominal_first_control.throttle_command);
    json<<"],\"nominal_controls\":[";
    for(int k=0;k<result.nominal_control_count;++k){
        if(k)json<<',';
        json<<'[';
        finite_json(json,result.nominal_controls[k].steering_target_rad);
        json<<',';
        finite_json(json,result.nominal_controls[k].throttle_command);
        json<<']';
    }
    json<<"],\"candidate_controls\":[";
    for(int k=0;k<result.candidate_control_count;++k){
        if(k)json<<',';
        json<<'[';
        finite_json(json,result.candidate_controls[k].steering_target_rad);
        json<<',';
        finite_json(json,result.candidate_controls[k].throttle_command);
        json<<']';
    }
    json<<"],\"source_optimized_controls\":[";
    for(int k=0;k<result.source_optimized_control_count;++k) {
        if(k)json<<',';
        json<<'[';finite_json(json,result.source_optimized_controls[k].steering_target_rad);
        json<<',';finite_json(json,result.source_optimized_controls[k].throttle_command);json<<']';
    }
    json<<']';
    if(cycle_config_.capture_source_benchmark) {
        // Same-build POD capture retains every frozen reference/weight and
        // constraint setting bit exactly. Pointer callbacks cannot be replayed.
        const auto model=cycle_config_.model;
        const auto hex=[&](const void *object,size_t size) {
            constexpr char digits[]="0123456789abcdef";
            const auto *bytes=static_cast<const unsigned char *>(object);
            json<<'"';
            for(size_t i=0;i<size;++i)json<<digits[bytes[i]>>4]<<digits[bytes[i]&15];
            json<<'"';
        };
        json<<",\"frozen_source_problem\":{\"schema\":\"source-pod/v4\",\"model_size\":"<<sizeof(model)
            <<",\"objective_size\":"<<sizeof(result.comparison_objective)
            <<",\"model_pod_hex\":";
        hex(&model,sizeof(model));
        json<<",\"objective_pod_hex\":";
        hex(&result.comparison_objective,sizeof(result.comparison_objective));
        json<<'}';
    }
    json<<",\"control_time_prediction\":{"
        <<"\"mode\":\"unity_plant\",\"age_s\":";
    finite_json(json,control_prediction.age_s);
    json<<",\"elapsed_us\":";
    finite_json(json,control_prediction_us);
    json<<",\"plant_source_stamp_ns\":"
        <<control_prediction.plant_source_stamp_ns
        <<",\"plant_state_propagated\":"
        <<(control_prediction.plant_state_valid?"true":"false")
        <<"},\"host_timing_ns\":{"
        <<"\"callback\":"<<callback_steady_ns
        <<",\"synchronize\":"<<synchronize_steady_ns<<"}"
        <<",\"solve_us\":";
    finite_json(json,solve_us);
    json<<",\"nominal_build_us\":";
    finite_json(json,result.nominal_build_us);
    json<<",\"sqp_us\":";
    finite_json(json,result.total_solve_us);
    json<<",\"validation_us\":";
    finite_json(json,result.validation_us);
    json<<",\"end_to_end_control_ms\":";
    finite_json(json,
        std::max(0.,double(steady_time_ns()-callback_steady_ns)*1.e-6));
    json<<",\"publication_gate_elapsed_ms\":";
    finite_json(json,last_publication_gate_elapsed_ms_);
    json<<",\"end_to_end_cycle_budget_ms\":";
    finite_json(json,end_to_end_cycle_budget_ms_);
    json<<",\"reference\":{\"speed_reference_mps\":";
    MpcTrajectorySample_t sample{};
    if(mpc_trajectory_sample(
        trajectory_.data(),trajectory_.size(),track_length_m_,progress,
        &sample))finite_json(json,sample.speed);
    else json<<"null";
    json<<"},\"reason\":\""
        <<(result.status==MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE?
          "source_publishable":"source_sqp_unqualified")
        <<"\"}";
    enqueue_diagnostic_stream(std::move(json));
}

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
