std_msgs/Header header
uint32 state_schema_version
# PhysX sticky-tire timers are hidden causal plant state.
# Unity WheelCollider's private native handling is not exposed by this source.
# 1 = propagated by the source-derived local PhysX plant in odometry; this is
# an estimate, not Unity ground truth or an independently observed state.
uint8 state_origin
# Bit order: longitudinal u, COM lateral v, yaw rate, wheel omega FL/FR/RL/RR,
# body height/rate, roll/rate, pitch/rate, physical steering, then suspension
# jounce FL/FR/RL/RR. Set bits are sensor-corrected at this epoch; unset bits
# remain source-model estimates.
uint32 sensor_corrected_state_mask
bool suspension_history_initialized
float64[4] low_forward_speed_time_s
float64[4] low_side_speed_time_s
# Body-motion channels at this exact odometry epoch, referenced at the rear axle.
float64 longitudinal_velocity_mps
float64 lateral_velocity_rear_axle_mps
float64 yaw_rate_radps
# Latest normalized throttle observed by odometry at this epoch.
float64 throttle_command_normalized
# Two command samples retained by the odometry queue. Slot 1 is the preceding
# sample; slot 2 is the newest request-associated command used for the next
# modeled packet interval. This is a host-side association, not Unity's hidden
# per-FixedUpdate command history.
float64 delayed_steering_command_1_normalized
float64 delayed_steering_command_2_normalized
float64 delayed_throttle_command_1_normalized
float64 delayed_throttle_command_2_normalized
# Complete causal plant state at this epoch. Wheel order is FL, FR, RL, RR.
float64[4] wheel_omega_radps
float64 body_height_m
# Unity Rigidbody world-Y velocity; not body-frame heave velocity.
float64 body_height_rate_mps
float64 roll_rad
float64 roll_rate_radps
float64 pitch_rad
float64 pitch_rate_radps
float64 physical_steering_rad
float64[4] suspension_jounce_m
