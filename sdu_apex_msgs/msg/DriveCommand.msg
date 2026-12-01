std_msgs/Header header
# Physical front-wheel center steering target in radians.
float64 steering_angle_rad
# Forward motor throttle as sent to the simulator, bounded to [0, 1]. Zero is
# the simulator's active brake branch; it is not a neutral/coast command.
float64 throttle_normalized
# Request epoch for the first stage of an MPC plan, in ROS time nanoseconds.
# Zero identifies a single command with a two-request-period lease.
int64 plan_start_ns
# Successive 25 ms stages after the command above.
float64[<=79] steering_tail_rad
float64[<=79] throttle_tail_normalized
