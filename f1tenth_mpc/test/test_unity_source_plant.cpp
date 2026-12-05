#include "unity_source_plant.hpp"
#include "unity_source_plant_c.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace {

f1tenth_mpc::UnitySourcePlantState state_at_speed(double speed_mps)
{
  f1tenth_mpc::UnitySourcePlantState state;
  state.u_mps = speed_mps;
  // Keep the production state default: it is the active Unity actor height.
  // WheelCollider's native target-position shift is applied by the plant.
  for (double &omega : state.wheel_omega_radps)
    omega = speed_mps / 0.059;
  return state;
}

}  // namespace

TEST(UnitySourcePlant, UsesExactPracticePlayerWheelSubstepSchedule)
{
  // The exact-build native initialization is setSubStepCount(5.0f, 5, 1);
  // PhysX uses the one-substep branch at equality.
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(0.0), 5U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(4.999), 5U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(-4.999), 5U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(5.0), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(-5.0), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(5.001), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(-5.001), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(12.0), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(128.0), 1U);
  EXPECT_EQ(f1tenth_mpc::unity_source_wheel_substep_count(-128.0), 1U);
}

TEST(UnitySourcePlant, MinimalStepsMatchFullStateAndMultiStepDiagnostics)
{
  const auto initial = state_at_speed(4.2);
  const f1tenth_mpc::UnitySourcePlantInput input{0.18, 0.35};
  f1tenth_mpc::UnitySourcePlantOutput full_step{}, minimal_step{};
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step_1ms(
      initial, input, &full_step));
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step_1ms_minimal(
      initial, input, &minimal_step));

  const auto expect_same_state = [](const auto &a, const auto &b) {
    EXPECT_DOUBLE_EQ(a.u_mps, b.u_mps);
    EXPECT_DOUBLE_EQ(a.v_mps, b.v_mps);
    EXPECT_DOUBLE_EQ(a.yaw_rate_radps, b.yaw_rate_radps);
    EXPECT_DOUBLE_EQ(a.body_height_m, b.body_height_m);
    EXPECT_DOUBLE_EQ(a.body_height_rate_mps, b.body_height_rate_mps);
    EXPECT_DOUBLE_EQ(a.roll_rad, b.roll_rad);
    EXPECT_DOUBLE_EQ(a.roll_rate_radps, b.roll_rate_radps);
    EXPECT_DOUBLE_EQ(a.pitch_rad, b.pitch_rad);
    EXPECT_DOUBLE_EQ(a.pitch_rate_radps, b.pitch_rate_radps);
    EXPECT_DOUBLE_EQ(a.physical_steering_rad, b.physical_steering_rad);
    EXPECT_EQ(a.suspension_history_initialized,
              b.suspension_history_initialized);
    for (std::size_t wheel = 0; wheel < 4; ++wheel) {
      EXPECT_DOUBLE_EQ(a.wheel_omega_radps[wheel],
                       b.wheel_omega_radps[wheel]);
      EXPECT_DOUBLE_EQ(a.wheel_rotation_angle_rad[wheel],
                       b.wheel_rotation_angle_rad[wheel]);
      EXPECT_DOUBLE_EQ(a.suspension_jounce_m[wheel],
                       b.suspension_jounce_m[wheel]);
      EXPECT_DOUBLE_EQ(a.low_forward_speed_time_s[wheel],
                       b.low_forward_speed_time_s[wheel]);
      EXPECT_DOUBLE_EQ(a.low_side_speed_time_s[wheel],
                       b.low_side_speed_time_s[wheel]);
    }
  };
  expect_same_state(full_step.state, minimal_step.state);
  EXPECT_EQ(full_step.maximum_positive_longitudinal_slip,
            minimal_step.maximum_positive_longitudinal_slip);
  EXPECT_EQ(full_step.maximum_grip_loss,
            minimal_step.maximum_grip_loss);

  f1tenth_mpc::UnitySourcePlantOutput batched{}, explicit_output{};
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step(
      initial, input, 0.025, &batched));
  auto explicit_state = initial;
  std::array<double, 4> maximum_slip{}, maximum_excess{};
  for (int tick = 0; tick < 25; ++tick) {
    ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step_1ms(
        explicit_state, input, &explicit_output));
    for (std::size_t wheel = 0; wheel < 4; ++wheel) {
      maximum_slip[wheel] = std::max(maximum_slip[wheel],
          explicit_output.maximum_positive_longitudinal_slip[wheel]);
      maximum_excess[wheel] = std::max(maximum_excess[wheel],
          explicit_output.maximum_grip_loss[wheel]);
    }
    explicit_state = explicit_output.state;
  }
  expect_same_state(explicit_state, batched.state);
  EXPECT_EQ(maximum_slip, batched.maximum_positive_longitudinal_slip);
  EXPECT_EQ(maximum_excess, batched.maximum_grip_loss);
  EXPECT_EQ(explicit_output.longitudinal_slip, batched.longitudinal_slip);
  EXPECT_EQ(explicit_output.lateral_slip, batched.lateral_slip);
  EXPECT_DOUBLE_EQ(explicit_output.longitudinal_acceleration_mps2,
                   batched.longitudinal_acceleration_mps2);
  EXPECT_DOUBLE_EQ(explicit_output.lateral_acceleration_mps2,
                   batched.lateral_acceleration_mps2);
  EXPECT_DOUBLE_EQ(explicit_output.yaw_acceleration_radps2,
                   batched.yaw_acceleration_radps2);
}

TEST(UnitySourcePlant, ForwardSensitivitiesMatchSmoothBranchDifferences)
{
  auto state = state_at_speed(6.2);
  state.v_mps = 0.14;
  state.yaw_rate_radps = 0.72;
  state.physical_steering_rad = 0.24;
  state.suspension_history_initialized = true;
  for (std::size_t wheel = 0; wheel < 4; ++wheel) {
    state.wheel_omega_radps[wheel] =
        (state.u_mps + (wheel >= 2 ? 0.12 : 0.0)) / 0.059;
    state.suspension_jounce_m[wheel] = 0.0;
  }
  // Keep the target far enough away that the per-1ms steering slew does not
  // land exactly on its clamp in the last integration sample.
  const f1tenth_mpc::UnitySourcePlantInput input{0.50, 0.42};
  constexpr double dt = 0.025;
  constexpr double epsilon[] = {1.0e-3, 1.0e-3, 1.0e-2, 1.0e-4};
  f1tenth_mpc::UnitySourcePlantSensitivitySeeds seeds{};
  seeds.state[UNITY_SOURCE_U][0] = 1.0;
  seeds.state[UNITY_SOURCE_YAW_RATE][1] = 1.0;
  seeds.state[UNITY_SOURCE_WHEEL_OMEGA_RL][2] = 1.0;
  seeds.state[UNITY_SOURCE_PHYSICAL_STEERING][3] = 1.0;
  f1tenth_mpc::UnitySourcePlantSensitivity sensitivity{};
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step_with_sensitivities(
      state, input, dt, seeds, &sensitivity));

  for (std::size_t direction = 0; direction < 4; ++direction) {
    auto plus_state = state;
    auto minus_state = state;
    switch (direction) {
      case 0:
        plus_state.u_mps += epsilon[direction];
        minus_state.u_mps -= epsilon[direction];
        break;
      case 1:
        plus_state.yaw_rate_radps += epsilon[direction];
        minus_state.yaw_rate_radps -= epsilon[direction];
        break;
      case 2:
        plus_state.wheel_omega_radps[2] += epsilon[direction];
        minus_state.wheel_omega_radps[2] -= epsilon[direction];
        break;
      case 3:
        plus_state.physical_steering_rad += epsilon[direction];
        minus_state.physical_steering_rad -= epsilon[direction];
        break;
    }
    f1tenth_mpc::UnitySourcePlantOutput plus{}, minus{};
    ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step(
        plus_state, input, dt, &plus));
    ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step(
        minus_state, input, dt, &minus));
    const double denominator = 2.0 * epsilon[direction];
    const auto check = [&](std::size_t output_index,
                           double plus_value, double minus_value) {
      const double finite_difference = (plus_value - minus_value) / denominator;
      EXPECT_NEAR(sensitivity.state[output_index][direction],
                  finite_difference,
                  2.0e-4 + 2.0e-3 * std::abs(finite_difference))
          << "direction=" << direction << " output=" << output_index;
    };
    check(UNITY_SOURCE_U, plus.state.u_mps, minus.state.u_mps);
    check(UNITY_SOURCE_V, plus.state.v_mps, minus.state.v_mps);
    check(UNITY_SOURCE_YAW_RATE,
          plus.state.yaw_rate_radps, minus.state.yaw_rate_radps);
    check(UNITY_SOURCE_WHEEL_OMEGA_RL,
          plus.state.wheel_omega_radps[2], minus.state.wheel_omega_radps[2]);
    const double d_forward =
        (plus.integrated_body_forward_displacement_m -
         minus.integrated_body_forward_displacement_m) / denominator;
    const double d_lateral =
        (plus.integrated_body_lateral_displacement_m -
         minus.integrated_body_lateral_displacement_m) / denominator;
    const double d_yaw = (plus.integrated_yaw_delta_rad -
                          minus.integrated_yaw_delta_rad) / denominator;
    EXPECT_NEAR(sensitivity.body_forward_displacement[direction], d_forward,
                2.0e-5 + 2.0e-3 * std::abs(d_forward));
    EXPECT_NEAR(sensitivity.body_lateral_displacement[direction], d_lateral,
                2.0e-5 + 2.0e-3 * std::abs(d_lateral));
    EXPECT_NEAR(sensitivity.yaw_delta[direction], d_yaw,
                2.0e-5 + 2.0e-3 * std::abs(d_yaw));
    for (std::size_t wheel = 0; wheel < 4; ++wheel) {
      const double derivative = (plus.maximum_grip_loss[wheel] -
          minus.maximum_grip_loss[wheel]) / denominator;
      EXPECT_NEAR(sensitivity.maximum_grip_loss_derivative[wheel][direction],
          derivative, 2.0e-4 + 2.0e-3*std::abs(derivative))
          << "peak slip direction=" << direction << " wheel=" << wheel;
    }
  }
}

TEST(UnitySourcePlant, ZeroThrottleUsesFullBrakeTorque)
{
  auto state = state_at_speed(5.0);
  f1tenth_mpc::UnitySourcePlantOutput output;
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step_1ms(
      state, {0.0, 0.0}, &output));
  for (double omega : output.state.wheel_omega_radps)
    EXPECT_NEAR(omega, 0.0, 1.0e-12);
}

TEST(UnitySourcePlant, SteeringGeneratesLateralForceAndYaw)
{
  const auto state = state_at_speed(5.0);
  f1tenth_mpc::UnitySourcePlantOutput output;
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step(
      state, {0.25, 0.2}, 0.025, &output));
  EXPECT_GT(output.lateral_acceleration_mps2, 0.0);
  EXPECT_GT(output.yaw_acceleration_radps2, 0.0);
  // Positive-left steering gives negative lateral contact velocity in the
  // wheel's local right/forward convention. WheelHit reports the opposite
  // sign, while the force still opposes the actual contact velocity.
  EXPECT_GT(output.lateral_slip[0], 0.0);
  EXPECT_GT(output.tire_lateral_force_n[0], 0.0);
  EXPECT_NEAR(output.state.physical_steering_rad,
              0.025 * 3.2, 2.0e-4);

  f1tenth_mpc::UnitySourcePlantOutput reverse_turn;
  ASSERT_TRUE(f1tenth_mpc::unity_source_plant_step(
      state, {-0.25, 0.2}, 0.025, &reverse_turn));
  EXPECT_LT(reverse_turn.lateral_acceleration_mps2, 0.0);
  EXPECT_LT(reverse_turn.yaw_acceleration_radps2, 0.0);
  EXPECT_LT(reverse_turn.lateral_slip[0], 0.0);
  EXPECT_LT(reverse_turn.tire_lateral_force_n[0], 0.0);
  EXPECT_NEAR(reverse_turn.state.physical_steering_rad,
              -0.025 * 3.2, 2.0e-4);
}

TEST(UnitySourcePlant, SlowCoordinateHessianMatchesWideGradientAndIsSymmetric)
{
  using namespace f1tenth_mpc;
  auto state=state_at_speed(6.2);
  state.v_mps=.14;state.yaw_rate_radps=.72;state.physical_steering_rad=.24;
  const UnitySourcePlantInput input{.4,.3};
  // Hessian inputs: u, v, yaw rate, steering target, throttle. Outputs: the
  // next u, v, yaw rate and rack, body displacement, and the four slip maxima.
  constexpr int input_coordinate[3]={UNITY_SOURCE_U,UNITY_SOURCE_V,UNITY_SOURCE_YAW_RATE};
  constexpr int output_coordinate[4]={UNITY_SOURCE_U,UNITY_SOURCE_V,UNITY_SOURCE_YAW_RATE,UNITY_SOURCE_PHYSICAL_STEERING};
  UnitySourcePlantSensitivitySeeds seeds;
  for(int i=0;i<3;++i)seeds.state[input_coordinate[i]][i]=1.;
  seeds.steering_target[3]=1.;seeds.throttle[4]=1.;
  for(double dt:{.001,.025}) {
    auto h=std::make_unique<UnitySourcePlantHessian>();
    ASSERT_TRUE(unity_source_plant_step_with_hessian(state,input,dt,h.get()));
    UnitySourcePlantSensitivity g;
    ASSERT_TRUE(unity_source_plant_step_with_sensitivities(state,input,dt,seeds,&g));
    for(std::size_t o=0;o<kUnityPlantHessianOutputs;++o)for(std::size_t i=0;i<kUnityPlantHessianInputs;++i) {
      const double reference=o<4?g.state[output_coordinate[o]][i]:o<7?
          (o==4?g.body_forward_displacement[i]:o==5?g.body_lateral_displacement[i]:g.yaw_delta[i]):
          g.maximum_grip_loss_derivative[o-7][i];
      EXPECT_NEAR(h->gradient[o][i],reference,2.e-6*std::max(1.,std::abs(reference)));
      for(std::size_t j=0;j<kUnityPlantHessianInputs;++j)EXPECT_DOUBLE_EQ(h->hessian[o][i][j],h->hessian[o][j][i]);
    }


    for (std::size_t j = 0; j < kUnityPlantHessianInputs; ++j) {
      constexpr double epsilon = 1.e-6;
      auto plus_state = state, minus_state = state;
      auto plus_input = input, minus_input = input;
      if (j < 3) {
        *unity_source_plant_state_coordinates(plus_state)[input_coordinate[j]] += epsilon;
        *unity_source_plant_state_coordinates(minus_state)[input_coordinate[j]] -= epsilon;
      } else if (j == 3) {
        plus_input.steering_target_rad += epsilon;
        minus_input.steering_target_rad -= epsilon;
      } else {
        plus_input.throttle_normalized += epsilon;
        minus_input.throttle_normalized -= epsilon;
      }
      // The Hessian is the derivative of the Hessian type's own double-precision
      // gradient; the single-precision wide gradient is checked above.
      auto plus=std::make_unique<UnitySourcePlantHessian>(), minus=std::make_unique<UnitySourcePlantHessian>();
      ASSERT_TRUE(unity_source_plant_step_with_hessian(plus_state,plus_input,dt,plus.get()));
      ASSERT_TRUE(unity_source_plant_step_with_hessian(minus_state,minus_input,dt,minus.get()));
      for (std::size_t o = 0; o < kUnityPlantHessianOutputs; ++o)
        for (std::size_t i = 0; i < kUnityPlantHessianInputs; ++i) {
          const double reference = (plus->gradient[o][i]-minus->gradient[o][i])/(2.*epsilon);
          EXPECT_NEAR(h->hessian[o][i][j],reference,1.e-5*std::max(1.,std::abs(reference)))
              << "output " << o << " inputs " << i << ',' << j << " dt " << dt;
        }
    }
  }
}
