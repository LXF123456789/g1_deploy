#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace g1_control {
// Callers validate the positive reset duration when parsing their own options.
inline double ResetProgress(double elapsed_seconds, double duration_seconds) {
    return std::clamp(elapsed_seconds / duration_seconds, 0.0, 1.0);
}
inline float InterpolateReset(float start, float target, double progress) {
    if (progress <= 0) return start;
    if (progress >= 1) return target;
    const double blend = progress * progress * (3.0 - 2.0 * progress);
    return static_cast<float>(start + blend * (target - start));
}

template<class State>
std::array<float, 29> JointPositions(const State& state) {
    std::array<float, 29> positions{};
    for (int joint = 0; joint < 29; ++joint) positions[joint] = state.motor_state()[joint].q();
    return positions;
}

template<std::size_t N>
bool NearPose(const std::array<float, N>& measured, const std::array<float, N>& expected, float tolerance = .35f) {
    for (std::size_t joint = 0; joint < N; ++joint)
        if (std::abs(measured[joint] - expected[joint]) > tolerance) return false;
    return true;
}

// Position, joint speed and body angular speed must all remain quiet continuously.
class StartupStability {
public:
    bool Update(bool quiet, double now, double required_seconds) {
        if (!quiet) since_.reset();
        else if (!since_) since_ = now;
        return since_ && now - *since_ >= required_seconds;
    }
    void Reset() { since_.reset(); }
private:
    std::optional<double> since_;
};

template<class State>
bool QuietPose(const State& state, const std::array<float, 29>& expected,
               float position_tolerance, float velocity_tolerance, float angular_tolerance) {
    for (int i=0; i<29; ++i) {
        const auto& motor=state.motor_state()[i];
        if (!std::isfinite(motor.q()) || !std::isfinite(motor.dq()) ||
            std::abs(motor.q()-expected[i]) > position_tolerance ||
            std::abs(motor.dq()) > velocity_tolerance) return false;
    }
    double speed2=0;
    for (float v:state.imu_state().gyroscope()) {
        if (!std::isfinite(v)) return false;
        speed2+=double(v)*v;
    }
    return speed2 <= double(angular_tolerance)*angular_tolerance;
}

inline double SmoothBlend(double progress) {
    const double u=std::clamp(progress, 0.0, 1.0);
    return u*u*u*(10+u*(-15+6*u)); // zero first/second derivatives at both ends
}
inline double SmoothBlendRate(double progress, double seconds) {
    const double u=std::clamp(progress, 0.0, 1.0);
    return 30*u*u*(1-u)*(1-u)/seconds;
}

// Control-rate position slew and velocity-feedforward slew, both per DDS motor.
// Reduce reference/blend feedforward by the applied position fraction when clipped.
// A policy residual update must not inject a fabricated +/-vmax velocity target.
template<class Target>
Target LimitTargetChange(const Target& desired, const Target& previous,
                         const std::array<float,29>& max_velocity,
                         const std::array<float,29>& max_acceleration, double dt) {
    Target result=desired;
    for (int i=0; i<29; ++i) {
        const float step=static_cast<float>(max_velocity[i]*dt);
        result.position[i]=std::clamp(desired.position[i], previous.position[i]-step, previous.position[i]+step);
        float velocity=desired.velocity[i];
        const float delta=desired.position[i]-previous.position[i];
        if (std::abs(delta)>step)
            velocity*=step/std::abs(delta);
        velocity=std::clamp(velocity, -max_velocity[i], max_velocity[i]);
        const float dv=static_cast<float>(max_acceleration[i]*dt);
        result.velocity[i]=std::clamp(velocity, previous.velocity[i]-dv, previous.velocity[i]+dv);
    }
    return result;
}

template<class Input>
bool InputReady(const Input* input) {
    return !input || (input->Ready() && input->Centered() &&
                     !(input->HoldRequired() && input->MovingEnabled()));
}

inline std::array<float, 29> InterpolateResetPose(const std::array<float, 29>& start,
                                                  const std::array<float, 29>& target, double progress) {
    std::array<float, 29> positions{};
    for (int joint = 0; joint < 29; ++joint)
        positions[joint] = InterpolateReset(start[joint], target[joint], progress);
    return positions;
}

// Positions and PD gains are all in DDS motor order at this boundary.
template<class Command>
void SetPositionTargets(Command& command, const std::array<float, 29>& positions,
                        const std::array<float, 29>& kp, const std::array<float, 29>& kd) {
    for (int joint = 0; joint < 29; ++joint) {
        auto& motor = command.motor_cmd()[joint];
        motor.mode() = 1;
        motor.q() = positions[joint];
        motor.kp() = kp[joint];
        motor.kd() = kd[joint];
        motor.dq() = motor.tau() = 0;
    }
}

// Populate only the 29 controlled joints. Preserve packet metadata and other motors.
// CRC calculation, publication and damping duration remain with each controller.
template<class Command>
void SetDampingTargets(Command& command, bool hardware, float stop_kd) {
    for (int i = 0; i < 29; ++i) {
        auto& motor = command.motor_cmd()[i];
        motor.mode() = hardware ? 1 : 0;
        motor.q() = motor.dq() = motor.kp() = motor.tau() = 0;
        motor.kd() = hardware ? stop_kd : 0;
    }
}
}  // namespace g1_control
