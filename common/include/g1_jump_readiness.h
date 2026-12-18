#pragma once

#include "g1_motion_policy.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace g1_control {
// Only the measured pose and motion are observable here. This check has no
// simulator dependency and cannot certify foot contact or base translation.
class JumpReadiness {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
public:
    JumpReadiness(const YAML::Node& cfg, const g1_motion::Joints& pose) : pose_(pose) {
        const auto hold = cfg["jump_policy_hold"];
        auto positive = [](const YAML::Node& node) {
            const double x = node.as<double>();
            if (!std::isfinite(x) || x <= 0) throw std::runtime_error("Invalid jump readiness threshold");
            return x;
        };
        stable_s_ = positive(hold["stable_seconds"]);
        gap_s_ = positive(cfg["step_dt"]);
        position_limit_.fill(positive(hold["max_joint_error_rad"]));
        position_limit_[16] = position_limit_[23] = positive(hold["max_shoulder_roll_error_rad"]);
        joint_speed_ = positive(hold["max_joint_speed_rad_s"]);
        angular_speed_ = positive(hold["max_angular_speed_rad_s"]);
        const double angle = positive(hold["max_orientation_error_rad"]);
        if (angle >= std::acos(-1.) || gap_s_ > .1)
            throw std::runtime_error("Invalid jump orientation threshold or policy period");
        min_dot_ = std::cos(angle / 2);
        reference_ = g1_config::ReadArray<double,4>(cfg["initial_root_quat"]);
        double norm2 = 0;
        for (double v : reference_) norm2 += v*v;
        if (norm2 < .5 || norm2 > 1.5) throw std::runtime_error("Invalid initial jump orientation");
        for (double& v : reference_) v /= std::sqrt(norm2);
    }

    void Reset() {
        last_.reset();
        Inhibit("waiting for a fresh sample");
    }
    const char* Reason() const { return reason_; }
    int Joint() const { return joint_; }

    bool Update(const g1_motion::State& state, uint32_t tick, Time received, Time now) {
        // Tick identifies a new sample. Only the local monotonic receive clock
        // measures duration, regardless of tick units or control loop frequency.
        if (now < received || Seconds(now - received) > gap_s_) return Inhibit("stale state");
        if (last_) {
            if (received < *last_ || tick < tick_) {
                last_.reset();
                return Inhibit("reordered state");
            }
            if (tick == tick_ && received == *last_) return ready_;
            if (tick == tick_ || received == *last_) return Inhibit("duplicate state");
            if (Seconds(received - *last_) > gap_s_) Inhibit("state gap");
        }
        tick_ = tick;
        last_ = received;
        for (int i=0; i<29; ++i) {
            if (!std::isfinite(state.q[i]) || std::abs(state.q[i]-pose_[i]) > position_limit_[i])
                return Inhibit("joint position", i);
            if (!std::isfinite(state.dq[i]) || std::abs(state.dq[i]) > joint_speed_)
                return Inhibit("joint speed", i);
        }
        double speed2 = 0, norm2 = 0, dot = 0;
        for (double v : state.omega) speed2 += v*v;
        if (!std::isfinite(speed2) || speed2 > angular_speed_*angular_speed_)
            return Inhibit("pelvis angular speed");
        for (int i=0; i<4; ++i) {
            const double v = state.quaternion[i];
            norm2 += v*v;
            dot += reference_[i]*v;
        }
        if (!std::isfinite(norm2) || norm2 < .5 || norm2 > 1.5) return Inhibit("invalid quaternion");
        if (std::abs(dot) < min_dot_*std::sqrt(norm2)) return Inhibit("pelvis orientation");
        if (!since_) since_ = received;
        ready_ = Seconds(received - *since_) >= stable_s_;
        joint_ = -1;
        reason_ = ready_ ? "pose and IMU stable" : "accumulating stable samples";
        return ready_;
    }
private:
    static double Seconds(Clock::duration duration) {
        return std::chrono::duration<double>(duration).count();
    }
    bool Inhibit(const char* why, int joint = -1) {
        since_.reset();
        ready_ = false;
        reason_ = why;
        joint_ = joint;
        return false;
    }
    g1_motion::Joints pose_;
    std::array<double,29> position_limit_{};
    std::array<double,4> reference_{};
    double gap_s_, stable_s_, joint_speed_, angular_speed_, min_dot_;
    std::optional<Time> last_, since_;
    uint32_t tick_ = 0;
    bool ready_ = false;
    int joint_ = -1;
    const char* reason_ = "waiting for a fresh sample";
};
} // namespace g1_control
