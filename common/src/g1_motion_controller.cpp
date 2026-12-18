// Reference-motion controller, sharing the DWaQ actuator lifecycle: DDS state, reset/hold, policy scheduling and actuator lifecycle.
#include "g1_motion_controller.h"
#include <fstream>
#include <iomanip>
#include "g1_loop_scheduler.h"
#include "g1_dds_state_cache.h"
#include "g1_monitor_publisher.h"
#include "g1_joint_mapping.h"
#include "g1_jump_readiness.h"
#include "g1_config_utils.h"
#include "g1_keyboard.h"
#include "g1_control_signals.h"
#include "g1_control_runtime.h"
#include "g1_motion_service.h"
#include "g1_motion_session.h"
#include "g1_control_targets.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <yaml-cpp/yaml.h>
#include <atomic>
#include <memory>
#include "g1_hardware.h"
#include "g1_motor_channel.h"
#include "g1_async_log.h"
#include "g1_gamepad.h"
#include "g1_unitree_remote.h"

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>

#include "g1_policy_worker.h"

using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;
using Clock = std::chrono::steady_clock;

namespace {
constexpr std::size_t kJointCount = 29;
struct StartupConfig {
    bool enabled=false, align_heading=true;
    bool frozen_reference=false; // Opt-in experiment; default uses the trained execution path.
    double takeover_seconds=1, stable_seconds=.5, max_takeover_seconds=6;
    float position_error=.1f, joint_velocity=.2f, angular_velocity=.2f;
    g1_motion::Joints max_velocity{}, max_acceleration{}; // DDS order
};
struct ResetConfig {
    double reset_seconds = 3;
    std::array<float, kJointCount> default_pos{};
    std::array<float, kJointCount> kp{};
    std::array<float, kJointCount> kd{};
    uint32_t simulation_tag = 0;
    bool loaded_entry = false;
    std::size_t jump_hold_frame = 0;
    g1_motion::Joints reset_lower{}, reset_upper{}, reset_rate{};
    g1_motion::Joints loaded_pose{};
    StartupConfig startup;
};

ResetConfig LoadConfig(const YAML::Node& root) {
    ResetConfig config;
    config.reset_seconds = g1_config::ReadResetSeconds(root);
    config.simulation_tag = root["policy_type"].as<std::string>() == "claw"
        ? g1_motion_session::kClaw : g1_motion_session::kJump;
    const auto ids = g1_config::ReadArray<int, kJointCount>(root["joint_ids_map"]);
    const auto positions = g1_config::ReadArray<float, kJointCount>(root["reset_joint_pos"]);
    config.kp = g1_config::ReadArray<float, kJointCount>(root["stiffness"]);
    config.kd = g1_config::ReadArray<float, kJointCount>(root["damping"]);
    g1_joints::ValidatePermutation(ids);
    config.default_pos = g1_joints::ToMotorOrder(positions, ids);
    if (root["jump_sim_stance"])
        throw std::runtime_error("Obsolete jump_sim_stance configuration. Reimport the C2 bundle for P/R/J.");
    if (const auto hold=root["jump_policy_hold"]) {
        if (config.simulation_tag != g1_motion_session::kJump || !root["execution_contract"])
            throw std::runtime_error("Jump policy hold requires a contracted jump configuration");
        if (g1_joints::FromNames(root["joint_names"].as<std::vector<std::string>>()) != ids)
            throw std::runtime_error("Jump joint names and DDS indices disagree");
        config.jump_hold_frame=hold["frame"].as<std::size_t>();
        const auto contract=YAML::Load(root["execution_contract_canonical_json"].as<std::string>());
        auto motor=[&](const char* key) {
            return g1_joints::ToMotorOrder(g1_config::ReadArray<float,29>(contract[key]),ids);
        };
        config.reset_lower=motor("q_target_lower");
        config.reset_upper=motor("q_target_upper");
        config.reset_rate=motor("max_target_rate");
    }
    const auto entry=root["startup"];
    if (entry && entry["enabled"].as<bool>(true)) {
        if (config.simulation_tag!=g1_motion_session::kClaw)
            throw std::runtime_error("Startup takeover is currently commissioned for claw simulation only");
        auto& s=config.startup;
        s.enabled=true;
        const auto mode=entry["mode"].as<std::string>("compatible");
        if (mode!="compatible" && mode!="frozen_reference")
            throw std::runtime_error("startup.mode must be compatible or frozen_reference");
        s.frozen_reference=mode=="frozen_reference";
        s.stable_seconds=entry["stable_seconds"].as<double>();
        s.position_error=entry["max_position_error_rad"].as<float>();
        s.joint_velocity=entry["max_joint_velocity_rad_s"].as<float>();
        s.angular_velocity=entry["max_body_angular_velocity_rad_s"].as<float>();
        for (double v:{s.stable_seconds,double(s.position_error),
                       double(s.joint_velocity),double(s.angular_velocity)})
            if (!std::isfinite(v) || v<=0) throw std::runtime_error("Invalid claw startup thresholds");
        if (s.frozen_reference) {
            s.max_velocity=g1_config::ReadArray<float,29>(entry["command_max_velocity_rad_s"]);
            s.max_acceleration=g1_config::ReadArray<float,29>(entry["command_max_acceleration_rad_s2"]);
            for (int i=0;i<29;++i)
                if (s.max_velocity[i]<=0 || s.max_acceleration[i]<=0)
                    throw std::runtime_error("Invalid per-motor claw command change limits");
        }
        if (s.frozen_reference) {
            s.align_heading=entry["align_heading"].as<bool>();
            s.takeover_seconds=entry["takeover_seconds"].as<double>();
            s.max_takeover_seconds=entry["max_takeover_seconds"].as<double>();
            if (!std::isfinite(s.takeover_seconds) || s.takeover_seconds<=0 ||
                !std::isfinite(s.max_takeover_seconds) ||
                s.max_takeover_seconds<=s.takeover_seconds+s.stable_seconds)
                throw std::runtime_error("Invalid frozen_reference takeover duration");
        }
    }
    if (root["entry_profile"]) {
        if (config.simulation_tag!=g1_motion_session::kClaw || !config.startup.enabled || config.startup.frozen_reference)
            throw std::runtime_error("V11 entry_profile requires claw startup enabled in compatible mode");
        config.loaded_entry=true;
        config.loaded_pose=g1_joints::ToMotorOrder(g1_config::ReadArray<float,29>(root["entry_profile"]["pose"]),ids);
    }
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const float q = positions[i];
        if (!std::isfinite(q) || !std::isfinite(config.kp[i]) ||
            !std::isfinite(config.kd[i]) || config.kp[i] < 0 || config.kd[i] < 0)
            throw std::runtime_error("Invalid default position or PD gains in motion JSON");
    }
    return config;
}

g1_motion::State PolicyState(const LowState_& state) {
    g1_motion::State out;
    for (std::size_t i=0; i<kJointCount; ++i) {
        out.q[i] = state.motor_state()[i].q();
        out.dq[i] = state.motor_state()[i].dq();
    }
    out.quaternion = state.imu_state().quaternion();
    out.omega = state.imu_state().gyroscope();
    return out;
}

class MotionController {
public:
    explicit MotionController(const ResetConfig& config, const g1_hardware::Limits* hardware,
                              bool read_only, bool unitree_remote, g1_motion::Policy* policy,
                              g1_gamepad::Device* gamepad)
      : config_(config), hardware_(hardware), read_only_(read_only), unitree_remote_(unitree_remote),
        state_receiver_("rt/lowstate") {
        policy_ = policy;
        gamepad_ = gamepad;
        if (!read_only_) {
            // On hardware, no actuator writer exists until the explicit 9/Start handover.
            if (!hardware_) InitMotorPublisher();
            telemetry_.Start();
        }
        if (hardware_ && !read_only_) {
            command_monitor_ = std::make_unique<g1_control::CommandMonitor>();
        }
        state_receiver_.Start([this](const LowState_& state) { ValidateState(state); },
                              [this] { return hardware_ && (read_only_ || output_armed_); });
    }
    ~MotionController() { state_receiver_.Close(); command_monitor_.reset(); }

    int Run(double duration) {
        reset_seconds = duration;
        const int ready = WaitForInitialState();
        if (ready || read_only_ || g1_control::StopRequested()) return ready;
        InitializeSession();
        g1_control::LoopScheduler<> cycle(g1_control::kControlPeriod, start);
        next_warning = Clock::now();
        int result = 0;
        try {
            while (!g1_control::StopRequested()) {
                if (!ReadState()) { result = 1; break; }
                char key = 0;
                if (!ReadInput(key)) { result = 1; break; }
                if (key == ' ') break;
                UpdateStartupStability();
                HandleInput(key);
                UpdatePolicy(key);
                PublishTargets();
                cycle.Sleep();
            }
        } catch (const std::exception& error) {
            log.Line() << "Controller error: " << error.what() << '\n';
            result = 1;
        }
        Stop();
        return result;
    }

private:
    int WaitForInitialState() {
        log.Line() << "Waiting for G1 29DOF lowstate (10 s timeout)...\n";
        const auto deadline = Clock::now() + g1_control::kStartupTimeout;
        while (!g1_control::StopRequested() && !Snapshot(state)) {
            if (Clock::now() >= deadline) {
                log.Line() << "No valid lowstate. Check scene/robot, DDS domain and interface. " << state_receiver_.Error() << "\n";
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (g1_control::StopRequested()) return 0;
        // C++ bridge publishes 4 for 23DOF, 5 for 29DOF. Python bridge
        // leaves mode_machine at 0, so its scene must be checked by the user.
        if ((hardware_ && state.mode_machine() != 5) || (!hardware_ && state.mode_machine() != 0 && state.mode_machine() != 5)) {
            log.Line() << "Expected 29DOF mode_machine 5, received "
                      << unsigned(state.mode_machine()) << ".\n";
            return 1;
        }
        if (read_only_) {
            log.Line() << "Read-only hardware check: valid CRC, G1 mode=5, joints/IMU/motors OK. No control service release or LowCmd publication.\n";
            return 0;
        }
        return 0;
    }

    void InitializeSession() {
        command.mode_pr() = 0;  // pitch/roll joint coordinates, not A/B motors
        command.mode_machine() = state.mode_machine();
        keyboard = std::make_unique<g1_control::Keyboard>();
        control_input = gamepad_ ? &gamepad_->state : unitree_remote_ ? &remote_.state : nullptr;
        if (unitree_remote_) log.Line() << "Unitree remote: Start=handover, X=reset, A=motion, Select=stop/exit. Sticks do not alter the reference.\n";
        log.Line() << "Ready. DRY RUN / command output OFF. P: reset preview (" << reset_seconds
                  << " s), R: policy preview; 9/Start: enable output, then P required again. Space / Ctrl+C: exit.\n";
        start = Clock::now();
        if(policy_) policy_worker=std::make_unique<PolicyWorker>(
            [&](const PolicyObservation& input,const auto&) {
                return (config_.startup.frozen_reference || config_.jump_hold_frame)
                    ? policy_->StepControlled(input.state,input.entry) : policy_->Step(input.state);
            },
            [&] {policy_->Reset();},false,
            std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(policy_->dt)));
        if (config_.jump_hold_frame)
            log.Line() << "Jump: 9 -> P -> wait for reset -> R (policy hold at frame "
                       << config_.jump_hold_frame << ") -> keyboard J (jump once). "
                       << "Keyboard J only. Dry preview omits 9.\n";
        else
            log.Line() << "Dry sequence: P -> wait -> R, no 9. Output sequence: 9 -> P -> wait -> R.\n";
        log.Line() << "Reference motion runs once and then keeps the final reference; sticks do not change the motion.\n";
        if (config_.startup.frozen_reference)
            log.Line() << "Claw startup: wait for Startup stability ready., then R; reference frame 0 stays frozen during "
                       << config_.startup.takeover_seconds << " s takeover.\n";
        else if (config_.startup.enabled)
            log.Line() << "Claw startup mode=compatible: wait for Startup stability ready., then R; trained reference clock and action feedback are preserved.\n";
        if (!hardware_ && config_.jump_hold_frame)
            log.Line() << "Jump simulation: reset fixture only before R. J advances the held policy on operator request.\n";
        else if (!hardware_ && !config_.loaded_entry) log.Line() << (config_.startup.frozen_reference ?
            "Simulation supports the base through reset/hold/takeover; Running acknowledgement releases it.\n" :
            "Simulation supports the base during reset/hold; first policy result releases it.\n");
        if (config_.loaded_entry)
            log.Line() << "V11 loaded entry: P prepares the pose; R requests support release, free two-foot verification, then automatic policy start.\n";
    }

    bool ReadState() {
        if(output_enabled && command_monitor_ && command_monitor_->Conflict())
            throw std::runtime_error("Another LowCmd writer published after handover");
        if (!Snapshot(state) || state.mode_machine() != command.mode_machine()) {
            log.Line() << "Lowstate stale/invalid or robot mode changed; stopping. " << state_receiver_.Error() << "\n";
            return false;
        }
        if (hardware_ && !output_enabled && Clock::now() >= next_warning) {
            std::string warning;
            try { CheckHardwareState(state); }
            catch (const std::exception& error) { warning = error.what(); }
            if (warning != preview_warning) {
                log.Line() << (warning.empty() ? "Hardware checks recovered.\n" :
                    "Dry-run warning; real output blocked: " + warning + "\n");
                preview_warning = warning;
            }
            next_warning = Clock::now() + std::chrono::seconds(1);
        }
        return true;
    }

    bool ReadInput(char& key) {
        try {
            key = keyboard->Read(!control_input);
            if(gamepad_) {
                gamepad_->Poll();
            }
            if (unitree_remote_) remote_.Update(state.wireless_remote());
            if (control_input) {
                key = g1_control::SelectAction(key, control_input->Action());
            }
        } catch (const std::exception& error) {
            log.Line() << error.what() << '\n';
            return false;
        }
        return true;
    }

    void HandleInput(char key) {
        if (key == '9' && !output_enabled) TakeOver();
        if (key == 'p' || key == 'P') BeginReset();
        if (key == 'r' || key == 'R') {
            if (!policy_active) TryStartPolicy();
            else if (config_.jump_hold_frame)
                log.Line() << (allow_reference_ ? "R ignored. Automatic return and repeat jumps are disabled.\n"
                                               : "R ignored. Already tracking the jump prefix.\n");
        }
        if (config_.jump_hold_frame && (key == 'j' || key == 'J')) {
            if (allow_reference_ || !policy_active || !have_policy_target ||
                policy_target.reference_frame != config_.jump_hold_frame) {
                log.Line() << "J ignored. Enter the policy hold with R first; only one jump per reset. No queued jump.\n";
                return;
            }
            allow_reference_=true;
            log.Line() << "J accepted. Waiting for the next policy result.\n";
        }
    }

    void TakeOver() {
        if (unitree_remote_ && !g1_control::InputReady(control_input)) {
            log.Line() << "Center Unitree sticks before Start/9 handover.\n";
        } else {
            if (hardware_) {
                // Validate current real state before changing the official service.
                if (!Snapshot(state)) throw std::runtime_error("No fresh state before handover");
                CheckHardwareState(state);
                InitMotorPublisher();
                g1_control::ReleaseMotionService();
                publishing = true; // Ensure faults after confirmed handover enter damping stop.
                output_armed_ = true;
                // Start damping immediately after confirmed service release.
                for(auto& motor:command.motor_cmd()) motor={};
                g1_control::SetDampingTargets(command, true, hardware_->stop_kd);
                command.crc()=g1_hardware::Crc(command);
                if(!WriteMotor(command)) throw std::runtime_error("Initial damping publication failed");
                command_monitor_->Arm(*publisher_);
                if (!Snapshot(state)) throw std::runtime_error("No valid state after releasing motion service");
                CheckHardwareState(state);
            }
            // Never apply an old dry-run target when enabling real output.
            active = false;
            holding = false;
            policy_active = false;
            have_policy_target = false;
            startup_stability_.Reset();
            startup_ready_=false;
            allow_reference_=false;
            taking_over_=false;
            loaded_start_requested_=false;
            if (policy_worker) policy_worker->Pause();
            output_enabled = true;
            log.Line() << "Command output ENABLED. Dry preview cleared. Press P to reset from measured pose.\n";
        }
    }

    void BeginReset() {
        ++simulation_session;
        if (!hardware_ && output_enabled && config_.simulation_tag==g1_motion_session::kJump &&
            (bool(config_.jump_hold_frame) != (state.reserve()[0] == g1_motion_session::kJumpHoldReady)))
            throw std::runtime_error("Jump P/R/J needs a matching motion_sim.py and config");
        allow_reference_=false;
        policy_active = false;
        have_policy_target = false;
        taking_over_=false;
        loaded_start_requested_=false;
        startup_ready_=false;
        startup_stability_.Reset();
        release_stability_.Reset();
        first_policy_at_.reset();
        if (policy_worker) policy_worker->Pause();
        start_angles = g1_control::JointPositions(state);
        applied_target_={};
        applied_target_.position=start_angles;
        have_applied_target_=true;
        last_publish_=Clock::now();
        start = Clock::now();
        active = true;
        holding = false;
        log.Line() << "Reset target generated from current joint angles."
                  << (output_enabled ? " Publishing enabled.\n" : " Output disabled; targets only.\n");
    }

    void TryStartPolicy() {
        const bool pose_ready = g1_control::NearPose(g1_control::JointPositions(state),
            config_.loaded_entry ? config_.loaded_pose : policy_->DefaultDds());
        if (!active || !holding || (output_enabled && !pose_ready)) {
            log.Line() << "Policy requires completed reset. Dry run: P -> wait -> R. Real output also requires measured pose near training pose.\n";
        } else if(config_.startup.enabled && output_enabled && !startup_ready_) {
            log.Line() << "Startup stability not ready: pose error <= " << config_.startup.position_error
                       << " rad, joint speed <= " << config_.startup.joint_velocity
                       << " rad/s, body angular speed <= " << config_.startup.angular_velocity
                       << " rad/s continuously for " << config_.startup.stable_seconds << " s. Wait then press R again.\n";
        } else if(!g1_control::InputReady(control_input)) {
            log.Line()<<(unitree_remote_ ? "Center sticks before A/policy entry.\n" : (control_input->HoldRequired() ? "Center sticks and release RB before policy entry.\n" : "Center sticks before policy entry.\n"));
        } else if(config_.loaded_entry && output_enabled && !LoadedReady()) {
            if (!loaded_start_requested_) {
                loaded_start_requested_=true;
                log.Line() << "V11 handover requested: fading reset support, then checking free double support; policy starts automatically when ready.\n";
            }
        } else {
            policy_target={};
            have_policy_target = false;
            taking_over_=config_.startup.frozen_reference;
            entry_anchor_=applied_target_.position;
            policy_target.position=entry_anchor_;
            first_policy_at_.reset();
            allow_reference_=false;
            release_stability_.Reset();
            policy_worker->Begin(hardware_ && output_enabled);
            policy_active = true;
            if(control_input) control_input->BeginPolicy();
            log.Line() << (output_enabled ? "OUTPUT" : "DRY RUN") << " motion policy ON; "
                       << (config_.jump_hold_frame ? "tracking quiet prefix, then holding for keyboard J. " :
                           taking_over_ ? "TakingOver: closed-loop inference with reference frame 0 frozen. " : "reference starts from the beginning. ")
                       << "P: reset, Space / Ctrl+C: exit.\n";
        }
    }

    void UpdateStartupStability() {
        if (!config_.startup.enabled || policy_active || loaded_start_requested_) return;
        const auto& s=config_.startup;
        const bool quiet=active && holding && (config_.loaded_entry ?
            g1_control::QuietPose(state,config_.loaded_pose,.04f,.30f,.15f) :
            g1_control::QuietPose(state,config_.default_pos,s.position_error,s.joint_velocity,s.angular_velocity));
        const bool ready=startup_stability_.Update(quiet,
            std::chrono::duration<double>(Clock::now().time_since_epoch()).count(),s.stable_seconds);
        if (ready && !startup_ready_) log.Line() << (config_.loaded_entry ?
            "Startup stability ready. Press R to request free double-support handover.\n" : config_.startup.frozen_reference ?
            "Startup stability ready. Press R to begin smooth takeover.\n" :
            "Startup stability ready. Press R to run the original reference motion.\n");
        if (!ready && startup_ready_) log.Line() << "Startup stability lost; waiting for quiet pose again.\n";
        startup_ready_=ready;
    }

    bool LoadedReady() const {
        const auto& reserve=state.reserve();
        return reserve[0]==g1_motion_session::kLoadedReady && reserve[1]==1 &&
            reserve[2]==static_cast<uint32_t>(simulation_session) && reserve[3]==static_cast<uint32_t>(simulation_session>>32);
    }

    bool LoadedReleased() const {
        const auto& reserve=state.reserve();
        return reserve[0]==g1_motion_session::kLoadedReady && (reserve[1]==1 || reserve[1]==2) &&
            reserve[2]==static_cast<uint32_t>(simulation_session) && reserve[3]==static_cast<uint32_t>(simulation_session>>32);
    }

    void UpdatePolicy(char key) {
        if (config_.loaded_entry && loaded_start_requested_ && !policy_active && LoadedReady())
            TryStartPolicy();
        if (policy_active) {
            PolicyObservation input;
            input.state = PolicyState(state);
            input.entry.advance_reference=allow_reference_;
            if (config_.startup.frozen_reference) {
                input.entry.applied=applied_target_;
                input.entry.have_applied=have_applied_target_;
                input.entry.anchor=entry_anchor_;
                input.entry.align_heading=config_.startup.align_heading;
                input.entry.blend_seconds=config_.startup.takeover_seconds;
                input.entry.blend_progress=first_policy_at_ ?
                    std::chrono::duration<double>(Clock::now()-*first_policy_at_).count()/config_.startup.takeover_seconds : 0;
            }
            policy_worker->Submit(input,{});
            if(auto latest=policy_worker->Latest()) {
                if (config_.jump_hold_frame && !latest->target.reference_advancing &&
                    latest->target.reference_frame == config_.jump_hold_frame &&
                    (!have_policy_target || policy_target.reference_frame != config_.jump_hold_frame))
                    log.Line() << (output_enabled ? "Jump hold active. Press J to jump once.\n" :
                                                   "Dry hold reached. J previews the jump with output OFF.\n");
                if (config_.jump_hold_frame && latest->target.reference_advancing && !policy_target.reference_advancing)
                    log.Line() << "Jump running from frame " << latest->target.reference_frame << ". Final frame will be held.\n";
                policy_target=latest->target;
                have_policy_target=true;
                if (!first_policy_at_) first_policy_at_=Clock::now();
                if (taking_over_ && policy_target.reference_advancing) {
                    taking_over_=false;
                    log.Line() << "Takeover complete. Running: reference clock advancing; simulation base support released.\n";
                }
            }
            // Hold the default pose until the first result. Latest() checks
            // both target and input age, including the first-result deadline.
        }
    }

    void PublishTargets() {
        telemetry_.PublishEnable(output_enabled);
        if (!active) {
            if (hardware_ && output_enabled) {
                g1_control::SetDampingTargets(command, true, hardware_->stop_kd);
                command.crc() = g1_hardware::Crc(command);
                if (!WriteMotor(command)) throw std::runtime_error("Damping DDS publication failed");
                publishing = true;
            }
            return;  // do not publish commands until P is pressed after power-on
        }
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        const double u = g1_control::ResetProgress(elapsed, reset_seconds);
        g1_motion::Target target;
        if (policy_active) target=policy_target;
        else {
            target.position=g1_control::InterpolateResetPose(start_angles,config_.default_pos,u);
            if (config_.startup.frozen_reference)
                for (int i=0;i<29;++i)
                    target.velocity[i]=6*u*(1-u)/reset_seconds*(config_.default_pos[i]-start_angles[i]);
        }
        const auto now=Clock::now();
        if (config_.jump_hold_frame && !policy_active) {
            // P has only the normal reset trajectory and its contracted limits.
            const double dt=std::clamp(std::chrono::duration<double>(now-last_publish_).count(),
                0.,std::chrono::duration<double>(g1_control::kControlPeriod).count());
            for (int i=0; i<29; ++i) {
                const float previous=applied_target_.position[i], step=config_.reset_rate[i]*dt;
                if (previous<config_.reset_lower[i] || previous>config_.reset_upper[i])
                    throw std::runtime_error("Jump reset begins outside contracted target range");
                target.position[i]=std::clamp(target.position[i],std::max(config_.reset_lower[i],previous-step),
                                              std::min(config_.reset_upper[i],previous+step));
            }
        }
        if (config_.startup.frozen_reference && have_applied_target_) {
            // Cap dt at one control period: scheduler overruns must not permit a large command step.
            const double dt=std::clamp(std::chrono::duration<double>(now-last_publish_).count(),1e-6,
                std::chrono::duration<double>(g1_control::kControlPeriod).count());
            target=g1_control::LimitTargetChange(target,applied_target_,config_.startup.max_velocity,
                config_.startup.max_acceleration,dt);
        }
        g1_control::SetPositionTargets(command, target.position,
            policy_active ? policy_->kp : config_.kp, policy_active ? policy_->kd : config_.kd);
        for (int i=0;i<29;++i) command.motor_cmd()[i].dq()=target.velocity[i];
        if (hardware_ && output_enabled) {
            if (!Snapshot(state)) throw std::runtime_error("Hardware state invalid before command publication: " + state_receiver_.Error());
            hardware_->PrepareCommand(command);
        }
        auto phase = g1_motion_session::Preparing;
        if (config_.jump_hold_frame) {
            // Do not release the fixture or advance on the keyboard edge.
            // Each transition needs the matching result from the inference thread.
            if (!policy_active || !have_policy_target) phase=g1_motion_session::JumpReset;
            else if (policy_target.reference_advancing) phase=g1_motion_session::Running;
            else phase=policy_target.reference_frame==config_.jump_hold_frame ?
                g1_motion_session::JumpHold : g1_motion_session::JumpEntry;
        } else if (policy_active && have_policy_target)
            phase = taking_over_ ? g1_motion_session::TakingOver : g1_motion_session::Running;
        else if (config_.loaded_entry && loaded_start_requested_)
            phase = LoadedReleased() ? g1_motion_session::LoadedHold : g1_motion_session::Releasing;
        MarkSimulationCommand(phase);
        command.crc() = g1_hardware::Crc(command);
        if (output_enabled) telemetry_.PublishTarget(command);
        else telemetry_.PublishPreview(command);
        if (output_enabled) {
            if (!WriteMotor(command)) throw std::runtime_error("LowCmd DDS publication failed");
            publishing = true;
        }
        // Capture what was actually published (including any hardware target clamp).
        for (int i=0;i<29;++i) {
            target.position[i]=command.motor_cmd()[i].q();
            target.velocity[i]=command.motor_cmd()[i].dq();
        }
        applied_target_=target;
        have_applied_target_=true;
        last_publish_=now;
        if (taking_over_ && have_policy_target) {
            const auto& s=config_.startup;
            const bool settled=policy_target.blend_complete &&
                g1_control::NearPose(applied_target_.position,policy_target.position,.01f) &&
                g1_control::NearPose(applied_target_.velocity,policy_target.velocity,.05f) &&
                (!output_enabled || g1_control::QuietPose(state,applied_target_.position,
                    s.position_error,s.joint_velocity,s.angular_velocity));
            if (release_stability_.Update(settled,
                    std::chrono::duration<double>(now.time_since_epoch()).count(),s.stable_seconds)) {
                if (!allow_reference_) log.Line() << "Takeover measured stability ready; requesting reference advance.\n";
                allow_reference_=true; // Require the next inference acknowledgement before release.
            }
            if (first_policy_at_ && std::chrono::duration<double>(now-*first_policy_at_).count()>=s.max_takeover_seconds)
                throw std::runtime_error("Claw takeover rejected: measured pose/speed did not settle; reference remains paused.");
        }
        if (u == 1.0 && !holding && (!config_.jump_hold_frame || target.position==config_.default_pos)) {
            log.Line() << "Target interpolation complete."
                      << (config_.jump_hold_frame ? " Press R to enter the jump policy hold.\n" :
                          output_enabled ? " Holding default pose.\n" : " Output disabled; target only.\n");
            holding = true;
        }
    }

    void ReleaseOutput() {
        if (!publishing) return;
        // Hardware: enabled damping for a bounded interval; never assume mode=0 is damping.
        g1_control::SetDampingTargets(command, hardware_ != nullptr,
                                      hardware_ ? hardware_->stop_kd : 0);
        MarkSimulationCommand(g1_motion_session::Stopped);
        const auto deadline = Clock::now() + std::chrono::duration<double>(hardware_ ? hardware_->damping_seconds : 0);
        do {
            command.crc() = g1_hardware::Crc(command);
            if (!WriteMotor(command) && hardware_)
                log.Line() << "Damping command DDS publication failed; execution is unconfirmed.\n";
            if (hardware_) std::this_thread::sleep_for(g1_control::kControlPeriod);
        } while (Clock::now() < deadline);
        publishing = false;
    }

    void Stop() {
        // Invalidate in-flight work, damp outputs, then join the policy thread.
        if (policy_worker) policy_worker->Pause();
        ReleaseOutput();
        telemetry_.PublishEnable(false);
        policy_worker.reset();
        keyboard.reset();
    }

    void CheckHardwareState(const LowState_& state) const {
        hardware_->CheckState(state, unitree_remote_ ? 1u << 3 : 1u << 8);
        // The limits were checked against the same hashed contract before
        // opening DDS. Do not rely on a compliant target to imply a safe pose.
        if(policy_ && policy_->HasPositionExecutionContract())
            for(int i=0;i<29;++i)
                if(state.motor_state()[i].q()<hardware_->lower[i]-1e-5f ||
                   state.motor_state()[i].q()>hardware_->upper[i]+1e-5f)
                    throw std::runtime_error("Measured jump joint outside commissioned safe range");
    }
    void InitMotorPublisher() {
        if (publisher_) return;
        publisher_ = std::make_unique<g1_control::MotorPublisher>("rt/lowcmd");
        publisher_->InitChannel();
    }
    bool WriteMotor(const LowCmd_& command) {
        if (!publisher_ || (hardware_ && !output_armed_))
            throw std::runtime_error("Actuator publication requires explicit 9/Start handover");
        return publisher_->Write(command);
    }
    void MarkSimulationCommand(g1_motion_session::Phase phase) {
        if (hardware_) return;
        command.reserve() = {config_.simulation_tag, static_cast<uint32_t>(phase),
            static_cast<uint32_t>(simulation_session), static_cast<uint32_t>(simulation_session >> 32)};
    }
    g1_gamepad::Device* gamepad_ = nullptr;
    g1_motion::Policy* policy_ = nullptr;
    void ValidateState(const LowState_& state) const {
        if (hardware_) {
            if (read_only_ || output_armed_) CheckHardwareState(state);
            else g1_hardware::CheckTelemetryState(state);
        }
        for (std::size_t i = 0; i < kJointCount; ++i)
            if (!std::isfinite(state.motor_state()[i].q()) || !std::isfinite(state.motor_state()[i].dq()))
                throw std::runtime_error("Non-finite joint state");
    }
    bool Snapshot(LowState_& state) {
        const auto max_age = std::chrono::duration<double, std::milli>(hardware_ ? hardware_->timeout_ms : 500);
        return state_receiver_.ReadFresh(state, max_age);
    }
    const ResetConfig config_;
    const g1_hardware::Limits* hardware_ = nullptr;
    bool read_only_ = false;
    bool unitree_remote_ = false;
    g1_unitree_remote::Input remote_;
    Clock::time_point next_input_log_{};
    std::atomic<bool> output_armed_{false};
    std::unique_ptr<g1_control::CommandMonitor> command_monitor_;
    std::unique_ptr<g1_control::MotorPublisher> publisher_;
    g1_control::MonitorPublisher telemetry_;
    g1_control::DdsStateCache<LowState_> state_receiver_;
    // Session data belongs to the controller; DDS callbacks only touch the state cache.
    struct PolicyObservation {
        g1_motion::State state;
        g1_motion::EntryControl entry;
        uint64_t sequence=0; // Sample the latest LowState once per policy tick.
    };
    using PolicyWorker=g1_inference::PolicyWorker<PolicyObservation,g1_motion::Target>;
    std::unique_ptr<g1_control::Keyboard> keyboard;
    g1_gamepad::State* control_input = nullptr;
    g1_control::AsyncLog log;
    LowState_ state{};
    LowCmd_ command{};
    std::array<float, kJointCount> start_angles{};
    g1_motion::Target policy_target{};
    g1_motion::Target applied_target_{};
    g1_motion::Joints entry_anchor_{};
    g1_control::StartupStability startup_stability_;
    g1_control::StartupStability release_stability_;
    bool startup_ready_=false, taking_over_=false, allow_reference_=false, have_applied_target_=false;
    bool loaded_start_requested_=false;
    std::optional<Clock::time_point> first_policy_at_;
    Clock::time_point last_publish_{};
    Clock::time_point start{}, next_warning{};
    std::string preview_warning;
    double reset_seconds = 3;
    bool active = false, output_enabled = false, publishing = false;
    bool holding = false, policy_active = false;
    bool have_policy_target = false;
    uint64_t simulation_session = static_cast<uint64_t>(Clock::now().time_since_epoch().count());
    // Join inference before destroying session data referenced by its callbacks.
    std::unique_ptr<PolicyWorker> policy_worker;

};

}  // namespace

namespace g1_motion_app {
namespace {
int CheckPolicy(const Options& options, const PolicyFactory& factory) {
    auto policy=factory(options.config);
    g1_motion::State state;
    state.q=policy->DefaultDds();
    const auto cfg=YAML::LoadFile(options.config);
    state.quaternion=g1_config::ReadArray<float,4>(cfg["initial_root_quat"]);
    std::ifstream states;
    std::ofstream trace;
    if (!options.state_input.empty()) {
        states.open(options.state_input);
        if (!states) throw std::runtime_error("Cannot open --state-input");
    }
    if (!options.trace.empty()) {
        trace.open(options.trace);
        if (!trace) throw std::runtime_error("Cannot open --trace");
        trace << std::setprecision(9);
    }
    auto array=[&](const auto& values) {
        trace << '[';
        bool first=true;
        for (float v:values) {if (!first) trace << ','; first=false; trace << v;}
        trace << ']';
    };
    g1_motion::Target target;
    policy->Reset();
    for (int step=0;step<options.check_steps;++step) {
        if (states.is_open()) {
            for (auto* values:{&state.q,&state.dq})
                for (float& v:*values) if (!(states >> v)) throw std::runtime_error("Truncated state input");
            for (float& v:state.quaternion) if (!(states >> v)) throw std::runtime_error("Truncated quaternion input");
            for (float& v:state.omega) if (!(states >> v)) throw std::runtime_error("Truncated gyro input");
        }
        target=policy->Step(state);
        if (trace.is_open()) {
            trace << "{\"observation\":"; array(policy->Observation());
            trace << ",\"actions\":"; array(policy->Actions());
            trace << ",\"position\":"; array(target.position);
            trace << ",\"velocity\":"; array(target.velocity);
            trace << "}\n";
        }
    }
    std::cout << "Policy OK: " << policy->Interface() << ", dt=" << policy->dt
              << " s, steps=" << options.check_steps << ", reference frames=" << policy->ReferenceFrames() << "\nDDS targets:";
    for (float q:target.position) std::cout << ' ' << q;
    std::cout << '\n';
    return 0;
}

int CheckJoystick(const Options& options) {
    g1_gamepad::Device gamepad(options.joystick.empty() ? "/dev/input/js0" : options.joystick, true, false);
    std::cout << "Gamepad: " << gamepad.Description() << '\n';
    g1_gamepad::CheckInput(gamepad, g1_control::stop_requested);
    return 0;
}

int ObserveJump(g1_control::DdsStateCache<LowState_>& receiver, g1_control::JumpReadiness& monitor) {
    std::cout << "READ ONLY: joint and IMU comparison only. No policy, handover or motor output. "
                 "Does not verify foot support or base velocity. Ctrl+C exits.\n" << std::flush;
    const auto deadline = Clock::now()+g1_control::kStartupTimeout;
    auto next_report = Clock::now();
    bool seen = false, stable = false;
    while (!g1_control::StopRequested()) {
        const auto sample = receiver.Read();
        const auto now = Clock::now();
        if (!sample.valid || sample.AgeMs(now) > 100) {
            if (seen || now >= deadline)
                throw std::runtime_error("No fresh valid LowState for --observe-j. " + sample.error);
        } else {
            seen = true;
            const bool ok = monitor.Update(PolicyState(sample.value), sample.value.tick(), sample.received_at, now);
            if (ok != stable || now >= next_report) {
                std::cout << "Read-only J observation: " << monitor.Reason();
                if (monitor.Joint() >= 0)
                    std::cout << " (DDS " << monitor.Joint() << ", " << g1_joints::kDdsNames[monitor.Joint()] << ')';
                std::cout << ". Output OFF.\n" << std::flush;
                next_report = now+std::chrono::seconds(1);
            }
            stable = ok;
        }
        std::this_thread::sleep_for(g1_control::kControlPeriod);
    }
    return 0;
}

std::unique_ptr<g1_hardware::Limits> LoadHardwareLimits(
    const YAML::Node& settings, const ResetConfig& config, const g1_motion::Policy* policy) {
    std::unique_ptr<g1_hardware::Limits> hardware_limits;
    if (config.loaded_entry)
        throw std::runtime_error("V11 loaded entry is commissioned for sim/check only; hardware load sensing and reset require separate commissioning");
    const bool contracted_jump=settings["policy_type"].as<std::string>()=="jump";
    // Jump provenance flags remain descriptive. Runtime command and state
    // limits below still apply to operator-controlled hardware sessions.
    if (!contracted_jump && ((settings["hardware_ready"] && !settings["hardware_ready"].as<bool>()) ||
        (settings["diagnostic_training"] && settings["diagnostic_training"].as<bool>())))
        throw std::runtime_error("This policy is a simulation candidate; source metadata does not allow hardware control");
    if(contracted_jump && (!policy || !policy->HasPositionExecutionContract()))
        throw std::runtime_error("Legacy jump is diagnostic only: real control requires a verified position execution contract");
    if (!settings["hardware"])
        throw std::runtime_error("This motion configuration has no commissioned hardware limits; use sim/check or hardware-read-only. See docs/MOTION.md.");
    hardware_limits = std::make_unique<g1_hardware::Limits>(settings);
    if(contracted_jump){
        const auto c=YAML::Load(settings["execution_contract_canonical_json"].as<std::string>());
        const auto ids=g1_config::ReadArray<int,29>(settings["joint_ids_map"]);
        const auto sl=g1_config::ReadArray<double,29>(c["q_state_lower"]);
        const auto sh=g1_config::ReadArray<double,29>(c["q_state_upper"]);
        const auto tl=g1_config::ReadArray<double,29>(c["q_target_lower"]);
        const auto th=g1_config::ReadArray<double,29>(c["q_target_upper"]);
        for(int i=0;i<29;++i)
            if(std::abs(sl[i]-hardware_limits->lower[ids[i]])>1e-6 ||
               std::abs(sh[i]-hardware_limits->upper[ids[i]])>1e-6 ||
               tl[i]<hardware_limits->lower[ids[i]]-1e-6 ||
               th[i]>hardware_limits->upper[ids[i]]+1e-6)
                throw std::runtime_error("Commissioned hardware limits differ from the jump execution contract");
    }
    for (int i = 0; i < 29; ++i)
        if (config.default_pos[i] < hardware_limits->lower[i] + 0.01f ||
            config.default_pos[i] > hardware_limits->upper[i] - 0.01f)
            throw std::runtime_error("Reset pose outside hardware joint limits");
    return hardware_limits;
}

int RunControlSession(const Options& options, const PolicyFactory& factory) {
    const bool read_only = options.mode == Mode::ReadOnly;
    std::unique_ptr<g1_gamepad::Device> gamepad;
    if (!options.joystick.empty()) {
        gamepad = std::make_unique<g1_gamepad::Device>(options.joystick, true, false);
        std::cout << "Gamepad: " << gamepad->Description() << '\n';
    }
    const auto settings = YAML::LoadFile(options.config);
    const auto config = LoadConfig(settings);
    std::optional<g1_control::JumpReadiness> jump_readiness;
    if (config.jump_hold_frame && options.observe_jump)
        jump_readiness.emplace(settings, config.default_pos);
    if (options.observe_jump && (!read_only || !jump_readiness))
        throw std::invalid_argument("--observe-j requires a jump hold configuration in read-only mode");
    std::cout << "Loaded reference-motion configuration: " << options.config << '\n';
    std::unique_ptr<g1_motion::Policy> policy;
    if (!read_only) {
        policy = factory(options.config);
        std::cout << "Loaded reference-motion policy, period " << policy->dt << " s\n";
    }
    std::unique_ptr<g1_hardware::Limits> hardware_limits;
    if (options.hardware && !read_only)
        hardware_limits = LoadHardwareLimits(settings, config, policy.get());
    if (read_only && options.hardware) {
        unitree::robot::ChannelFactory::Instance()->Init(options.domain, options.interface);
        g1_control::DdsStateCache<LowState_> receiver("rt/lowstate");
        receiver.Start([](const LowState_& state) {g1_hardware::CheckTelemetryState(state);}, [] {return false;});
        if (options.observe_jump)
            return ObserveJump(receiver, *jump_readiness);
        LowState_ state;
        const auto deadline=Clock::now()+g1_control::kStartupTimeout;
        while (!g1_control::StopRequested() && Clock::now()<deadline) {
            if (receiver.ReadFresh(state,std::chrono::milliseconds(100))) {
                std::cout << "Read-only hardware telemetry OK; no commands published.\n";
                return 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        throw std::runtime_error("No valid hardware telemetry: "+receiver.Error());
    }
    unitree::robot::ChannelFactory::Instance()->Init(options.domain, options.interface);
    MotionController controller(config, hardware_limits.get(), read_only, options.hardware && !read_only,
                          policy.get(), gamepad.get());
    return controller.Run(config.reset_seconds);
}
}  // namespace

int RunController(const Options& options, const PolicyFactory& factory) {
    g1_control::InstallSignalHandlers();
    if (options.mode == Mode::CheckPolicy) return CheckPolicy(options,factory);
    if (options.mode == Mode::CheckJoystick) return CheckJoystick(options);
    return RunControlSession(options,factory);
}
}  // namespace g1_motion_app
