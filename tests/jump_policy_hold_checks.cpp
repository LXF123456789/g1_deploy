#include "g1_jump_policy.h"
#include "g1_jump_readiness.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_readiness(const YAML::Node& cfg, const g1_motion::State& initial) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    g1_control::JumpReadiness gate(cfg, initial.q);
    auto quiet = initial;
    // The shoulder tracking offsets are expected in a stationary C2 hold.
    quiet.q[16] += .033f;
    quiet.q[23] -= .033f;
    quiet.dq[4] = .23f;
    quiet.omega[0] = -.23f;
    for (float& x : quiet.quaternion) x = -x;  // Same orientation.
    auto time = Clock::time_point{} + 10s;
    std::uint32_t tick = 10;
    auto sample = [&](const g1_motion::State& state) {
        time += 10ms;
        return gate.Update(state, ++tick, time, time);
    };
    auto settle = [&] {
        gate.Reset();
        for (int i=0; i<100; ++i)
            require(!sample(quiet), "J ready before one continuous second");
        require(!gate.Update(quiet, tick, time, time+10ms), "Rereading cached state advanced J readiness");
        require(sample(quiet), "One second of stable LowState did not arm J");
    };
    auto reject = [&](auto disturb, const char* reason) {
        settle();
        auto bad = initial;
        disturb(bad);
        require(!sample(bad), reason);
        require(!sample(initial), "J rearmed without a new stability window");
    };
    reject([](auto& s) { s.q[4] += .033f; }, "Ankle used the shoulder tolerance");
    reject([](auto& s) { s.q[23] += .05f; }, "Shoulder error left J armed");
    reject([](auto& s) { s.dq[28] = -.3f; }, "Excess joint speed left J armed");
    reject([](auto& s) { s.omega = {.2f, .2f, 0.f}; }, "Excess gyro norm left J armed");
    reject([](auto& s) { s.quaternion = {1.f, 0.f, 0.f, 0.f}; }, "Ignored C2 initial pitch");
    reject([](auto& s) { s.quaternion.fill(0); }, "Zero quaternion left J armed");
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    reject([nan](auto& s) { s.quaternion[1] = nan; }, "Invalid quaternion left J armed");
    reject([nan](auto& s) { s.omega[2] = nan; }, "Invalid gyro left J armed");
    reject([nan](auto& s) { s.dq[5] = nan; }, "Invalid joint speed left J armed");
    reject([](auto& s) { s.q[0] = std::numeric_limits<float>::infinity(); }, "Invalid angle left J armed");

    settle();
    require(!gate.Update(quiet, tick, time, time+21ms), "Cached LowState did not expire");
    settle();
    require(!gate.Update(quiet, ++tick, time+1ms, time+22ms), "Delayed LowState left J armed");
    settle();
    for (int i=1; i<=4; ++i)
        require(!gate.Update(quiet, tick, time+i*10ms, time+i*10ms), "Duplicate tick renewed stale LowState");
    settle();
    require(!gate.Update(quiet, ++tick, time+21ms, time+21ms), "Sample gap did not reset J");
    settle();
    require(!gate.Update(quiet, tick-1, time+2ms, time+2ms), "Reordered tick left J armed");
    settle();
    require(!gate.Update(quiet, ++tick, time-1ms, time+2ms), "Reordered timestamp left J armed");
    settle();
    gate.Reset();
    require(!sample(initial), "Reset retained J readiness");
}

void check(const std::string& path) {
    g1_jump_policy::Policy policy(path);
    const auto cfg = YAML::LoadFile(path);
    constexpr std::size_t hold = 11;
    require(cfg["jump_policy_hold"]["frame"].as<std::size_t>() == hold, "Expected C2 hold frame 11");
    require(cfg["history_length"].as<int>() == 4, "Expected four C2 history samples");
    const auto ids = g1_config::ReadArray<int,29>(cfg["joint_ids_map"]);
    const auto scale = g1_config::ReadArray<float,29>(cfg["action_scale"]);
    const auto contract = cfg["execution_contract"];
    const auto rate = g1_config::ReadArray<double,29>(contract["max_target_rate"]);
    const auto lower = g1_config::ReadArray<double,29>(contract["q_target_lower"]);
    const auto upper = g1_config::ReadArray<double,29>(contract["q_target_upper"]);
    const g1_motion::Reference reference(g1_config::ResolvePath(path, cfg["reference_path"].as<std::string>()));
    const auto last = reference.Size()-1;
    const auto pose = policy.DefaultDds();
    g1_motion::State state;
    state.q = pose;
    state.quaternion = g1_config::ReadArray<float,4>(cfg["initial_root_quat"]);
    const auto initial = state;
    check_readiness(cfg, initial);
    g1_motion::EntryControl entry;
    auto previous = pose;
    std::vector<float> first_obs, previous_obs;
    g1_motion::Target first;
    bool reacted = false;
    auto step = [&](std::size_t frame) {
        const auto action = policy.Actions();
        const auto target = policy.StepControlled(state, entry);
        require(target.reference_frame == frame, "Incorrect reference frame");
        require(target.reference_advancing == entry.advance_reference, "Incorrect J acknowledgement");
        const auto& obs = policy.Observation();
        require(obs.size() == 1012, "Incorrect jump observation width");
        // History is grouped by term, oldest to newest within each term.
        int start = 0;
        for (int width : {3,3,29,29,29}) {
            for (int i=0; i<3*width; ++i) {
                const float expected = previous_obs.empty() ? obs[start+3*width+i%width]
                                                            : previous_obs[start+width+i];
                require(obs[start+i] == expected, "Observation history restarted or stopped shifting");
            }
            start += 4*width;
        }
        const auto body = g1_motion::Rotation(state.quaternion);
        for (int i=0; i<3; ++i) {
            require(obs[3*3+i] == -body[6+i], "Gravity direction did not update");
            require(obs[7*3+i] == state.omega[i], "Gyro sample did not update");
        }
        for (int i=0; i<29; ++i) {
            const int j = ids[i];
            require(obs[24+3*29+i] == state.q[j]-pose[j], "Joint position did not update");
            require(obs[24+7*29+i] == state.dq[j], "Joint velocity did not update");
            require(obs[24+11*29+i] == action[i], "Last canonical action missing from observation");
            require(std::abs(target.position[j]-(pose[j]+scale[i]*policy.Actions()[i])) < 1e-6,
                    "Position differs from canonical action");
            require(target.velocity[j] == 0 && target.position[j] >= lower[i]-1e-6 &&
                    target.position[j] <= upper[i]+1e-6, "Target outside position contract");
            require(std::abs(target.position[j]-previous[j]) <= rate[i]*policy.dt+2e-6,
                    "Command rate discontinuity");
        }
        // Hold the goal window's origin. Relative rotations still follow the IMU.
        for (int k=0; k<10; ++k) {
            const auto& row = reference.At(frame+5*k);
            require(std::equal(row.begin(),row.begin()+58,obs.begin()+start+58*k),
                    "Held window was flattened or advanced unexpectedly");
            const auto goal = g1_motion::Rotation(g1_motion::Reference::Quaternion(row));
            for (int i=0; i<3; ++i) for (int j=0; j<2; ++j) {
                const float relative = body[i]*goal[j]+body[3+i]*goal[3+j]+body[6+i]*goal[6+j];
                require(std::abs(obs[start+580+6*k+2*i+j]-relative) < 1e-6,
                        "Incorrect relative rotation in jump lookahead");
            }
        }
        if (frame == hold && state.dq[ids[4]] != 0) reacted |= target.position != previous;
        if (frame == 1) { first = target; first_obs = obs; }
        previous = target.position;
        previous_obs = obs;
    };

    for (std::size_t frame=1; frame<=hold; ++frame) step(frame);
    // Keep R active longer than the entire clip, perturbing measured state.
    for (std::size_t i=0; i<reference.Size()+5; ++i) {
        const float sign = i%2 ? 1.f : -1.f;
        state.quaternion[2] = initial.quaternion[2]+sign*.005f;
        state.omega[1] = sign*.02f;
        state.q[ids[4]] = pose[ids[4]]+sign*.01f;
        state.dq[ids[4]] = sign*.1f;
        step(hold);
        require(policy.Frame() == hold, "R allowed the reference clock to escape");
    }
    require(reacted, "Held policy returned a constant command despite changing measurements");
    entry.advance_reference = true;
    for (std::size_t frame=hold+1; frame<=last; ++frame) step(frame);
    for (int i=0; i<5; ++i) step(last);

    entry.advance_reference = false;
    bool rejected = false;
    try { policy.StepControlled(state,entry); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Unexpected return to hold after J without reset");
    policy.Reset();
    require(policy.Frame() == 1 && policy.Actions() == g1_motion::Joints{}, "Reset retained policy state");
    const auto replay = policy.StepControlled(initial,entry);
    require(replay.reference_frame == 1 && !replay.reference_advancing &&
            policy.Observation() == first_obs && replay.position == first.position,
            "Reset did not reproduce the first closed-loop command");
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected jump config path");
        check(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
