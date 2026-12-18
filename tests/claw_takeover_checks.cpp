#include "g1_claw_policy.h"
#include <iostream>
#include <limits>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const char* message) {
    require(std::isfinite(value) && std::abs(value-expected)<=tolerance,message);
}
struct Motor {
    float position=0, velocity=0;
    float q() const {return position;}
    float dq() const {return velocity;}
};
struct Imu {
    std::array<float,3> omega{};
    const auto& gyroscope() const {return omega;}
};
struct Telemetry {
    std::array<Motor,29> motors{};
    Imu imu;
    const auto& motor_state() const {return motors;}
    const auto& imu_state() const {return imu;}
};
std::array<float,4> orientation(double yaw, double pitch, double roll) {
    const double cy=std::cos(yaw/2),sy=std::sin(yaw/2);
    const double cp=std::cos(pitch/2),sp=std::sin(pitch/2);
    const double cr=std::cos(roll/2),sr=std::sin(roll/2);
    return {float(cy*cp*cr+sy*sp*sr),float(cy*cp*sr-sy*sp*cr),
            float(cy*sp*cr+sy*cp*sr),float(sy*cp*cr-cy*sp*sr)};
}
void control_checks() {
    g1_control::StartupStability gate;
    require(!gate.Update(true,0,.5),"stability cannot be ready on first quiet sample");
    require(!gate.Update(true,.49,.5),"stability window too short");
    require(gate.Update(true,.5,.5),"continuous stability should become ready");
    require(!gate.Update(false,.6,.5),"motion must invalidate readiness");
    require(!gate.Update(true,.7,.5),"motion must reset stable timer");
    require(gate.Update(true,1.21,.5),"new quiet window should become ready");
    gate.Reset();
    require(!gate.Update(true,2,.5),"explicit reset must clear stable timer");
    Telemetry state;
    std::array<float,29> pose{};
    require(g1_control::QuietPose(state,pose,.1,.2,.2),"zero state should be quiet");
    state.motors[28].velocity=.21;
    require(!g1_control::QuietPose(state,pose,.1,.2,.2),"last-joint velocity violation missed");
    state.motors[28].velocity=0;
    state.motors[7].position=.11;
    require(!g1_control::QuietPose(state,pose,.1,.2,.2),"pose error violation missed");
    state.motors[7].position=0;
    state.imu.omega={.15,.15,0};
    require(!g1_control::QuietPose(state,pose,.1,.2,.2),"gyro norm must be checked, not each component");
    state.imu.omega={0,0,std::numeric_limits<float>::quiet_NaN()};
    require(!g1_control::QuietPose(state,pose,.1,.2,.2),"nonfinite gyro accepted");
    near(g1_control::SmoothBlend(0),0,0,"blend start");
    near(g1_control::SmoothBlend(1),1,0,"blend end");
    near(g1_control::SmoothBlend(.5),.5,1e-12,"blend midpoint");
    near(g1_control::SmoothBlendRate(0,1),0,0,"blend start derivative");
    near(g1_control::SmoothBlendRate(1,1),0,0,"blend end derivative");
    near(g1_control::SmoothBlendRate(.5,2),.9375,1e-12,"blend derivative includes duration");
    g1_motion::Target previous,desired;
    desired.position.fill(1);
    desired.velocity.fill(50);
    std::array<float,29> vmax,amax;
    for (int i=0;i<29;++i) {vmax[i]=1+i*.01f; amax[i]=2+i*.02f;}
    const auto limited=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (int i=0;i<29;++i) {
        near(limited.position[i],vmax[i]*.002,1e-7,"positive q slew");
        near(limited.velocity[i],amax[i]*.002,1e-7,"positive dq slew");
    }
    desired.position.fill(-1);desired.velocity.fill(-50);
    const auto negative=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (int i=0;i<29;++i) {
        near(negative.position[i],-vmax[i]*.002,1e-7,"negative q slew");
        near(negative.velocity[i],-amax[i]*.002,1e-7,"negative dq slew");
    }
    // A changing residual position is not itself a reference velocity command.
    // Fabricating dq=delta_q/dt here previously injected +/-vmax damping bias.
    desired.position.fill(1);desired.velocity.fill(0);
    const auto residual_only=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (float v:residual_only.velocity)
        near(v,0,0,"position clipping fabricated nonzero velocity feedforward");
    // Position motion and desired feedforward may have opposite signs. Preserve
    // the reference feedforward sign, scaled only by the applied position fraction.
    amax.fill(1000);
    desired.velocity.fill(-.5f);
    const auto opposite=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (int i=0;i<29;++i)
        near(opposite.velocity[i],-.5*vmax[i]*.002,1e-7,"clipped feedforward sign or fraction changed");
    desired.position.fill(-1);desired.velocity.fill(.5f);
    const auto opposite_negative=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (int i=0;i<29;++i)
        near(opposite_negative.velocity[i],.5*vmax[i]*.002,1e-7,"negative position step changed feedforward sign");
    desired.position.fill(.001f);desired.velocity.fill(-.2f);
    const auto unclipped=g1_control::LimitTargetChange(desired,previous,vmax,amax,.002);
    for (int i=0;i<29;++i) {
        near(unclipped.position[i],.001,1e-7,"unclipped residual position changed");
        near(unclipped.velocity[i],-.2,1e-7,"unclipped reference feedforward changed");
    }
}
void policy_checks(const std::string& config) {
    const auto cfg=YAML::LoadFile(config);
    const auto ids=g1_config::ReadArray<int,29>(cfg["joint_ids_map"]);
    const auto bounds=g1_config::ReadArray<float,29>(cfg["residual_bounds"]);
    const float scale=cfg["action_scale"].as<float>();
    const g1_motion::Reference reference(g1_config::ResolvePath(config,cfg["reference_path"].as<std::string>()));
    const auto& first=reference.At(0);
    const auto ref_rotation=g1_motion::Rotation(g1_motion::Reference::Quaternion(first));
    const double ref_yaw=std::atan2(ref_rotation[3],ref_rotation[0]);
    g1_claw_policy::Policy policy(config);
    g1_motion::State state;
    state.q=policy.DefaultDds();
    state.quaternion=orientation(.7,.12,-.16);
    state.omega={.04f,-.03f,.02f};
    g1_motion::EntryControl entry;
    entry.anchor=state.q;
    const auto initial=policy.StepControlled(state,entry);
    require(policy.Frame()==0 && !initial.reference_advancing,"takeover advanced reference");
    for (int i=0;i<29;++i) {
        near(initial.position[i],entry.anchor[i],1e-7,"first takeover target must equal hold target");
        near(initial.velocity[i],0,1e-7,"first takeover velocity must be zero");
    }
    const auto obs0=policy.Observation();
    require(obs0.size()==830,"wrong observation width");
    constexpr int current=4*166;
    const auto aligned=g1_motion::Rotation(orientation(ref_yaw,.12,-.16));
    int k=0;
    for (int index:{0,3,6,1,4,7}) near(obs0[current+3+k++],aligned[index],2e-6,"fixed heading alignment changed tilt");
    for (int i=0;i<3;++i) near(obs0[current+i],state.omega[i]*.25,1e-7,"heading alignment changed body gyro");
    // Send deliberately limited published targets. The next observation must use
    // their inverse residual actions, rather than the full previous network action.
    entry.have_applied=true;
    entry.applied.reference_frame=0;
    for (int i=0;i<29;++i)
        entry.applied.position[ids[i]]=first[i]+bounds[i]*std::tanh(.15f*scale/bounds[i]);
    state.dq[ids[0]]=.08;
    state.quaternion=orientation(.9,.12,-.16);
    entry.blend_progress=.5;
    policy.StepControlled(state,entry);
    const auto obs1=policy.Observation();
    require(policy.Frame()==0,"ongoing closed-loop inference must keep reference frozen");
    for (int i=0;i<29;++i) near(obs1[current+67+i],.15,2e-6,"previous applied target feedback mismatch");
    near(obs1[current+38],.004,1e-7,"joint velocity observation did not update");
    near(obs1[3*166+38],obs0[current+38],1e-7,"history was reset during takeover");
    const auto turned=g1_motion::Rotation(orientation(ref_yaw+.2,.12,-.16));
    k=0;
    for (int index:{0,3,6,1,4,7}) near(obs1[current+3+k++],turned[index],2e-6,"heading anchor changed after initialization");
    entry.blend_progress=1;
    const auto ready=policy.StepControlled(state,entry);
    require(ready.blend_complete && !ready.reference_advancing && policy.Frame()==0,"blend completion advanced reference implicitly");
    for (float v:ready.velocity) near(v,0,1e-7,"frozen reference must have zero reference velocity feedforward");
    entry.advance_reference=true;
    const auto running=policy.StepControlled(state,entry);
    require(running.reference_advancing && running.reference_frame==0 && policy.Frame()==1,"explicit advance not acknowledged");
    const auto next=policy.StepControlled(state,entry);
    require(next.reference_frame==1 && policy.Frame()==2,"reference must progress one frame per inference");
    policy.Reset();
    entry.advance_reference=false;entry.have_applied=false;entry.blend_progress=0;
    state.quaternion=orientation(-1.3,.12,-.16);
    policy.StepControlled(state,entry);
    require(policy.Frame()==0,"reset did not clear reference clock");
    k=0;
    for (int index:{0,3,6,1,4,7}) near(policy.Observation()[current+3+k++],aligned[index],2e-6,"reset did not rebuild heading alignment");
    for (int i=0;i<29;++i) near(policy.Observation()[current+67+i],0,1e-7,"reset did not clear action history");
}
void loaded_entry_checks(const std::string& config) {
    const auto cfg=YAML::LoadFile(config);
    const auto seed=g1_config::ReadArray<float,29>(cfg["entry_profile"]["action"]);
    g1_claw_policy::Policy policy(config);
    for (int i=0;i<29;++i) near(policy.Actions()[i],seed[i],0,"constructor did not seed the loaded action");
    g1_motion::State state;
    state.q=policy.DefaultDds();
    state.quaternion=orientation(.7,.12,-.16);
    state.omega={.04f,-.03f,.02f};
    const auto first=policy.Step(state);
    const auto first_observation=policy.Observation();
    const auto first_action=policy.Actions();
    constexpr int current=4*166;
    for (int i=0;i<29;++i)
        near(first_observation[current+67+i],seed[i],0,"first observation did not use the loaded seed");
    policy.Step(state);
    for (int i=0;i<29;++i)
        near(policy.Observation()[current+67+i],first_action[i],0,"history did not use the mixed applied action");
    for (int i=0;i<20;++i) policy.Step(state);
    policy.Reset();
    require(policy.Frame()==0,"loaded reset did not restore the reference clock");
    for (int i=0;i<29;++i) near(policy.Actions()[i],seed[i],0,"loaded reset did not restore the action seed");
    const auto repeated=policy.Step(state);
    require(policy.Observation()==first_observation,"loaded reset did not restore the first observation/history");
    require(policy.Actions()==first_action,"loaded reset did not restore the first action blend step");
    require(repeated.position==first.position && repeated.velocity==first.velocity,
            "loaded reset did not restore deterministic first targets");
    bool rejected=false;
    try {policy.StepControlled(state,{});} catch(const std::runtime_error&) {rejected=true;}
    require(rejected,"loaded profile accepted the unsupported frozen-reference path");
}
}
int main(int argc,char** argv) {
    try {
        if (argc!=2) throw std::runtime_error("Expected claw configuration path");
        control_checks();
        if (YAML::LoadFile(argv[1])["entry_profile"]) {
            loaded_entry_checks(argv[1]);
            std::cout<<"Claw loaded entry: action seed, mixed-action feedback, reset replay and frozen-path rejection passed\n";
            return 0;
        }
        policy_checks(argv[1]);
        std::cout<<"Claw takeover: stable gate, slew, closed-loop frozen reference, applied-action feedback and yaw alignment passed\n";
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
