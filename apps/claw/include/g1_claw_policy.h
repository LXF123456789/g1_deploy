#pragma once
#include "g1_motion_policy.h"
#include "g1_control_targets.h"

namespace g1_claw_policy {
class Policy final : public g1_motion::Policy {
public:
    explicit Policy(const std::string& path) : g1_motion::Policy(path,"claw") {
        bounds_=g1_config::ReadArray<float,29>(cfg_["residual_bounds"]);
        lower_=g1_config::ReadArray<float,29>(cfg_["joint_lower"]);
        upper_=g1_config::ReadArray<float,29>(cfg_["joint_upper"]);
        scale_=cfg_["action_scale"].as<float>();
        if (!std::isfinite(scale_) || scale_<=0) throw std::runtime_error("Invalid residual scale");
        for (int i=0;i<29;++i) if (bounds_[i]<=0 || lower_[i]>=upper_[i]) throw std::runtime_error("Invalid residual/joint bounds");
        feedforward_=cfg_["velocity_feedforward"].as<bool>();
        ValidateNetwork(830,false);
    }
    void Reset() override {
        g1_motion::Policy::Reset();
        heading_ready_=false;
    }
    g1_motion::Target Step(const g1_motion::State& state) override {return StepImpl(state,nullptr);}
    g1_motion::Target StepControlled(const g1_motion::State& state, const g1_motion::EntryControl& entry) override {
        return StepImpl(state,&entry);
    }
    const char* Interface() const override {return "claw: [1,830] -> actions [1,29], 5 x 166 time history";}
private:
    g1_motion::Target StepImpl(const g1_motion::State& state, const g1_motion::EntryControl* entry) {
        const auto& ref=reference_.At(frame_);
        auto rotation=g1_motion::Rotation(state.quaternion);
        const auto ref_rotation=g1_motion::Rotation(g1_motion::Reference::Quaternion(ref));
        if (entry) {
            if (!heading_ready_) {
                const auto first=g1_motion::Rotation(g1_motion::Reference::Quaternion(reference_.At(0)));
                heading_offset_=entry->align_heading ?
                    std::atan2(first[3],first[0])-std::atan2(rotation[3],rotation[0]) : 0.f;
                heading_ready_=true;
            }
            // Fixed world-frame yaw change only. Roll/pitch and body-frame omega are retained.
            const float c=std::cos(heading_offset_),s=std::sin(heading_offset_);
            for (int col=0;col<3;++col) {
                const float x=rotation[col], y=rotation[3+col];
                rotation[col]=c*x-s*y;
                rotation[3+col]=s*x+c*y;
            }
            if (entry->have_applied) {
                const auto& previous_ref=reference_.At(entry->applied.reference_frame);
                for (int i=0;i<29;++i) {
                    const float residual=(entry->applied.position[ids_[i]]-previous_ref[i])/bounds_[i];
                    last_action_[i]=std::clamp(bounds_[i]/scale_*
                        std::atanh(std::clamp(residual,-.999999f,.999999f)),-10.f,10.f);
                }
            }
        }
        std::vector<float> sample;
        sample.reserve(166);
        for (float v:state.omega) sample.push_back(v*.25f);
        for (int i:{0,3,6,1,4,7}) sample.push_back(rotation[i]); // columns concatenated
        for (int i=0;i<29;++i) sample.push_back(state.q[ids_[i]]-default_[i]);
        for (int i=0;i<29;++i) sample.push_back(state.dq[ids_[i]]*.05f);
        sample.insert(sample.end(),last_action_.begin(),last_action_.end());
        for (int i=62;i<65;++i) sample.push_back(ref[i]*2.f);
        for (int i=65;i<68;++i) sample.push_back(ref[i]*.25f);
        for (int i:{0,3,6,1,4,7}) sample.push_back(ref_rotation[i]);
        for (int i=0;i<29;++i) sample.push_back(ref[i]-default_[i]);
        for (int i=29;i<58;++i) sample.push_back(ref[i]*.05f);
        Push(sample,5);
        observation_.clear();
        for (const auto& row:history_) for (float v:row) observation_.push_back(std::clamp(v,-100.f,100.f));
        const auto actions=Predict();
        g1_motion::Target target;
        target.reference_frame=frame_;
        target.reference_advancing=!entry || entry->advance_reference;
        target.blend_complete=!entry || entry->blend_progress>=1;
        const double blend=entry ? g1_control::SmoothBlend(entry->blend_progress) : 1;
        const double rate=entry ? g1_control::SmoothBlendRate(entry->blend_progress,entry->blend_seconds) : 0;
        for (int i=0;i<29;++i) {
            last_action_[i]=std::clamp(actions[i],-10.f,10.f);
            const int motor=ids_[i];
            const float full=std::clamp(ref[i]+bounds_[i]*std::tanh(last_action_[i]*scale_/bounds_[i]),lower_[i],upper_[i]);
            const float anchor=entry ? entry->anchor[motor] : full;
            target.position[motor]=anchor+blend*(full-anchor);
            target.velocity[motor]=rate*(full-anchor)+
                (feedforward_ && target.reference_advancing ? blend*ref[i+29] : 0.f);
        }
        if (target.reference_advancing) frame_=std::min(frame_+1,reference_.Size()-1);
        return ValidateTarget(target);
    }
    g1_motion::Joints bounds_{}, lower_{}, upper_{};
    float scale_=.25f;
    bool feedforward_=true;
    bool heading_ready_=false;
    float heading_offset_=0;
};
} // namespace g1_claw_policy
