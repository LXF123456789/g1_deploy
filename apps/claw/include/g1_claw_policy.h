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
        LoadEntryProfile();
        Reset();
    }
    void Reset() override {
        g1_motion::Policy::Reset();
        heading_ready_=false;
        entry_steps_=0;
        if (has_entry_profile_) last_action_=hold_action_;
    }
    g1_motion::Target Step(const g1_motion::State& state) override {return StepImpl(state,nullptr);}
    g1_motion::Target StepControlled(const g1_motion::State& state, const g1_motion::EntryControl& entry) override {
        if (has_entry_profile_)
            throw std::runtime_error("V11 entry_profile cannot use frozen-reference takeover");
        return StepImpl(state,&entry);
    }
    const char* Interface() const override {return "claw: [1,830] -> actions [1,29], 5 x 166 time history";}
private:
    template<std::size_t N>
    static void RequireUnitQuaternion(const std::array<float,N>& value, std::size_t offset=0) {
        double norm2=0;
        for (std::size_t i=offset;i<offset+4;++i) norm2+=double(value[i])*value[i];
        if (std::abs(std::sqrt(norm2)-1)>1e-4)
            throw std::runtime_error("Invalid V11 entry_profile quaternion");
    }

    void LoadEntryProfile() {
        const auto profile=cfg_["entry_profile"];
        if (!profile || profile.IsNull()) return;
        if (!profile.IsMap() || profile["schema"].as<int>()!=1 ||
            profile["joint_names"].as<std::vector<std::string>>() != cfg_["joint_names"].as<std::vector<std::string>>())
            throw std::runtime_error("V11 entry_profile schema or joint order mismatch");
        if (cfg_["startup"] && cfg_["startup"]["mode"].as<std::string>("compatible")=="frozen_reference")
            throw std::runtime_error("V11 entry_profile cannot use frozen-reference takeover");
        const double control_dt=profile["control_dt"].as<double>();
        const double physics_dt=cfg_["physics_dt"].as<double>();
        entry_blend_seconds_=profile["blend_s"].as<double>();
        if (!std::isfinite(control_dt) || std::abs(control_dt-.02)>1e-7 || std::abs(control_dt-dt)>1e-7 ||
            !std::isfinite(physics_dt) || std::abs(physics_dt-.005)>1e-7 ||
            !std::isfinite(entry_blend_seconds_) || entry_blend_seconds_<.1 || entry_blend_seconds_>1)
            throw std::runtime_error("Invalid V11 entry_profile timing");
        const auto pose=g1_config::ReadArray<float,29>(profile["pose"]);
        hold_action_=g1_config::ReadArray<float,29>(profile["action"]);
        const auto target=g1_config::ReadArray<float,29>(profile["target"]);
        const auto reference=g1_config::ReadArray<float,29>(profile["reference"]);
        g1_config::ReadArray<float,3>(profile["position"]);
        RequireUnitQuaternion(g1_config::ReadArray<float,4>(profile["orientation"]));
        RequireUnitQuaternion(g1_config::ReadArray<float,4>(profile["torso_quat"]));
        const auto handoff=profile["handoff"];
        const auto handoff_q=g1_config::ReadArray<float,29>(handoff["q"]);
        const auto handoff_root=g1_config::ReadArray<float,7>(handoff["root"]);
        const auto loads=g1_config::ReadArray<float,2>(handoff["load_n"]);
        RequireUnitQuaternion(handoff_root,3);
        if (loads[0]<=60 || loads[1]<=60)
            throw std::runtime_error("V11 entry_profile handoff has insufficient foot load");
        const auto& first=reference_.At(0);
        for (int i=0;i<29;++i) {
            const float mapped=std::clamp(reference[i]+bounds_[i]*std::tanh(hold_action_[i]*scale_/bounds_[i]),lower_[i],upper_[i]);
            if (std::abs(hold_action_[i])>3.01f || std::abs(reference[i]-first[i])>1e-5f ||
                std::abs(mapped-target[i])>1e-5f || target[i]<lower_[i]-1e-6f || target[i]>upper_[i]+1e-6f ||
                pose[i]<lower_[i]-1e-6f || pose[i]>upper_[i]+1e-6f ||
                handoff_q[i]<lower_[i]-1e-6f || handoff_q[i]>upper_[i]+1e-6f ||
                std::abs(handoff_q[i]-pose[i])>=.04f)
                throw std::runtime_error("V11 entry_profile reference, action mapping or pose limits mismatch");
        }
        // The learned action ramp belongs to the initial static HOLD. A
        // truncated/different reference must not silently skip that contract.
        const auto required=static_cast<std::size_t>(std::ceil(entry_blend_seconds_/dt));
        if (reference_.Size()<required)
            throw std::runtime_error("V11 entry_profile requires an initial HOLD reference");
        for (std::size_t i=0;i<required;++i)
            if (reference_.At(i)[71]!=0)
                throw std::runtime_error("V11 entry_profile requires an initial HOLD reference");
        has_entry_profile_=true;
    }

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
        double action_progress=1;
        if (has_entry_profile_ && ref[71]==0)
            action_progress=std::min(1.,double(++entry_steps_)*dt/entry_blend_seconds_);
        const float action_blend=static_cast<float>(g1_control::SmoothBlend(action_progress));
        for (int i=0;i<29;++i) {
            last_action_[i]=std::clamp(actions[i],-10.f,10.f);
            if (has_entry_profile_ && action_progress<1)
                last_action_[i]=hold_action_[i]+action_blend*(last_action_[i]-hold_action_[i]);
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
    bool has_entry_profile_=false;
    g1_motion::Joints hold_action_{};
    std::size_t entry_steps_=0;
    double entry_blend_seconds_=.32;
};
} // namespace g1_claw_policy
