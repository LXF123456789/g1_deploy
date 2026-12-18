#pragma once
#include "g1_motion_policy.h"
#include "g1_position_contract.h"
#include "g1_sha256.h"

namespace g1_jump_policy {
class Policy final : public g1_motion::Policy {
public:
    explicit Policy(const std::string& path) : g1_motion::Policy(path,"jump") {
        scale_=g1_config::ReadArray<float,29>(cfg_["action_scale"]);
        length_=cfg_["history_length"].as<int>();
        if (length_<1 || length_>100) throw std::runtime_error("Invalid jump history length");
        for (float v:scale_) if (v<=0) throw std::runtime_error("Invalid jump action scale");
        if(cfg_["execution_contract"]){
            if(!cfg_["execution_contract_canonical_json"]||!cfg_["execution_contract_sha256"]||
               cfg_["command_processing"].as<std::string>()!="safe_box_then_rate_canonical_v1")
                throw std::runtime_error("Incomplete jump execution contract");
            const auto canonical=cfg_["execution_contract_canonical_json"].as<std::string>();
            const auto digest=cfg_["execution_contract_sha256"].as<std::string>();
            if(g1_integrity::Sha256(canonical)!=digest ||
               cfg_["execution_contract"]["sha256"].as<std::string>()!=digest)
                throw std::runtime_error("Jump execution contract checksum mismatch");
            const auto c=YAML::Load(canonical);
            if(c["schema"].as<std::string>()!="g1_position_execution_v1" ||
               c["dq_target"].as<std::string>()!="zero" || c["tau_ff"].as<std::string>()!="zero" ||
               c["joint_names"].as<std::vector<std::string>>()!=cfg_["joint_names"].as<std::vector<std::string>>())
                throw std::runtime_error("Unsupported jump execution contract");
            contract_.lower=g1_config::ReadArray<double,29>(c["q_target_lower"]);
            contract_.upper=g1_config::ReadArray<double,29>(c["q_target_upper"]);
            contract_.rate=g1_config::ReadArray<double,29>(c["max_target_rate"]);
            contract_.offset=g1_config::ReadArray<double,29>(c["position_offset"]);
            contract_.scale=g1_config::ReadArray<double,29>(c["action_scale"]);
            contract_.dt=c["control_dt_s"].as<double>(); contract_.Validate();
            if(std::abs(contract_.dt-dt)>1e-10 ||
               std::abs(c["physics_dt_s"].as<double>()-cfg_["physics_dt"].as<double>())>1e-10 ||
               c["command_delay_steps"].as<int>()!=cfg_["command_delay_steps"].as<int>())
                throw std::runtime_error("Jump execution timing differs from contract");
            const auto ck=g1_config::ReadArray<double,29>(c["kp"]),cd=g1_config::ReadArray<double,29>(c["kd"]);
            const auto ce=g1_config::ReadArray<double,29>(c["effort_limit"]);
            const auto cap=g1_config::ReadArray<double,29>(cfg_["effort_limit"]);
            const auto ml=g1_config::ReadArray<double,29>(c["q_mechanical_lower"]);
            const auto mh=g1_config::ReadArray<double,29>(c["q_mechanical_upper"]);
            const auto sl=g1_config::ReadArray<double,29>(c["q_state_lower"]);
            const auto sh=g1_config::ReadArray<double,29>(c["q_state_upper"]);
            auto same=[](double a,double b){return std::abs(a-b)<=1e-6*std::max(1.,std::abs(a));};
            for(int i=0;i<29;++i){
                if(!same(ck[i],kp[ids_[i]])||!same(cd[i],kd[ids_[i]])||!same(ce[i],cap[ids_[i]])||
                   !same(contract_.offset[i],default_[i])||!same(contract_.offset[i],reset_[i])||!same(contract_.scale[i],scale_[i])||
                   ck[i]<=0||cd[i]<0||ce[i]<=0||sl[i]>=sh[i]||sl[i]<ml[i]||sh[i]>mh[i]||
                   contract_.lower[i]<ml[i]||contract_.upper[i]>mh[i]||reset_[i]<sl[i]||reset_[i]>sh[i])
                    throw std::runtime_error("Jump actuator configuration differs from contract");
            }
            contracted_=true;
        } else if(cfg_["execution_contract_sha256"]){
            throw std::runtime_error("Missing jump execution contract body");
        }
        if (const auto hold=cfg_["jump_policy_hold"]) {
            hold_frame_=hold["frame"].as<std::size_t>();
            if (!contracted_ || !hold_frame_ || hold_frame_>=reference_.Size()-1)
                throw std::runtime_error("Invalid jump policy hold frame or missing contract");
            // No dynamic clip segment may run before J.
            for (std::size_t f=0; f<=hold_frame_; ++f) {
                const auto& row=reference_.At(f);
                for (int i=0; i<29; ++i)
                    if (std::abs(row[i]-reset_[i])>1e-5 || std::abs(row[29+i])>1e-5)
                        throw std::runtime_error("Jump hold must be in the quiet reset prefix");
                for (int i=58; i<71; ++i)
                    if (std::abs(row[i]-reference_.At(0)[i])>1e-5)
                        throw std::runtime_error("Moving root in jump hold prefix");
            }
        }
        ValidateNetwork(93*length_+640,true);
        Reset();
    }
    void Reset() override {g1_motion::Policy::Reset(); frame_=1; held_=false;}
    g1_motion::Target Step(const g1_motion::State& state) override {
        // Offline check/replay follows the original clock without an operator.
        return Infer(state, true);
    }
    g1_motion::Target StepControlled(const g1_motion::State& state, const g1_motion::EntryControl& entry) override {
        return Infer(state, entry.advance_reference);
    }
    const char* Interface() const override {return contracted_?
        "jump: safe_box_then_rate_canonical_v1; bounded targets do not certify state or torque feasibility":
        "jump: legacy diagnostic motion graph; no contracted target safety";}
    bool HasPositionExecutionContract() const override {return contracted_;}
private:
    g1_motion::Target Infer(const g1_motion::State& state, bool advance) {
        if (!advance && (!hold_frame_ || frame_>hold_frame_))
            throw std::runtime_error("Jump hold outside commissioned prefix");
        // J resumes at the successor of the last held frame. Never reinitialize
        // the measured history, previous action or command guard on this edge.
        if (advance && held_) ++frame_;
        held_=!advance && frame_==hold_frame_;
        const auto rotation=g1_motion::Rotation(state.quaternion);
        std::vector<float> sample{-rotation[6],-rotation[7],-rotation[8]};
        sample.insert(sample.end(),state.omega.begin(),state.omega.end());
        for (int i=0;i<29;++i) sample.push_back(state.q[ids_[i]]-default_[i]);
        for (int i=0;i<29;++i) sample.push_back(state.dq[ids_[i]]);
        sample.insert(sample.end(),last_action_.begin(),last_action_.end());
        Push(sample,length_);
        observation_.clear();
        int offset=0;
        for (int width:{3,3,29,29,29}) {
            for (const auto& row:history_) observation_.insert(observation_.end(),row.begin()+offset,row.begin()+offset+width);
            offset+=width;
        }
        // C2 identifies its phase using this whole window. Hold its origin,
        // never replace the ten distinct goal slots with ten identical rows.
        for (int k=0;k<10;++k) {
            const auto& ref=reference_.At(frame_+k*5);
            observation_.insert(observation_.end(),ref.begin(),ref.begin()+58);
        }
        for (int k=0;k<10;++k) {
            const auto ref_rotation=g1_motion::Rotation(g1_motion::Reference::Quaternion(reference_.At(frame_+k*5)));
            for (int row=0;row<3;++row) for (int col=0;col<2;++col) {
                float v=0;
                for (int j=0;j<3;++j) v+=rotation[j*3+row]*ref_rotation[j*3+col];
                observation_.push_back(v); // first two columns flattened row by row
            }
        }
        const auto proposed=Predict(true); // graph may already contain the same bounded transform
        last_action_=contracted_?contract_.Process(proposed,last_action_):proposed;
        g1_motion::Target target;
        for (int i=0;i<29;++i) target.position[ids_[i]]=default_[i]+scale_[i]*last_action_[i];
        target.reference_frame=frame_;
        target.reference_advancing=advance;
        if (!held_) frame_=std::min(frame_+1,reference_.Size()-1);
        return ValidateTarget(target);
    }
    g1_position_contract::Transform<29> contract_{};
    bool contracted_=false;
    std::size_t hold_frame_=0;
    bool held_=false;
    g1_motion::Joints scale_{};
    int length_=4;
};
} // namespace g1_jump_policy
