#pragma once

#include "g1_config_utils.h"
#include "g1_joint_mapping.h"
#include "g1_onnx_utils.h"
#include <fstream>
#include <memory>
#include <vector>

namespace g1_motion {
using Joints = std::array<float, 29>;
struct State {
    Joints q{}, dq{}; // DDS motor order
    std::array<float, 4> quaternion{1, 0, 0, 0}; // pelvis orientation, WXYZ
    std::array<float, 3> omega{}; // pelvis angular velocity in body coordinates
};
struct Target {
    Joints position{}, velocity{};
    std::size_t reference_frame=0;
    bool reference_advancing=false;
    bool blend_complete=false;
};

// Value snapshot passed through the inference mailbox; policy state stays worker-owned.
struct EntryControl {
    Target applied{};
    Joints anchor{};
    bool have_applied=false, advance_reference=false, align_heading=true;
    double blend_progress=0, blend_seconds=1;
};

// Row-major rotation matrix, used by both policies with different rot6d packing.
inline std::array<float, 9> Rotation(const std::array<float, 4>& q) {
    float norm = 0;
    for (float v : q) norm += v * v;
    if (!std::isfinite(norm) || norm < 1e-8f) throw std::runtime_error("Invalid pelvis quaternion");
    const float s = 1 / std::sqrt(norm), w=q[0]*s, x=q[1]*s, y=q[2]*s, z=q[3]*s;
    return {1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)};
}

class Reference {
public:
    static constexpr std::size_t width = 72;
    using Row = std::array<float, width>; // q29,dq29,quat4,lin3,ang3,pos3,phase1
    explicit Reference(const std::string& path) {
        std::ifstream stream(path, std::ios::binary);
        char magic[8]{};
        uint32_t count=0, columns=0;
        stream.read(magic, 8);
        stream.read(reinterpret_cast<char*>(&count), 4);
        stream.read(reinterpret_cast<char*>(&columns), 4);
        if (!stream || std::string(magic, 8) != "G1REF001" || columns != width || count < 2 || count > 1000000)
            throw std::runtime_error("Invalid motion reference header: " + path);
        rows_.resize(count);
        stream.read(reinterpret_cast<char*>(rows_.data()), count * sizeof(Row));
        if (!stream || stream.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Invalid motion reference size: " + path);
        for (const auto& row : rows_) {
            for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Non-finite motion reference");
            Rotation(Quaternion(row));
        }
    }
    static std::array<float, 4> Quaternion(const Row& row) {return {row[58],row[59],row[60],row[61]};}
    const Row& At(std::size_t frame) const {return rows_[std::min(frame, rows_.size()-1)];}
    std::size_t Size() const {return rows_.size();}
private:
    std::vector<Row> rows_;
};

// Inference thread owns the reference clock, observation history and action feedback.
class Policy {
public:
    explicit Policy(const std::string& path, const std::string& expected_type)
        : cfg_(YAML::LoadFile(path)), env_(ORT_LOGGING_LEVEL_WARNING, "g1_motion"),
          reference_(g1_config::ResolvePath(path, cfg_["reference_path"].as<std::string>())) {
        if (cfg_["policy_type"].as<std::string>() != expected_type) throw std::runtime_error("Wrong motion policy configuration");
        ids_ = g1_config::ReadArray<int,29>(cfg_["joint_ids_map"]);
        g1_joints::ValidatePermutation(ids_);
        if (g1_joints::FromNames(cfg_["joint_names"].as<std::vector<std::string>>()) != ids_)
            throw std::runtime_error("Policy joint names and mapping disagree");
        default_ = g1_config::ReadArray<float,29>(cfg_["default_joint_pos"]);
        reset_ = g1_config::ReadArray<float,29>(cfg_["reset_joint_pos"]);
        kp = g1_config::ReadArray<float,29>(cfg_["stiffness"]);
        kd = g1_config::ReadArray<float,29>(cfg_["damping"]);
        for (int i=0;i<29;++i) if (kp[i] < 0 || kd[i] < 0) throw std::runtime_error("Negative motion PD gain");
        dt = cfg_["step_dt"].as<double>();
        if (!std::isfinite(dt) || dt < .002 || dt > .1) throw std::runtime_error("Invalid motion policy period");
        if (cfg_["reference_frames"].as<std::size_t>() != reference_.Size()) throw std::runtime_error("Reference frame count mismatch");
        const auto model = g1_config::ResolvePath(path, cfg_["policy_path"].as<std::string>());
        auto options = g1_onnx::CpuSessionOptions();
        session_ = std::make_unique<Ort::Session>(env_, model.c_str(), options);
    }
    virtual ~Policy() = default;
    virtual Target Step(const State& state) = 0;
    virtual Target StepControlled(const State& state, const EntryControl&) {return Step(state);}
    virtual void Reset() {frame_=0; history_.clear(); last_action_.fill(0);}
    virtual const char* Interface() const = 0;
    virtual bool HasPositionExecutionContract() const {return false;}
    Joints DefaultDds() const {return g1_joints::ToMotorOrder(reset_, ids_);}
    const std::vector<float>& Observation() const {return observation_;}
    const Joints& Actions() const {return last_action_;}
    std::size_t Frame() const {return frame_;}
    std::size_t ReferenceFrames() const {return reference_.Size();}
    Joints kp{}, kd{};
    double dt = .02;
protected:
    void ValidateNetwork(int width, bool with_time) {
        if (session_->GetInputCount() != (with_time ? 2u : 1u)) throw std::runtime_error("Wrong motion ONNX input count");
        bool obs_found=false, time_found=false, action_found=false;
        for (std::size_t i=0;i<session_->GetInputCount();++i) {
            const auto name=g1_onnx::TensorName(*session_,true,i);
            const auto shape=g1_onnx::TensorShape(*session_,true,i);
            const int expected = name == "time_step" && with_time ? 1 : width;
            if (shape.size()!=2 || (shape[0]!=1 && shape[0]!=-1) || shape[1]!=expected)
                throw std::runtime_error("Incompatible motion ONNX input shape");
            if (name=="time_step" && with_time) time_found=true;
            else if (!obs_found) {input_name_=name; obs_found=true;}
            else throw std::runtime_error("Unexpected motion ONNX input name");
        }
        for (std::size_t i=0;i<session_->GetOutputCount();++i) {
            if (g1_onnx::TensorName(*session_,false,i)!="actions") continue;
            const auto shape=g1_onnx::TensorShape(*session_,false,i);
            action_found = shape.size()==2 && (shape[0]==1 || shape[0]==-1) && shape[1]==29;
        }
        if (!obs_found || time_found!=with_time || !action_found) throw std::runtime_error("Invalid motion ONNX interface");
    }
    Joints Predict(bool with_time=false) {
        for (float v:observation_) if (!std::isfinite(v)) throw std::runtime_error("Non-finite motion observation");
        std::vector<g1_onnx::InputTensor> inputs{{input_name_.c_str(), observation_.data(), observation_.size(), {1,static_cast<int64_t>(observation_.size())}}};
        float time=static_cast<float>(frame_);
        if (with_time) inputs.push_back({"time_step", &time, 1, {1,1}});
        return g1_onnx::Run<29>(*session_,inputs,"actions");
    }
    static Target ValidateTarget(const Target& target) {
        for (int i=0;i<29;++i)
            if (!std::isfinite(target.position[i]) || !std::isfinite(target.velocity[i]))
                throw std::runtime_error("Non-finite motion target");
        return target;
    }
    void Push(const std::vector<float>& sample, std::size_t length) {
        if (history_.empty()) history_.assign(length,sample);
        else {std::rotate(history_.begin(),history_.begin()+1,history_.end()); history_.back()=sample;}
    }
    YAML::Node cfg_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    Reference reference_;
    std::array<int,29> ids_{};
    Joints default_{}, reset_{}, last_action_{};
    std::size_t frame_=0;
    std::vector<std::vector<float>> history_;
    std::vector<float> observation_;
    std::string input_name_;
};
} // namespace g1_motion
