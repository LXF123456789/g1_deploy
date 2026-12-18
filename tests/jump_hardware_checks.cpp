// Exercise the configuration path without constructing DDS or a controller.
#include "../common/src/g1_motion_controller.cpp"
#include "g1_jump_policy.h"
#include <functional>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected jump config");
        const auto original = YAML::LoadFile(argv[1]);
        g1_jump_policy::Policy policy(argv[1]);
        auto load = [&](const YAML::Node& cfg) {
            return g1_motion_app::LoadHardwareLimits(cfg, LoadConfig(cfg), &policy);
        };
        for (bool ready : {false, true}) for (bool diagnostic : {false, true}) {
            auto cfg = YAML::Clone(original);
            cfg["hardware_ready"] = ready;
            cfg["diagnostic_training"] = diagnostic;
            cfg["training_reference_eligible"] = false;
            if (!load(cfg)->limit_target_position)
                throw std::runtime_error("Target protection disabled");
        }
        auto rejected = [&](const std::function<void(YAML::Node&)>& change, const std::string& expected) {
            auto cfg = YAML::Clone(original);
            change(cfg);
            try { (void)load(cfg); }
            catch (const std::runtime_error& e) {
                if (std::string(e.what()).find(expected) != std::string::npos) return;
                throw;
            }
            throw std::runtime_error("Invalid hardware config accepted: " + expected);
        };
        rejected([](auto& cfg) {cfg.remove("hardware");}, "no commissioned hardware limits");
        rejected([](auto& cfg) {cfg["hardware"]["state_timeout_ms"]=1000;}, "outside supported range");
        rejected([](auto& cfg) {cfg["hardware"]["joint_lower"][0]=-2.;}, "differ from the jump execution contract");
        rejected([](auto& cfg) {
            cfg.remove("jump_policy_hold"); cfg["policy_type"]="claw"; cfg["diagnostic_training"]=true;
        }, "simulation candidate");
        std::cout << "Hardware configuration checks passed; no DDS connection or motor output.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
