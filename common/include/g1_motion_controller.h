#pragma once
#include "g1_control_options.h"
#include "g1_motion_policy.h"
#include <functional>

namespace g1_motion_app {
enum class Mode { Control, ReadOnly, CheckPolicy, CheckJoystick, Help };
struct Options : g1_control::RuntimeOptions {
    Mode mode=Mode::Control;
    bool observe_jump=false;
    std::string program, joystick, state_input, trace;
    int help_exit_code=0, check_steps=1;
};
using PolicyFactory=std::function<std::unique_ptr<g1_motion::Policy>(const std::string&)>;
Options ParseOptions(int argc, char** argv, const std::string& default_config);
void PrintUsage(const std::string& program);
int RunController(const Options& options, const PolicyFactory& factory);
} // namespace g1_motion_app
