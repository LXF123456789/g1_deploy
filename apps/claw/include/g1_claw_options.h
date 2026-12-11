#pragma once
#include "g1_motion_controller.h"
namespace g1_claw_app {
using Options=g1_motion_app::Options;
using Mode=g1_motion_app::Mode;
Options ParseOptions(int argc, char** argv);
void PrintUsage(const std::string& program);
}
