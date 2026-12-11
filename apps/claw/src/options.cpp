#include "g1_claw_options.h"
namespace g1_claw_app {
Options ParseOptions(int argc, char** argv) {
    return g1_motion_app::ParseOptions(argc,argv,G1_MOTION_DEFAULT_CONFIG);
}
void PrintUsage(const std::string& program) {g1_motion_app::PrintUsage(program);}
}
