#include "g1_jump_options.h"
#include <iostream>
namespace g1_jump_app {
Options ParseOptions(int argc, char** argv) {
    return g1_motion_app::ParseOptions(argc,argv,G1_MOTION_DEFAULT_CONFIG);
}
void PrintUsage(const std::string& program) {
    g1_motion_app::PrintUsage(program);
    std::cout << "Read-only: add --observe-j to compare live joints and IMU with the hold pose. No commands.\n";
    std::cout << "C2 jump: R/A enters policy hold. Keyboard J triggers one jump; no stability wait or simulator acknowledgement.\n";
}
}
