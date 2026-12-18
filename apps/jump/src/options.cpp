#include "g1_jump_options.h"
#include <iostream>
namespace g1_jump_app {
Options ParseOptions(int argc, char** argv) {
    return g1_motion_app::ParseOptions(argc,argv,G1_MOTION_DEFAULT_CONFIG);
}
void PrintUsage(const std::string& program) {
    g1_motion_app::PrintUsage(program);
    std::cout << "C2 jump simulation: R/A holds the starting reference. After Jump hold ready, keyboard J triggers one jump.\n";
}
}
