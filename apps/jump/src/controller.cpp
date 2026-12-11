#include "g1_jump_controller.h"
#include "g1_jump_policy.h"
namespace g1_jump_app {
int RunController(const Options& options) {
    return g1_motion_app::RunController(options,[](const std::string& path) {
        return std::make_unique<g1_jump_policy::Policy>(path);
    });
}
}
