#include "g1_claw_controller.h"
#include "g1_claw_policy.h"
namespace g1_claw_app {
int RunController(const Options& options) {
    return g1_motion_app::RunController(options,[](const std::string& path) {
        return std::make_unique<g1_claw_policy::Policy>(path);
    });
}
}
