#include "g1_claw_options.h"
#include "g1_claw_controller.h"
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const auto options = g1_claw_app::ParseOptions(argc, argv);
        if (options.mode == g1_claw_app::Mode::Help) {
            g1_claw_app::PrintUsage(options.program);
            return options.help_exit_code;
        }
        return g1_claw_app::RunController(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
