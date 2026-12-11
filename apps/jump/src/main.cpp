#include "g1_jump_options.h"
#include "g1_jump_controller.h"
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const auto options = g1_jump_app::ParseOptions(argc, argv);
        if (options.mode == g1_jump_app::Mode::Help) {
            g1_jump_app::PrintUsage(options.program);
            return options.help_exit_code;
        }
        return g1_jump_app::RunController(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
