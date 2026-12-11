#pragma once
#include <cstdint>

namespace g1_motion_session {
// Simulation-only LowCmd reserve fields: [app tag, phase, session low, session high].
// Never put these fields on the hardware command channel.
inline constexpr uint32_t kClaw = 0x434c4157;
inline constexpr uint32_t kJump = 0x4a554d50;
enum Phase : uint32_t { Preparing = 1, Running = 2, Stopped = 3, TakingOver = 4 };
}
