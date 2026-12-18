#pragma once
#include <cstdint>

namespace g1_motion_session {
// Simulation-only LowCmd reserve fields: [app tag, phase, session low, session high].
// Never put these fields on the hardware command channel.
inline constexpr uint32_t kClaw = 0x434c4157;
inline constexpr uint32_t kJump = 0x4a554d50;
// V11 simulation LowState reserve: [tag, status, session low, session high].
// status 0: preparing/releasing; 2: release finished; 1: free support verified.
inline constexpr uint32_t kLoadedReady = 0x56313148;
// New tag and phases prevent old jump-stance binaries from auto-starting at R.
// LowState reserve: [tag, diagnostic stability, session low, session high].
// The diagnostic flag does not gate operator J in the controller.
inline constexpr uint32_t kJumpHoldReady = 0x4a484c44;
enum Phase : uint32_t { Preparing = 1, Running = 2, Stopped = 3, TakingOver = 4, LoadedHold = 5,
                        Releasing = 6, JumpReset = 9, JumpEntry = 10, JumpHold = 11 };
}
