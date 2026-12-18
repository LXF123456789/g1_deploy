"""Synthetic LowState on fixed loopback domain 97, with no simulated readiness.

Joint and gyro speeds exceed the old J thresholds. Positions stay at the reset
pose. This fixture tests message handling only and has no physics or hardware.
"""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_motion_limits import prepare_runtime
prepare_runtime(__file__)

from unitree_sdk2py.core import channel
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_

cfg = json.loads((ROOT / "apps/jump/config/g1_jump.json").read_text())
channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
    "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>")
ChannelFactoryInitialize(97, "lo")
publisher = ChannelPublisher("rt/lowstate", LowState_)
publisher.Init()
subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
seen = False


def receive(cmd):
    global seen
    if cmd.reserve[0] == 0x4A554D50 and cmd.reserve[1] == 2 and not seen:
        seen = True
        print("Observed Jump advancing command", flush=True)


subscriber.Init(receive, 10)
state = unitree_hg_msg_dds__LowState_()
state.imu_state.quaternion = cfg["initial_root_quat"]
state.imu_state.gyroscope = [.3, 0., 0.]
for policy_id, motor_id in enumerate(cfg["joint_ids_map"]):
    state.motor_state[motor_id].q = cfg["reset_joint_pos"][policy_id]
    state.motor_state[motor_id].dq = .3
state.reserve = [0x4A484C44, 0, 0, 0]  # Compatible bridge tag, no readiness or matching session.
print("Synthetic loopback LowState started", flush=True)
try:
    for tick in range(10000):
        state.tick = tick
        publisher.Write(state)
        time.sleep(.002)
finally:
    subscriber.Close()
    publisher.Close()
