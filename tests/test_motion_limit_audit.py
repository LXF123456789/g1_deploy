"""Verify audit distinguishes unsafe targets/angles from saturated applied torque."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("motion_limit_audit", ROOT/"scripts/audit_motion_limits.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class StatisticsTests(unittest.TestCase):
    def statistics(self):
        names = [f"joint_{i}" for i in range(29)]
        model = SimpleNamespace(jnt_range=np.tile([-1., 1.], (29, 1)),
            jnt_limited=np.ones(29, dtype=bool), joint=lambda name: SimpleNamespace(id=names.index(name)))
        cfg = dict(joint_names=names, joint_ids_map=list(range(29)), effort_limit=[2.]*29)
        return audit.LimitStatistics(cfg, model, None), model

    def test_requested_over_limit_but_applied_saturated(self):
        statistics, _ = self.statistics()
        command = np.zeros((5, 29))
        command[0, 0], command[2, 0] = 2., 10.
        measured, applied = np.zeros(29), np.zeros(29)
        measured[0], applied[0] = 1.01, 2.
        statistics.observe("running", 1., command, np.zeros(29), np.zeros(29), measured, applied)
        stage = statistics.report()["stages"]["running"]
        joint = stage["joints"][0]
        self.assertEqual(joint["target_violation_samples"], 1)
        self.assertEqual(joint["max_target_violation_rad"], 1.)
        self.assertAlmostEqual(joint["max_measured_violation_rad"], .01)
        self.assertEqual(joint["max_requested_torque_nm"], 20.)
        self.assertEqual(joint["requested_torque_over_limit_samples"], 1)
        self.assertEqual(joint["applied_at_limit_samples"], 1)
        self.assertEqual(joint["applied_torque_over_limit_samples"], 0)
        self.assertEqual(stage["joints_with_applied_torque_over_limit"], 0)

    def test_negative_applied_violation_and_unlimited_joint(self):
        statistics, model = self.statistics()
        statistics.limited[0] = False
        command = np.zeros((5, 29))
        command[0, 0] = -5.
        measured, applied = np.zeros(29), np.zeros(29)
        measured[0], applied[1] = -6., -3.
        statistics.observe("supported", .1, command, np.zeros(29), np.zeros(29), measured, applied)
        stage = statistics.report()["stages"]["supported"]
        self.assertEqual(stage["joints_with_target_violation"], 0)
        self.assertEqual(stage["joints_with_measured_violation"], 0)
        self.assertEqual(stage["joints_with_applied_torque_over_limit"], 1)
        self.assertEqual(stage["joints"][1]["applied_torque_over_limit_samples"], 1)
        self.assertEqual(stage["first_events"]["applied_over"]["joints"], ["joint_1"])

    def test_longest_contiguous_is_not_cumulative_duration(self):
        statistics,_=self.statistics();command=np.zeros((5,29));command[2,0]=10.
        zero=np.zeros(29);applied=zero.copy();applied[0]=2.
        for i,target in enumerate([1.,1.,0.,1.]):
            command[0,0]=target
            statistics.observe('running',(i+1)*.001,command,zero,zero,zero,applied if target else zero)
        j=statistics.report()['stages']['running']['joints'][0]
        self.assertAlmostEqual(j['requested_over_cumulative_s'],.003)
        self.assertAlmostEqual(j['requested_over_longest_contiguous_s'],.002)
        self.assertAlmostEqual(j['applied_at_limit_cumulative_s'],.003)
        self.assertAlmostEqual(j['applied_at_limit_longest_contiguous_s'],.002)

    def test_stage_and_time_gaps_break_contiguous_run(self):
        statistics,_=self.statistics();command=np.zeros((5,29));command[0,0]=1.;command[2,0]=10.
        zero=np.zeros(29)
        for stage,t in [('running',.001),('supported',.002),('running',.003),('running',.1)]:
            statistics.observe(stage,t,command,zero,zero,zero,zero)
        j=statistics.report()['stages']['running']['joints'][0]
        self.assertAlmostEqual(j['requested_over_cumulative_s'],.003)
        self.assertAlmostEqual(j['requested_over_longest_contiguous_s'],.001)


if __name__ == "__main__":
    unittest.main()
