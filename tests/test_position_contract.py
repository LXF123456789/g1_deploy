"""Cross-language target processing and strict actuator-contract checks.

No DDS, hardware, trained policy or physics rollout is started by these tests.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import threading
import unittest
from unittest import mock

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('deployment_position_contract_test',ROOT/'apps/simulation/position_contract.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def fixture():
    names=[f'joint_{i}' for i in range(29)]
    c=dict(schema='g1_position_execution_v1',joint_names=names,kp=[40.]*29,kd=[2.]*29,
        effort_limit=[10.]*29,q_mechanical_lower=[-1.]*29,q_mechanical_upper=[1.]*29,
        q_state_lower=[-.95]*29,q_state_upper=[.95]*29,q_target_lower=[-.9]*29,
        q_target_upper=[.9]*29,max_target_rate=[3.]*29,position_offset=[.1]*29,
        action_scale=[.2]*29,control_dt_s=.02,physics_dt_s=.001,command_delay_steps=3,
        dq_target='zero',tau_ff='zero')
    c['sha256']=module.contract_hash(c)
    cfg=dict(execution_contract=c,execution_contract_sha256=c['sha256'],
        execution_contract_canonical_json=json.dumps({k:v for k,v in c.items() if k!='sha256'},sort_keys=True,separators=(',',':')),
        joint_names=names,joint_ids_map=list(range(29)),stiffness=[40.]*29,damping=[2.]*29,
        effort_limit=[10.]*29,default_joint_pos=[.1]*29,reset_joint_pos=[.1]*29,
        action_scale=[.2]*29,step_dt=.02,physics_dt=.001,command_delay_steps=3)
    model=SimpleNamespace(jnt_range=np.tile([-1.,1.],(29,1)),jnt_limited=np.ones(29,dtype=bool),
        joint=lambda name:SimpleNamespace(id=names.index(name)))
    return c,cfg,model


class ContractTests(unittest.TestCase):
    def test_initial_reset_matches_command_offset(self):
        c,cfg,model=fixture()
        self.assertIs(module.validate_deployment_contract(cfg,model),c)

    def test_offset_transition_without_implementation_is_rejected(self):
        _,cfg,model=fixture();cfg["reset_joint_pos"]=[.15]*29
        with self.assertRaisesRegex(ValueError,"preparation transition"):
            module.validate_deployment_contract(cfg,model)

    def test_hash_tampering_rejected(self):
        c,cfg,_=fixture();c['kd'][0]=3.
        with self.assertRaisesRegex(ValueError,'checksum'):
            module.validate_deployment_contract(cfg)

    def test_gain_or_model_range_mismatch_rejected(self):
        _,cfg,model=fixture();cfg['stiffness'][3]=41.
        with self.assertRaisesRegex(ValueError,'kp'):
            module.validate_deployment_contract(cfg,model)
        cfg['stiffness'][3]=40.;model.jnt_range[4,0]=-.8
        with self.assertRaisesRegex(ValueError,'ranges'):
            module.validate_deployment_contract(cfg,model)

    def test_legacy_is_explicitly_diagnostic(self):
        monitor=module.CommandMonitor(dict(joint_ids_map=list(range(29))))
        self.assertFalse(monitor.report()['active'])
        self.assertTrue(monitor.report()['legacy_diagnostic'])

    def test_box_rate_and_canonical_action(self):
        c,_,_=fixture();raw=np.full(29,100.)
        target,canonical=module.process_target(raw,np.full(29,.1),c)
        np.testing.assert_allclose(target,.16)
        np.testing.assert_allclose(canonical,.3)
        second,encoded=module.process_target(canonical,np.full(29,.1),c)
        np.testing.assert_allclose(second,target);np.testing.assert_allclose(encoded,canonical)

    def test_receiver_rejects_unsafe_and_overrate_targets(self):
        _,cfg,model=fixture();monitor=module.CommandMonitor(cfg,model)
        command=np.array([[.1]*29,[0.]*29,[40.]*29,[2.]*29,[0.]*29])
        monitor.observe_command(command,0.,(1,2))
        command[0,2]=.3
        with self.assertRaisesRegex(ValueError,'faster'):
            monitor.observe_command(command,.02,(1,2))
        command[0,2]=1.1
        with self.assertRaisesRegex(ValueError,'safe range'):
            monitor.observe_command(command,.04,(1,2))
        self.assertEqual(monitor.report()['rejected_commands'],2)

    def test_velocity_or_ff_not_silently_accepted(self):
        _,cfg,model=fixture();monitor=module.CommandMonitor(cfg,model)
        command=np.array([[.1]*29,[0.]*29,[40.]*29,[2.]*29,[0.]*29]);command[4,0]=.2
        with self.assertRaisesRegex(ValueError,'zero velocity'):
            monitor.observe_command(command,0.,(1,2))

    def test_demand_and_state_are_observed_not_claimed_safe(self):
        _,cfg,model=fixture();monitor=module.CommandMonitor(cfg,model)
        command=np.array([[.1]*29,[0.]*29,[40.]*29,[2.]*29,[0.]*29])
        q=np.zeros(29);q[0]=1.;dq=np.zeros(29)
        with self.assertRaisesRegex(RuntimeError,'safe state'):
            monitor.observe_state(q,dq,command)
        r=monitor.report();self.assertEqual(r['any_joint_safe_state_over_samples'],1)
        self.assertEqual(r['any_joint_pre_step_demand_over_samples'],1)
        self.assertGreater(r['peak_pre_step_demand_fraction'],1.)
        self.assertFalse(r['local_checks_passed'])

    def test_pd_excess_cannot_pass_without_an_explicit_transient_budget(self):
        _,cfg,model=fixture();monitor=module.CommandMonitor(cfg,model)
        command=np.array([[.9]*29,[0.]*29,[40.]*29,[2.]*29,[0.]*29])
        for _ in range(5):monitor.observe_state(np.zeros(29),np.zeros(29),command)
        r=monitor.report();self.assertFalse(r['local_checks_passed'])
        self.assertIsNone(r['transient_demand_budget_s'])
        self.assertAlmostEqual(r['longest_contiguous_pre_step_demand_over_s'],.005)

    def test_invalid_dds_callback_latches_a_main_physics_fault(self):
        spec=importlib.util.spec_from_file_location('position_contract_motion_sim_test',ROOT/'apps/simulation/motion_sim.py')
        sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
        _,cfg,model=fixture();cfg['policy_type']='jump'
        physics=sim.MotionPhysics.__new__(sim.MotionPhysics)
        physics.cfg=cfg;physics.lock=threading.Lock();physics.packet=None;physics.jump_hold=None
        physics.contract_failure=None;physics.command_monitor=module.CommandMonitor(cfg,model)
        msg=SimpleNamespace(reserve=[sim.SESSION_TAGS['jump'],sim.RUNNING,1,2],
            motor_cmd=[SimpleNamespace(mode=1,q=2.,dq=0.,kp=40.,kd=2.,tau=0.) for _ in range(29)])
        with self.assertRaisesRegex(ValueError,'safe range'):physics.receive(msg,now=0.)
        # Even if the DDS callback swallows that error, advance refuses to use
        # an old packet; a half-second timeout is not the safety mechanism.
        with self.assertRaisesRegex(RuntimeError,'command rejected'):physics.advance(now=.001)


class ImporterTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('motion_importer_contract_test',ROOT/'scripts/import_motion_policies.py')
        self.importer=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.importer)
        self.temp=tempfile.TemporaryDirectory();self.pipeline=Path(self.temp.name)
        (self.pipeline/'checkpoint').mkdir()
        (self.pipeline/'checkpoint/policy_motion.onnx').write_bytes(b'fixture motion graph')
        self.data=self.pipeline/'data';self.data.mkdir()
        (self.data/'robot').mkdir()
        c,_,_=fixture();names=self.importer.DDS_NAMES;c['joint_names']=names;c['sha256']=module.contract_hash(c)
        self.contract=c
        profile=dict(joint_names=names,execution_contract=c,action_offset=c['position_offset'],
            initial_joint_pos=[.15]*29,initial_root_pos=[0,0,.8],initial_root_quat=[1,0,0,0],
            physics_dt_s=.001,command_delay_steps=3,
            actuators=[dict(name=n,stiffness=40.,damping=2.,effort_limit=10.,armature=0.) for n in names])
        self.model=self.data/'robot/robot.xml'
        self.model.write_text('<mujoco><worldbody>'+''.join(
            f'<body name="b{i}" pos="{i*.1} 0 0"><joint name="{n}" type="hinge" range="-1 1"/>'
            '<geom type="sphere" size=".01" mass=".1"/></body>' for i,n in enumerate(names))+
            '</worldbody><compiler angle="radian"/></mujoco>')
        self.motion=self.data/'motion.npz'
        np.savez(self.motion,joint_names=names,joint_pos=np.zeros((2,29)),joint_vel=np.zeros((2,29)),
            fps=50.,root_quat_w=np.tile([1,0,0,0],(2,1)),root_pos_w=np.zeros((2,3)))
        self.metadata=dict(robot_profile=profile,motion_file=str(self.motion),motion_sha256=self.importer.digest(self.motion),
            robot_xml_sha256=self.importer.digest(self.model),control_dt_s=.02,
            execution_contract_sha256=c['sha256'],command_processing='safe_box_then_rate_canonical_v1',
            runner_cfg={'history_length':4})
        self.save()

    def tearDown(self):self.temp.cleanup()
    def save(self):(self.pipeline/'checkpoint/config.json').write_text(json.dumps(self.metadata))

    def test_new_import_preserves_contract_and_initial_command(self):
        self.metadata["robot_profile"]["initial_joint_pos"]=[.1]*29;self.save()
        with mock.patch.object(self.importer,'write_bundle') as write:
            self.importer.import_jump(self.pipeline)
        cfg=write.call_args.args[3]
        self.assertEqual(cfg['default_joint_pos'],[.1]*29)
        self.assertEqual(cfg['reset_joint_pos'],[.1]*29)
        self.assertEqual(cfg['execution_contract_sha256'],self.contract['sha256'])
        self.assertFalse(cfg['legacy_diagnostic'])

    def test_direct_candidate_checkpoint_directory_preserves_its_contract(self):
        checkpoint=self.pipeline/'checkpoint/best_candidate'
        checkpoint.mkdir()
        (checkpoint/'policy_motion.onnx').write_bytes(b'candidate motion graph')
        self.metadata['robot_profile']['initial_joint_pos']=[.1]*29
        flags=dict(diagnostic_training=True,training_mode='candidate_simulation_trial',
                   training_reference_eligible=False,hardware_ready=False)
        self.metadata.update(flags)
        (checkpoint/'config.json').write_text(json.dumps(self.metadata))
        with mock.patch.object(self.importer,'write_bundle') as write:
            self.importer.import_jump(checkpoint)
        args=write.call_args.args
        self.assertEqual(args[1],checkpoint/'policy_motion.onnx')
        self.assertEqual(args[3]['execution_contract_sha256'],self.contract['sha256'])
        self.assertIn(checkpoint/'config.json',args[4])
        source=write.call_args.kwargs['source_metadata']
        self.assertEqual(source['policy_path'],str((checkpoint/'policy_motion.onnx').resolve()))
        self.assertEqual(source['onnx_sha256'],self.importer.digest(checkpoint/'policy_motion.onnx'))
        for key,value in flags.items():
            self.assertEqual(args[3][key],value)
            self.assertEqual(source[key],value)

    def test_unimplemented_initial_pose_command_transition_is_rejected(self):
        with mock.patch.object(self.importer,"write_bundle") as write:
            with self.assertRaisesRegex(ValueError,"preparation transition"):
                self.importer.import_jump(self.pipeline)
        write.assert_not_called()

    def test_jump_only_import_does_not_touch_claw_bundle(self):
        with mock.patch("sys.argv",["import_motion_policies.py","--only-jump"]), mock.patch.object(self.importer,"import_claw") as claw, mock.patch.object(self.importer,"import_jump") as jump:
            self.importer.main()
        claw.assert_not_called();self.assertEqual(jump.call_count,2)
        self.assertTrue(jump.call_args_list[0].kwargs["dry_run"])

    def test_claw_only_import_does_not_read_or_touch_jump_bundle(self):
        with mock.patch("sys.argv",["import_motion_policies.py","--only-claw","--crawl-run","/tmp/claw-v10"]), mock.patch.object(self.importer,"import_claw") as claw, mock.patch.object(self.importer,"import_jump") as jump:
            self.importer.main()
        claw.assert_called_once_with(ROOT.parent/"rl_sim_env",Path("/tmp/claw-v10"))
        jump.assert_not_called()

    def test_incompatible_checkpoint_contract_rejected_before_output(self):
        self.metadata['execution_contract_sha256']='bad';self.save()
        with mock.patch.object(self.importer,'write_bundle') as write:
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                self.importer.import_jump(self.pipeline)
            write.assert_not_called()

    def test_changed_gain_rejected_before_output(self):
        self.metadata['robot_profile']['actuators'][0]['stiffness']=42.;self.save()
        with mock.patch.object(self.importer,'write_bundle') as write:
            with self.assertRaisesRegex(ValueError,'kp'):
                self.importer.import_jump(self.pipeline)
            write.assert_not_called()

    def test_legacy_import_requires_explicit_diagnostic_option(self):
        self.metadata['robot_profile'].pop('execution_contract');self.metadata.pop('execution_contract_sha256');self.save()
        with self.assertRaisesRegex(ValueError,'Legacy jump'):
            self.importer.import_jump(self.pipeline)
        with mock.patch.object(self.importer,'write_bundle') as write:
            self.importer.import_jump(self.pipeline,allow_legacy_diagnostic=True)
        self.assertTrue(write.call_args.args[3]['legacy_diagnostic'])


@unittest.skipUnless(shutil.which('g++'),'g++ required for language consistency')
class CppConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory();p=Path(cls.directory.name)
        source=p/'test.cpp';cls.binary=p/'test'
        source.write_text('''#include "g1_position_contract.h"
#include "g1_sha256.h"
#include <iostream>
#include <iomanip>
int main(int argc,char**){
 if(argc>1){std::string s;std::getline(std::cin,s);std::cout<<g1_integrity::Sha256(s);return 0;}
 g1_position_contract::Transform<29> c; std::array<double,29>a{},p{};std::cin>>c.dt;
 for(auto* v:{&c.lower,&c.upper,&c.rate,&c.offset,&c.scale,&a,&p})for(double& x:*v)std::cin>>x;
 try{c.Validate();auto out=c.Process(a,p);std::cout<<std::setprecision(17);for(double x:out)std::cout<<x<<" ";}
 catch(const std::exception& e){std::cerr<<e.what();return 2;}return 0;
}''')
        subprocess.run(['g++','-std=c++17','-O2','-I',str(ROOT/'common/include'),str(source),'-o',str(cls.binary)],check=True,capture_output=True)

    @classmethod
    def tearDownClass(cls):cls.directory.cleanup()

    def test_sha256_vectors_and_canonical_json(self):
        c,_,_=fixture()
        for value in ['', 'abc', 'a'*1000,json.dumps(c,sort_keys=True,separators=(',',':'))]:
            r=subprocess.run([str(self.binary),'sha'],input=value+'\n',text=True,capture_output=True,check=True)
            self.assertEqual(r.stdout,hashlib.sha256(value.encode()).hexdigest())

    def test_random_sequence_matches_numpy_exactly(self):
        c,_,_=fixture();rng=np.random.default_rng(25);previous=np.full(29,.1)
        for _ in range(12):
            action=rng.normal(0,20,29)
            target,wanted=module.process_target(action,previous,c)
            previous_action=(previous-np.array(c['position_offset']))/c['action_scale']
            vectors=[c[k] for k in ['q_target_lower','q_target_upper','max_target_rate','position_offset','action_scale']]+[action,previous_action]
            values=np.r_[c['control_dt_s'],np.concatenate(vectors)]
            result=subprocess.run([str(self.binary)],input=' '.join(map(str,values)),text=True,capture_output=True,check=True)
            np.testing.assert_allclose(np.fromstring(result.stdout,sep=' '),wanted,atol=1e-12)
            previous=target

