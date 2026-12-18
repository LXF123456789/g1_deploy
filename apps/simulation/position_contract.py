"""Validate deployment's named actuator contract; never silently clip commands.

The canonical validator is byte-identical to TO's execution_contract.py. Legacy
bundles remain diagnostic and do not acquire a safety claim from this module.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    '_g1_execution_contract', Path(__file__).with_name('execution_contract.py'))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
validate_contract = _module.validate_contract
contract_hash = _module.contract_hash
process_target = _module.process_target


def validate_deployment_contract(cfg, model=None):
    contract = cfg.get('execution_contract')
    if contract is None:
        if cfg.get('execution_contract_sha256'):
            raise ValueError('Execution contract body missing')
        return None
    validate_contract(contract, cfg['joint_names'])
    if cfg.get('execution_contract_sha256') != contract['sha256']:
        raise ValueError('Deployment execution contract hash mismatch')
    canonical = json.dumps({k:v for k,v in contract.items() if k!='sha256'},
                           sort_keys=True, separators=(',', ':'), allow_nan=False)
    if cfg.get('execution_contract_canonical_json') != canonical:
        raise ValueError('Deployment canonical contract differs')
    ids = np.asarray(cfg['joint_ids_map'])
    if sorted(ids.tolist()) != list(range(len(ids))):
        raise ValueError('Invalid contract motor mapping')
    comparisons = {
        'kp': np.asarray(cfg['stiffness'])[ids],
        'kd': np.asarray(cfg['damping'])[ids],
        'effort_limit': np.asarray(cfg['effort_limit'])[ids],
        'position_offset': cfg['default_joint_pos'], 'action_scale': cfg['action_scale'],
    }
    for key, value in comparisons.items():
        if not np.allclose(value, contract[key], rtol=1e-6, atol=1e-7):
            raise ValueError('Deployment differs from execution contract: '+key)
    for key, other in (('control_dt_s','step_dt'),('physics_dt_s','physics_dt'),
                       ('command_delay_steps','command_delay_steps')):
        if not np.isclose(contract[key], cfg[other], rtol=0, atol=1e-10):
            raise ValueError('Deployment timing differs: '+key)
    reset = np.asarray(cfg['reset_joint_pos'])
    if not np.allclose(reset, contract['position_offset'], rtol=0, atol=2e-6):
        raise ValueError('Initial pose and command offset differ; a validated preparation transition is required')
    if np.any(reset < contract['q_state_lower']) or np.any(reset > contract['q_state_upper']):
        raise ValueError('Deployment reset posture outside safe state range')
    if model is not None:
        joint_ids = [model.joint(name).id for name in contract['joint_names']]
        ranges = model.jnt_range[joint_ids]
        if (not np.all(model.jnt_limited[joint_ids]) or
            not np.allclose(ranges[:,0], contract['q_mechanical_lower'], atol=1e-6) or
            not np.allclose(ranges[:,1], contract['q_mechanical_upper'], atol=1e-6)):
            raise ValueError('Deployment model joint ranges differ from contract')
    return contract


class CommandMonitor:
    """Validate received low commands and count demand/state failures at 1ms.

    Demand is computed before implicit stepping; it is not the exact implicit
    actuator force. Monitoring neither clips torque nor certifies state safety.
    """
    def __init__(self, cfg, model=None):
        self.contract = validate_deployment_contract(cfg, model)
        self.ids = np.asarray(cfg['joint_ids_map'])
        self.last_target = self.last_time = self.last_session = None
        self.samples = self.requested_over_samples = self.state_over_samples = 0
        self.peak_requested_fraction = self.peak_state_violation = 0.
        self.first_state_fault = None
        self.invalid_commands = 0
        n=len(self.ids)
        self.requested_run=np.zeros(n,dtype=np.int64)
        self.requested_longest=np.zeros(n,dtype=np.int64)

    def observe_command(self, command, time_s, session, check_gains=True):
        if self.contract is None:
            return
        c = self.contract
        q,dq,kp,kd,tau = np.asarray(command)[:, self.ids]
        if not np.isfinite(command).all():
            raise ValueError('Nonfinite contracted command')
        if (np.any(q < np.asarray(c['q_target_lower'])-1e-6) or
            np.any(q > np.asarray(c['q_target_upper'])+1e-6)):
            self.invalid_commands += 1
            raise ValueError('Received target outside contract safe range')
        if np.any(abs(dq)>1e-7) or np.any(abs(tau)>1e-7):
            raise ValueError('Contract requires zero velocity target and feedforward')
        if check_gains and (not np.allclose(kp,c['kp'],rtol=1e-6,atol=1e-6) or
                            not np.allclose(kd,c['kd'],rtol=1e-6,atol=1e-6)):
            raise ValueError('Received command gains differ from contract')
        # DDS arrival times are not the policy clock. Rate checks use the
        # control period for each new target, never the 1ms repeated packet.
        if session == self.last_session and self.last_target is not None:
            changed = np.any(abs(q-self.last_target)>1e-7)
            if changed:
                maximum = np.asarray(c['max_target_rate'])*c['control_dt_s']
                if np.any(abs(q-self.last_target)>maximum+2e-6):
                    self.invalid_commands += 1
                    raise ValueError('Received target changes faster than contract')
        self.last_target=q.copy(); self.last_time=time_s; self.last_session=session

    def observe_state(self, q, dq, command, q_after=None):
        if self.contract is None:
            return
        c=self.contract; q=np.asarray(q)[self.ids]; dq=np.asarray(dq)[self.ids]
        target,velocity,kp,kd,ff=np.asarray(command)[:,self.ids]
        demand=kp*(target-q)+kd*(velocity-dq)+ff
        fraction=np.max(abs(demand)/np.asarray(c['effort_limit']))
        measured=q if q_after is None else np.asarray(q_after)[self.ids]
        violation=max(0.,float(np.max(np.asarray(c['q_state_lower'])-measured)),
                      float(np.max(measured-np.asarray(c['q_state_upper']))))
        self.samples+=1; self.requested_over_samples+=int(fraction>1+1e-6)
        self.state_over_samples+=int(violation>1e-6)
        over=abs(demand)>np.asarray(c['effort_limit'])+1e-5
        self.requested_run=np.where(over,self.requested_run+1,0)
        self.requested_longest=np.maximum(self.requested_longest,self.requested_run)
        self.peak_requested_fraction=max(self.peak_requested_fraction,float(fraction))
        self.peak_state_violation=max(self.peak_state_violation,violation)
        if violation>1e-6:
            excess=np.maximum(np.asarray(c['q_state_lower'])-measured,
                              measured-np.asarray(c['q_state_upper']))
            index=int(np.argmax(excess))
            self.first_state_fault=dict(joint=c['joint_names'][index],
                position_rad=float(measured[index]),safe_lower_rad=c['q_state_lower'][index],
                safe_upper_rad=c['q_state_upper'][index],excess_rad=float(excess[index]))
            raise RuntimeError('Measured joint outside contract safe state range: '
                f"{c['joint_names'][index]}, q={measured[index]:.8f}, excess={excess[index]:.8f} rad; simulation stopped")

    def report(self):
        return dict(active=self.contract is not None,
            legacy_diagnostic=self.contract is None,
            execution_contract_sha256=None if self.contract is None else self.contract['sha256'],
            physics_samples=self.samples, any_joint_pre_step_demand_over_samples=self.requested_over_samples,
            any_joint_safe_state_over_samples=self.state_over_samples,
            peak_pre_step_demand_fraction=self.peak_requested_fraction,
            peak_safe_state_violation_rad=self.peak_state_violation,
            first_safe_state_violation=self.first_state_fault,
            longest_contiguous_pre_step_demand_over_s=(0. if self.contract is None else
                float(self.requested_longest.max()*self.contract['physics_dt_s'])),
            transient_demand_budget_s=None,
            local_checks_passed=bool(self.contract is not None and self.samples>0 and
                self.invalid_commands==0 and self.state_over_samples==0 and self.requested_over_samples==0),
            dynamic_tracking_passed=False,
            rejected_commands=self.invalid_commands,
            scope='Unsafe command or actual state fails closed. PD excess is reported and prevents local check success; no transient budget, torque guarantee, hardware or tracking certification is inferred.')
