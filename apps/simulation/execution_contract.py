"""Versioned position-only actuator contract shared with training and deployment.

Default margins/rates are planning experiments, not calibrated hardware limits.
All vectors are in joint_names order. Hash excludes only the sha256 field.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

SCHEMA = 'g1_position_execution_v1'

def contract_hash(contract):
    body = {k: v for k, v in contract.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def validate_contract(contract, names=None):
    if contract.get('schema') != SCHEMA:
        raise ValueError('Unsupported position execution contract')
    joints = contract['joint_names']; n = len(joints)
    if not n or len(set(joints)) != n or (names is not None and list(names) != joints):
        raise ValueError('Execution contract joint order differs')
    fields = ('kp','kd','effort_limit','q_mechanical_lower','q_mechanical_upper',
              'q_state_lower','q_state_upper','q_target_lower','q_target_upper',
              'max_target_rate','position_offset','action_scale')
    for key in fields:
        a = np.asarray(contract[key], dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError('Invalid contract vector: ' + key)
    a = {key: np.asarray(contract[key], dtype=float) for key in fields}
    if any(np.any(a[k] <= 0) for k in ('kp','effort_limit','max_target_rate','action_scale')) or np.any(a['kd'] < 0):
        raise ValueError('Execution contract gains, caps, scales or rates invalid')
    for kind in ('state','target'):
        lo, hi = a['q_'+kind+'_lower'], a['q_'+kind+'_upper']
        if np.any(lo >= hi) or np.any(lo < a['q_mechanical_lower']) or np.any(hi > a['q_mechanical_upper']):
            raise ValueError('Safe ranges must lie inside mechanical ranges')
    if np.any(a['position_offset'] < a['q_target_lower']) or np.any(a['position_offset'] > a['q_target_upper']):
        raise ValueError('Initial command lies outside safe target range')
    if contract.get('dq_target') != 'zero' or contract.get('tau_ff') != 'zero':
        raise ValueError('Only zero velocity target and zero feedforward are supported')
    dt, physics = float(contract['control_dt_s']), float(contract['physics_dt_s'])
    delay = contract['command_delay_steps']
    if not np.isfinite([dt,physics]).all() or min(dt,physics)<=0 or abs(dt/physics-round(dt/physics))>1e-8:
        raise ValueError('Invalid execution time grid')
    if isinstance(delay,bool) or not isinstance(delay,int) or delay<0:
        raise ValueError('Invalid command delay')
    if contract.get('sha256') != contract_hash(contract):
        raise ValueError('Execution contract checksum mismatch')
    return contract

def build_contract(ctx, *, position_margin=.03, target_rate_fraction=.5, effort_limit=None):
    from position_control import joint_pd_gains
    if not np.isfinite([position_margin,target_rate_fraction]).all() or position_margin<0 or not 0<target_rate_fraction<=1:
        raise ValueError('Invalid planning safety margins')
    kp,kd = joint_pd_gains(ctx.jmap.names)
    low,high = np.asarray(ctx.q_lower),np.asarray(ctx.q_upper)
    cap = np.asarray(ctx.tau_max if effort_limit is None else effort_limit,float)
    c = dict(schema=SCHEMA,joint_names=list(ctx.jmap.names),kp=kp.tolist(),kd=kd.tolist(),
        effort_limit=cap.tolist(),q_mechanical_lower=low.tolist(),q_mechanical_upper=high.tolist(),
        q_state_lower=(low+position_margin).tolist(),q_state_upper=(high-position_margin).tolist(),
        q_target_lower=(low+position_margin).tolist(),q_target_upper=(high-position_margin).tolist(),
        max_target_rate=(np.asarray(ctx.vel_max)*target_rate_fraction).tolist(),
        position_offset=np.asarray(ctx.q_stand)[ctx.jmap.q_ids].tolist(),
        action_scale=(.25*cap/kp).tolist(),control_dt_s=.02,physics_dt_s=.001,
        command_delay_steps=3,dq_target='zero',tau_ff='zero',
        margin_status='simulation planning parameters; hardware calibration pending')
    c['sha256']=contract_hash(c)
    return validate_contract(c)

def required_target(q, velocity, torque, contract):
    return np.asarray(q)+(np.asarray(torque)+np.asarray(contract['kd'])*np.asarray(velocity))/np.asarray(contract['kp'])

def validate_robot_contract(ctx, contract):
    validate_contract(contract, ctx.jmap.names)
    if not (np.allclose(contract['q_mechanical_lower'],ctx.q_lower,atol=1e-10,rtol=0) and
            np.allclose(contract['q_mechanical_upper'],ctx.q_upper,atol=1e-10,rtol=0)):
        raise ValueError('Execution contract mechanical ranges differ from TO model')
    cap=np.asarray(contract['effort_limit'])
    mechanical=ctx.model.effortLimit[ctx.jmap.v_ids]
    if np.any(cap>mechanical+1e-8) or np.any(ctx.tau_max>cap+1e-8):
        raise ValueError('Planning or controller effort exceeds the declared capability')
    return contract

def process_target(raw_action, previous_target, contract):
    """Box then rate projection. Previous target must already be safe.

    Returned action is canonical: the actual target encoded using scale/offset.
    Caller stores that action in replay/history. This is not a torque guarantee.
    """
    scale,offset=np.asarray(contract['action_scale']),np.asarray(contract['position_offset'])
    previous=np.asarray(previous_target,float)
    low,high=np.asarray(contract['q_target_lower']),np.asarray(contract['q_target_upper'])
    if not np.isfinite(previous).all() or np.any(previous<low-1e-7) or np.any(previous>high+1e-7):
        raise ValueError('Previous command is outside safe bounds')
    raw=np.asarray(raw_action,float)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite action')
    target=np.clip(offset+scale*raw,low,high)
    step=np.asarray(contract['max_target_rate'])*contract['control_dt_s']
    target=np.clip(target,previous-step,previous+step)
    return target,(target-offset)/scale
