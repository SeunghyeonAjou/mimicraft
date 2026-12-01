"""Fail-closed reward-spec validation and runtime compatibility checks."""
from __future__ import annotations
from .core import validate, GROUPS, _window_dependencies
from .events import validate_rules
from .phases import dependencies,phase_features

JUMP_PHASES={'all','before_takeoff','takeoff','flight','landing','after_landing',
                    'completion','after_completion','both_feet_contact'}
JUMP_PULSES={'takeoff','landing','completion'}


def validate_generic(spec,*,base_phase_names=(),event_names=(),allow_pulse_masks=False,external_event_caps=None):
    validate(spec)
    if not isinstance(spec.get('feature_bindings',{}),dict):raise ValueError('feature_bindings must be object')
    if len(spec.get('feature_bindings',{}))>100:raise ValueError('Too many sensor bindings')
    exts=spec.get('external_features',[])
    if not isinstance(exts,list) or any(not isinstance(x,str) or not x for x in exts) or len(set(exts))!=len(exts):
        raise ValueError('external_features must be distinct strings')
    if set(exts)&set(spec.get('feature_bindings',{})):raise ValueError('Sensor and external names overlap')
    base=set(base_phase_names)|{'all'}
    pulses=set(event_names)
    if base&pulses and not allow_pulse_masks:raise ValueError('Pulse/phase name collision')
    caps=dict(external_event_caps or {})
    if any(name not in pulses or type(cap) is not int or cap<1 or cap>1000
           for name,cap in caps.items()):
        raise ValueError('External event caps must name registered pulses and be int 1..1000')
    for group in GROUPS:
        for t in spec.get(group,[]):
            if not (t.get('enabled',True) and t.get('weight',0)>0):continue
            if t.get('timing','per_step')=='event_once':continue
            unknown=_window_dependencies(t['phase'])&(pulses-set(caps))
            if unknown:
                raise ValueError(f'External repeatable window needs an ENFORCED event cap for {t["name"]}: {sorted(unknown)}')
    rules=validate_rules(spec.get('event_rules',[]),base|pulses)
    names={x['name'] for x in rules}
    for group in GROUPS:
        for t in spec.get(group,[]):
            if not t.get('enabled',True) or t['weight']==0:continue
            masks,events=dependencies(t['phase'])
            if missing:=masks-(base|pulses|names):raise ValueError(f'Unknown phases {missing}')
            if missing:=events-(pulses|names):raise ValueError(f'Unknown event pulses {missing}')
    for c in spec.get('quality_constraints',[]):
        if not c.get('enabled',True):continue
        masks,events=dependencies(c['phase'])
        if masks-(base|pulses|names) or events-(pulses|names):raise ValueError('Unknown constraint phase/event')
    required={t['feature'] for group in GROUPS for t in spec.get(group,[]) if t.get('enabled',True) and t['weight']>0}
    required|={c['feature'] for c in spec.get('quality_constraints',[]) if c.get('enabled',True)}
    required|={r['feature'] for r in rules}
    required|={t['time_weight']['feature'] for group in GROUPS for t in spec.get(group,[]) if t.get('enabled',True) and t['weight']>0 and 'time_weight' in t}
    required|={feature for group in GROUPS for t in spec.get(group,[]) if t.get('enabled',True) and t['weight']>0 and t['operator'] in ('vector_match_3d','vector_linear_distance_3d') for feature in t['vector_features']}
    for group in GROUPS:
        for t in spec.get(group,[]):required|=phase_features(t['phase'])
    if miss:=required-(set(exts)|set(spec.get('feature_bindings',{}))):raise ValueError(f'Undefined feature values: {sorted(miss)}')
    return spec


def validate_jump(spec):
    if spec.get('base_motion')!='jump':raise ValueError('JumpRewardAdapter only handles jump')
    s=dict(spec)
    legacy={'root_dx_m','root_dy_m','root_dz_m','root_apex_dz_m','feet_dx_m',
            'step_index','flight_steps','airtime_steps','takeoff_step','takeoff_vz_m_s',
            'landing_vz_abs_m_s','root_vx_m_s','root_vy_m_s','root_vz_m_s','root_speed_m_s',
            'root_vz_abs_m_s','root_dx_m_drift_after_completion','root_dy_m_drift_after_completion',
            'root_dz_m_drift_after_completion','completion_age_steps','both_feet_contact'}
    if bad:=set(s.get('feature_bindings',{}))&legacy:raise ValueError(f'Cannot overwrite built-in tracker features: {bad}')
    s['external_features']=list(set(s.get('external_features',[]))|legacy)
    validate_generic(s,base_phase_names=JUMP_PHASES,event_names=JUMP_PULSES,allow_pulse_masks=True,
                     external_event_caps={name:1 for name in JUMP_PULSES})
    return spec
