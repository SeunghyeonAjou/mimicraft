"""Jump adapter: connects simulator state to the reward engine for jump-based motions.

Provides built-in jump sensors and phases (takeoff / flight / landing / completion),
threshold events, and spec-defined body/DOF feature bindings. Goal/Quality/Style
formulas live in core.py, never here. Another base motion (walk, run) would need its
own validated phase detector while reusing the same core.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from .core import LayeredReward
from .schema import validate_jump as validate_runtime
from .events import ThresholdEvents
from .features import FeatureBank
from .phases import PhaseComposer, phase_features
from .jump_phase import JumpPhaseFeatures
from .completion import CompletionTracker


class JumpRewardAdapter:
    def __init__(self, spec_path, profile_path, n, device, foot_ids,
                 style_beta=0., contact_eps=.1, min_flight_steps=3, stable_steps=3,
                 dof_groups=None, body_groups=None, approved=False):
        self.spec=json.loads(Path(spec_path).read_text(encoding='utf8'))
        if self.spec.get('version')!=42 or self.spec.get('base_motion')!='jump':
            raise ValueError('JumpRewardAdapter requires a version-42 jump spec')
        validate_runtime(self.spec)
        if self.spec.get('needs_extension'):
            raise ValueError('Multi-hop extension not validated')
        self.profile={} if not profile_path else json.loads(Path(profile_path).read_text(encoding='utf8'))
        self.engine=LayeredReward(self.spec,self.profile,style_beta=style_beta,approved=approved)
        self.n=int(n)
        self.device=torch.device(device)
        self.phase_tracker=JumpPhaseFeatures(n,device,foot_ids,min_flight_steps,stable_steps,contact_eps)
        required={t['feature'] for group in self.engine.selected.values() for t in group}
        # Vector operations read all 3 channels.
        for group in self.engine.selected.values():
            for term in group:
                if term.get('operator') in ('vector_match_3d', 'vector_linear_distance_3d'):
                    required.update(term['vector_features'])
                if 'time_weight' in term:
                    required.add(term['time_weight']['feature'])
        required|={c['feature'] for c in self.engine.constraints}
        required|={e['feature'] for e in self.spec.get('event_rules',[])}
        phase_exprs=[t['phase'] for group in self.engine.selected.values() for t in group] + [c['phase'] for c in self.engine.constraints]
        for expr in phase_exprs: required|=phase_features(expr)
        self.required=required
        completion_capture=[k for k in ('root_dx_m','root_dy_m','root_dz_m')
                            if f'{k}_drift_after_completion' in required]
        self.completion=CompletionTracker(n,device,capture_features=completion_capture)
        base_phases={'all','before_takeoff','takeoff','flight','landing','after_landing','completion','after_completion','both_feet_contact'}
        self.events=ThresholdEvents(n,device,self.spec.get('event_rules',[]),base_phases)
        event_names={'takeoff','landing','completion'}|set(self.events.state)
        self.composer=PhaseComposer(n,device,phase_exprs,base_phases,event_names)
        defs={name:cfg for name,cfg in self.spec.get('feature_bindings',{}).items() if name in required}
        # Built-in jump sensors may not be redefined by feature_bindings.
        legacy={'root_dx_m','root_dy_m','root_dz_m','root_apex_dz_m','feet_dx_m',
                'step_index','flight_steps','airtime_steps','takeoff_step','takeoff_vz_m_s',
                'landing_vz_abs_m_s','root_vx_m_s','root_vz_m_s','root_speed_m_s',
                'root_vz_abs_m_s','root_dx_m_drift_after_completion',
                'root_dy_m_drift_after_completion','root_dz_m_drift_after_completion',
                'completion_age_steps','both_feet_contact','root_vy_m_s'}
        duplicates=legacy & set(defs)
        if duplicates:
            raise ValueError(f'Feature bindings must not override built-in sensors: {duplicates}')
        missing=required-(legacy | set(defs))
        if missing:
            raise ValueError(f'Unknown/undefined features: {sorted(missing)}')
        rig={'bodies':{k:v for k,v in (body_groups or {}).items() if type(v) is int},
             'dof_groups':{k:v for k,v in (dof_groups or {}).items() if isinstance(v,list)}}
        self.bank=FeatureBank(n,device,defs,rig=rig,contact_eps=contact_eps,frame=self.spec.get("rig_frame")) if defs else None
        # All requested static and composed phases must be defined at initialization.
        available_phases=base_phases | set(self.events.state)
        needed_phases={t['phase'] for group in self.engine.selected.values() for t in group if isinstance(t['phase'],str)}
        needed_phases|={c['phase'] for c in self.engine.constraints if isinstance(c['phase'],str)}
        if missing_phases:=needed_phases-available_phases:
            raise ValueError(f'No phase detector for: {sorted(missing_phases)}')
        print('[REWARD_ENGINE] '+json.dumps({'active':self.engine.normalized_weights,
              'style_beta':style_beta,'features':sorted(required),'events':[r['name'] for r in self.spec.get('event_rules',[])]},
              ensure_ascii=False,sort_keys=True),flush=True)

    def reset(self,ids):
        self.phase_tracker.reset(ids)
        self.completion.reset(ids)
        self.events.reset(ids)
        self.composer.reset(ids)
        self.engine.reset(ids)
        if self.bank is not None:self.bank.reset(ids)

    def step(self,root_pos,ground_forces,body_pos=None,root_vel=None,dof_pos=None,dof_vel=None,root_rot=None,body_rot=None):
        features,phase,diag=self.phase_tracker.step(root_pos,ground_forces,body_pos,root_vel)
        post_phases,post_features=self.completion.step(diag['landed'],features)
        phase.update(post_phases)
        features.update(post_features)
        if self.bank is not None:
            raw={'root_pos':root_pos,'root_vel':root_vel,'body_pos':body_pos,
                 'contact_forces':ground_forces,'dof_pos':dof_pos,'dof_vel':dof_vel, 'root_rot':root_rot,'body_rot':body_rot}
            computed=self.bank.step(raw)
            if set(computed)&set(features):
                raise ValueError('FeatureBank attempted to override a built-in feature')
            features.update(computed)
        # Contact mask uses the same verified foot IDs as the jump phase detector.
        touch=(ground_forces.abs()>self.phase_tracker.contact_eps).any(dim=-1)
        feet=self.phase_tracker.foot_ids
        others=touch.clone();others[:,feet]=False
        both=touch[:,feet].all(dim=-1)&~others.any(dim=-1)
        phase['both_feet_contact']=both
        features['both_feet_contact']=both.to(root_pos.dtype)
        if root_vel is not None:features['root_vy_m_s']=root_vel[:,1]
        new_events=self.events.step(features,phase)
        for name in new_events:
            if name in phase:raise ValueError(f'Event name collision: {name}')
        phase.update(new_events)
        phase.update(self.composer.step(features,phase))
        task,details,metrics=self.engine.step(features,phase)
        # Caller expects diag['landed'] and common features.
        diag['event_pulses']={key:phase[key].clone() for key in (r['name'] for r in self.spec.get('event_rules',[]))}
        diag['violations']=metrics['violations']
        return task,details,metrics,features,diag
