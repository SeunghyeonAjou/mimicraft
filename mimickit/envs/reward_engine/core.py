"""Reward engine core: motion-independent, declarative Torch reward evaluator.

Pure per-sample rewards: no physics, no reference motion changes, no joint indices.
Separated layers: value operators, temporal payment schedules, and quality gates.
The imitation (Mimic) reward is blended by the environment, not here.
"""
from __future__ import annotations
from copy import deepcopy
import math
import torch
from .phases import phase_key, dependencies

GROUPS = ('goal_terms', 'quality_terms', 'style_terms')
PENALTIES = {'minimize', 'at_least', 'at_most', 'inside_range',
             'huber_minimize', 'huber_at_least', 'huber_at_most'}
OPS = {'match', 'linear_at_least', 'linear_at_most', 'vector_match_3d', 'vector_linear_distance_3d'} | PENALTIES
TIMINGS = {'per_step', 'event_once', 'potential_delta'}
CONSTRAINTS = {'at_least', 'at_most', 'inside_range'}


def number(v, *, positive=False, nonnegative=False, upper=None, name='number'):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f'{name} must be a finite numeric value')
    if positive and v <= 0 or nonnegative and v < 0 or upper is not None and v > upper:
        raise ValueError(f'{name} out of range: {v}')
    return float(v)


def validate_target(obj):
    if isinstance(obj, dict):
        if 'ramp_final' in obj:
            if set(obj)-{'ramp_final','steps'}:
                raise ValueError('Invalid legacy ramp target keys')
            if type(obj.get('steps')) is not int or obj['steps'] <= 0:
                raise ValueError('Legacy ramp steps must be a positive integer')
            validate_target(obj['ramp_final'])
        else:
            if set(obj) - {'baseline', 'scale', 'offset'} or 'baseline' not in obj:
                raise ValueError('Target expressions require measured baseline or legacy ramp')
            if not isinstance(obj['baseline'], str) or not obj['baseline']:
                raise ValueError('baseline must be a named measured profile key')
            number(obj.get('scale', 1), name='scale')
            number(obj.get('offset', 0), name='offset')
    elif isinstance(obj, list):
        if len(obj) != 2:
            raise ValueError('Range bounds must have two entries')
        for x in obj:
            validate_target(x)
    else:
        number(obj, name='target')



def bounded_quality_phase(expr):
    """Guard unbounded negative post-event payments (not an RL termination proof)."""
    if isinstance(expr,str):
        return expr not in ('after_completion','after_landing')
    op,arg=next(iter(expr.items()))
    if op=='after':return False
    if op=='within_after':return True
    if op=='all_of':
        # Intersection is bounded if any branch is a finite window.
        return (any(isinstance(x,dict) and 'within_after' in x for x in arg)
                or all(bounded_quality_phase(x) for x in arg))
    if op=='any_of':
        # Union is unbounded whenever ANY branch can keep paying forever.
        return all(bounded_quality_phase(x) for x in arg)
    if op=='not':return bounded_quality_phase(arg)
    return True

def _window_dependencies(expr):
    """Events whose pulses start a finite window in a Phase expression.

    A repeating event can restart its window arbitrarily often; a finite `steps`
    alone does not establish a finite episode budget. Conservative across any_of,
    all_of and not; this protects all callers, even a bare LayeredReward.
    """
    if isinstance(expr,str):return set()
    if not isinstance(expr,dict) or len(expr)!=1:return set()
    op,arg=next(iter(expr.items()))
    if op=='within_after':return {arg['event']}
    if op in ('all_of','any_of'):
        out=set()
        for x in arg:out.update(_window_dependencies(x))
        return out
    if op=='not':return _window_dependencies(arg)
    return set()


def validate(spec: dict):
    if not isinstance(spec, dict) or spec.get('version') != 42:
        raise ValueError('Requires spec format version 42')
    if spec.get('base_motion') not in ('jump', 'walk', 'run', 'generic'):
        raise ValueError('Unsupported base_motion')
    names = set()
    all_terms = []
    for group in GROUPS:
        arr = spec.get(group, [])
        if not isinstance(arr, list):
            raise ValueError(f'{group} must be a list')
        for t in arr:
            if not isinstance(t, dict):
                raise ValueError(f'Invalid {group} term')
            name = t.get('name')
            if not isinstance(name, str) or not name or name in names:
                raise ValueError(f'Duplicate/invalid term name {name!r}')
            names.add(name)
            feat = t.get('feature')
            if not isinstance(feat, str) or not feat or feat.startswith('_'):
                raise ValueError(f'Invalid feature {feat!r}')
            if not t.get('phase'):
                raise ValueError(f'Missing phase for {name}')
            dependencies(t['phase'])
            if t.get('operator') not in OPS:
                raise ValueError(f'Unknown operator in {name}: {t.get("operator")}')
            if group == 'quality_terms' and t['operator'] not in PENALTIES:
                raise ValueError(f'Quality must be penalty-based: {name}')
            if type(t.get('enabled', True)) is not bool:
                raise ValueError(f'enabled must be boolean: {name}')
            number(t.get('weight'), nonnegative=True, upper=20, name=f'{name}.weight')
            number(t.get('bonus', 1), positive=True, upper=100, name=f'{name}.bonus')
            if t.get('score_mode', 'legacy') not in ('legacy', 'satisfaction'):
                raise ValueError(f'Invalid score_mode: {name}')
            if group == 'quality_terms' and t.get('score_mode', 'legacy') != 'legacy':
                raise ValueError('Quality may not have satisfaction score_mode')
            if group == 'goal_terms' and t.get('score_mode', 'legacy') != 'legacy':
                raise ValueError('Goal may not have satisfaction score_mode')
            timing = t.get('timing', 'per_step')
            if timing not in TIMINGS:
                raise ValueError(f'Unsupported timing mode for {name}: {timing}')
            if timing == 'potential_delta' and t['operator'] != 'match':
                raise ValueError(f'potential_delta requires match operator: {name}')
            if timing == 'potential_delta':
                if isinstance(t.get('target'),dict) and 'ramp_final' in t['target']:
                    raise ValueError('potential_delta with time-varying target is disallowed: can reward not moving')
                number(t.get('discount', 1), positive=True, upper=1, name='discount')
                if float(t.get('discount',1)) != 1.0:
                    raise ValueError('Potential delta must have discount=1 to avoid stationary reward/penalty')
            if group=='quality_terms' and t.get('timing','per_step')=='per_step' and not bounded_quality_phase(t['phase']):
                raise ValueError('Unbounded post-event penalty per_step is forbidden; use within_after or event_once')
            if t['operator'] in ('vector_match_3d', 'vector_linear_distance_3d'):
                # General scalar score of 3 existing physical features, no new sensors.
                keys=t.get('vector_features');target=t.get('target_xyz')
                if not isinstance(keys,list) or len(keys)!=3 or any(not isinstance(x,str) or not x or x.startswith('_') for x in keys) or len(set(keys))!=3:
                    raise ValueError(f'3D vector operator requires three distinct feature names: {name}')
                if feat!=keys[0]:
                    raise ValueError(f'3D vector feature must be first vector_features element: {name}')
                if not isinstance(target,list) or len(target)!=3:
                    raise ValueError(f'3D vector target_xyz requires 3 components: {name}')
                for v in target:number(v,name=f'{name}.target_xyz')
                if timing!='per_step':
                    raise ValueError(f'3D vector requires per_step timing: {name}')
            if t['operator'] == 'inside_range':
                validate_target(t.get('bounds'))
            elif t['operator'] in ('match', 'at_least', 'at_most', 'huber_at_least', 'huber_at_most', 'linear_at_least', 'linear_at_most'):
                validate_target(t.get('target'))
            if t['operator'] in OPS:
                number(t.get('sigma'), positive=True, name=f'{name}.sigma')
            if t['operator'].startswith('huber'):
                number(t.get('cap_units', 5), positive=True, name='cap_units')
            # Generic early-emphasis schedule; never changes the episode clock.
            if 'time_weight' in t:
                sched=t['time_weight']
                if group not in ('style_terms','goal_terms') or timing!='per_step':
                    raise ValueError(f'time_weight requires per_step Goal/Style: {name}')
                if not isinstance(sched,dict) or set(sched)!={'kind','feature','start_step','end_step','start_multiplier','end_multiplier'}:
                    raise ValueError(f'Invalid time_weight keys for {name}')
                if sched['kind']!='linear_decay' or not isinstance(sched['feature'],str) or not sched['feature']:
                    raise ValueError(f'Invalid time_weight kind or feature for {name}')
                lo,hi=sched['start_step'],sched['end_step']
                if type(lo) is not int or type(hi) is not int or not 0<=lo<hi<=100000:
                    raise ValueError(f'Invalid time_weight step range for {name}')
                m1=number(sched['start_multiplier'],positive=True,upper=5,name='start_multiplier')
                m2=number(sched['end_multiplier'],positive=True,upper=5,name='end_multiplier')
                if m1<m2:raise ValueError(f'Expected decaying time_weight for {name}')
            all_terms.append(t)
    # A finite window after a repeatable event is NOT a finite episode budget
    # unless the detector itself enforces an explicit per-episode firing cap.
    # Applied to any per-step/potential reward, including Goal and Style to
    # prevent reward farming. Event-once is independently capped by the term.
    rules=spec.get('event_rules', [])
    if isinstance(rules,list):
        unlimited={r['name'] for r in rules if isinstance(r,dict)
                   and isinstance(r.get('name'),str)
                   and r.get('once_per_episode',True) is False
                   and r.get('max_occurrences') is None}
        for group in GROUPS:
            for t in spec.get(group,[]):
                if not (t.get('enabled',True) and t['weight']>0):continue
                if t.get('timing','per_step')=='event_once':continue
                problematic=_window_dependencies(t['phase'])&unlimited
                if problematic:
                    raise ValueError(f'Repeatable event window with no enforced cap in {t["name"]}: '
                                     f'{sorted(problematic)}. Set event max_occurrences or use event_once')
    if len(all_terms) > 40:
        raise ValueError('Maximum 40 terms')
    if not any(t.get('enabled', True) and t['weight'] > 0 for t in spec.get('goal_terms', [])):
        raise ValueError('At least one active Goal term required')
    for c in spec.get('quality_constraints', []):
        if not isinstance(c, dict) or c.get('operator') not in CONSTRAINTS:
            raise ValueError('Invalid quality constraint operator')
        if not isinstance(c.get('name'), str) or not c['name'] or c['name'] in names:
            raise ValueError('Invalid/duplicate constraint name')
        names.add(c['name'])
        if not isinstance(c.get('feature'), str) or not c['feature']:
            raise ValueError('Constraint feature required')
        if not c.get('phase'):
            raise ValueError('Constraint phase required')
        dependencies(c['phase'])
        if c.get('enforcement') != 'monitor_only':
            raise ValueError('Constraints are monitor_only; use differentiable quality_terms for penalties, not binary gates')
        if c.get('applies_to', 'goal') not in ('goal', 'style', 'both'):
            raise ValueError('Unknown constraint applies_to')
        if type(c.get('enabled', True)) is not bool:
            raise ValueError('Constraint enabled must be bool')
        if c['operator'] == 'inside_range':
            validate_target(c.get('bounds'))
        else:
            validate_target(c.get('target'))
    return spec


def target_tensor(obj, profile, like, features=None):
    if isinstance(obj,dict) and 'ramp_final' in obj:
        if features is None or 'step_index' not in features:
            raise ValueError('Legacy ramp requires step_index')
        final=target_tensor(obj['ramp_final'],profile,like,features)
        return final * torch.clamp(features['step_index'].to(like.dtype) / float(obj['steps']),min=0,max=1)
    if isinstance(obj, dict):
        key = obj['baseline']
        if key not in profile:
            raise ValueError(f'Measured baseline profile missing {key!r}')
        value = number(profile[key], name='profile baseline') * obj.get('scale', 1) + obj.get('offset', 0)
        return torch.full_like(like, float(value))
    return torch.full_like(like, float(obj))


def gaussian(error, sigma):
    return torch.exp(-0.5 * (error / float(sigma)).square())


def huber_penalty(error, sigma, cap_units):
    u = torch.clamp(error.abs() / float(sigma), max=float(cap_units))
    return -torch.where(u <= 1, 0.5*u.square(), u-0.5)


def score_for(t, val, profile, features):
    op = t['operator']
    sig = float(t['sigma'])
    if op in ('vector_match_3d','vector_linear_distance_3d'):
        # Positive smooth bounded 3D position score. Polynomial tail keeps
        # gradient signal even when target direction is far from reference.
        keys=t['vector_features']
        values=[]
        for key in keys:
            if key not in features:
                raise ValueError(f'vector_match_3d missing required feature: {key}')
            comp=features[key]
            if comp.shape!=val.shape or comp.device!=val.device or not torch.is_floating_point(comp):
                raise ValueError(f'vector_match_3d feature shape/device/dtype mismatch: {key}')
            values.append(comp)
        tgt=t['target_xyz']
        errors=[(comp-float(goal))/sig for comp,goal in zip(values,tgt)]
        dist=torch.sqrt(sum(e*e for e in errors)+1e-8)
        score=(1.0/(1.0+dist) if op=='vector_match_3d' else torch.clamp(1.0-dist,min=-1.0,max=1.0))
    elif op == 'match':
        score = gaussian(val-target_tensor(t['target'], profile, val, features), sig)
    elif op == 'minimize':
        score = -(1-gaussian(val, sig))
    elif op in ('linear_at_least','linear_at_most'):
        tar=target_tensor(t['target'],profile,val,features)
        deficit=torch.relu(tar-val) if op=='linear_at_least' else torch.relu(val-tar)
        score=torch.clamp(1.0-deficit/sig,min=0.0,max=1.0)
    elif op == 'huber_minimize':
        score = huber_penalty(val, sig, t.get('cap_units', 5))
    elif op in ('at_least','huber_at_least','at_most','huber_at_most'):
        tar = target_tensor(t['target'], profile, val, features)
        err = torch.relu(tar-val) if 'at_least' in op else torch.relu(val-tar)
        score = huber_penalty(err, sig, t.get('cap_units', 5)) if op.startswith('huber') else -(1-gaussian(err,sig))
    elif op == 'inside_range':
        low, high = [target_tensor(x, profile, val, features) for x in t['bounds']]
        if bool(torch.any(low>high)):
            raise ValueError('Invalid target bounds')
        err = torch.relu(low-val)+torch.relu(val-high)
        score = -(1-gaussian(err,sig))
    else:
        raise AssertionError('Validated operator')
    if t.get('score_mode') == 'satisfaction' and op not in ('match','linear_at_least','linear_at_most','vector_match_3d','vector_linear_distance_3d'):
        score = score+1.0
    return score


class LayeredReward:
    """Term weights normalized once, timing state reset per env; optional quality gates.

    Return tuple (task_reward, detail_by_group, aggregate_metrics).
    IMPORTANT: this class does not blend Mimic; env hook retains original blend.
    """
    def __init__(self, spec, profile=None, *, style_beta=0, approved=False):
        self.spec = validate(deepcopy(spec))
        self.profile = {} if profile is None else dict(profile)
        self.beta = number(style_beta, nonnegative=True, upper=1, name='style_beta')
        if self.beta > 0 and self.spec.get('review_required', False) and not approved:
            raise ValueError('Style interpretation requires explicit approval')
        self.selected = {}
        self.normalized_weights = {}
        for group in GROUPS:
            active = [deepcopy(t) for t in self.spec.get(group, [])
                      if t.get('enabled', True) and t['weight']>0 and not (group=='style_terms' and self.beta == 0)]
            if group in ('goal_terms','style_terms') and active:
                total = sum(t['weight'] for t in active)
                for t in active:
                    t['weight'] = t['weight']/total
            if group=='style_terms':
                for t in active:
                    t['score_mode']='satisfaction'
                    if t['operator'].startswith('huber'):
                        raise ValueError('Huber operator in Style would produce unbounded negative satisfaction')
            self.selected[group]=active
            self.normalized_weights[group]={t['name']:t['weight'] for t in active}
        if self.beta>0 and not self.selected['style_terms']:
            raise ValueError('style_beta>0 needs active style terms')
        self.constraints = [c for c in self.spec.get('quality_constraints', []) if c.get('enabled', True)]
        self.state = {}

    def reset(self, ids):
        """Call once on every environment reset, including partial vectorized resets."""
        for item in self.state.values():
            item['paid'][ids] = False
            item['active'][ids] = False
            item['previous'][ids] = 0

    def _get_state(self, name, val):
        st=self.state.get(name)
        if st is None:
            st={'paid':torch.zeros_like(val,dtype=torch.bool),
                'active':torch.zeros_like(val,dtype=torch.bool),
                'previous':torch.zeros_like(val)}
            self.state[name]=st
        elif st['paid'].shape != val.shape or st['paid'].device != val.device:
            raise ValueError(f'Batch/device changed for stateful term {name}; create new engine')
        return st

    def _constraint_mask(self,c,features,phases,ref):
        feat, phase = c['feature'],phase_key(c['phase'])
        if feat not in features or phase not in phases:
            raise ValueError(f'Missing quality constraint sensor/phase {c["name"]}')
        val,gate=features[feat],phases[phase].bool()
        if val.shape != ref.shape or gate.shape != ref.shape:
            raise ValueError('Invalid constraint batch')
        if c['operator']=='at_least':
            ok=val>=target_tensor(c['target'],self.profile,val,features)
        elif c['operator']=='at_most':
            ok=val<=target_tensor(c['target'],self.profile,val,features)
        else:
            lo,hi=[target_tensor(x,self.profile,val,features) for x in c['bounds']]
            ok=(val>=lo)&(val<=hi)
        return (~gate)|ok

    def step(self, features, phases):
        if not features or 'all' not in phases:
            raise ValueError('Missing features or all phase')
        ref=next(iter(features.values()))
        if not isinstance(ref,torch.Tensor) or ref.ndim!=1:
            raise ValueError('Features must be 1D tensors [N]')
        z=torch.zeros_like(ref)
        details={}
        sums={}
        for group in GROUPS:
            total=z.clone()
            detail={}
            for t in self.selected[group]:
                name=t['name']
                phase=phase_key(t['phase'])
                if t['feature'] not in features or phase not in phases:
                    raise ValueError(f'Missing feature or phase for term {name}: {t["feature"]}/{t["phase"]}')
                val=features[t['feature']]
                gate=phases[phase]
                if val.shape!=ref.shape or gate.shape!=ref.shape or val.device!=ref.device or gate.device!=ref.device:
                    raise ValueError(f'Invalid tensor shape/device in {name}')
                gate=gate.bool()
                raw=score_for(t,val,self.profile,features)
                mode=t.get('timing','per_step')
                if mode=='event_once':
                    st=self._get_state(name,raw)
                    effective=gate & ~st['paid']
                    st['paid'] |= effective
                    value=torch.where(effective,raw,z)
                elif mode=='potential_delta':
                    st=self._get_state(name,raw)
                    # First active sample establishes potential baseline, no free initial bonus.
                    effective=gate & st['active']
                    delta=float(t.get('discount',1.0))*raw-st['previous']
                    value=torch.where(effective,delta,z)
                    st['previous']=torch.where(gate,raw.detach(),st['previous']).detach()
                    st['active']=gate.clone()
                else:
                    value=torch.where(gate,raw,z)
                if 'time_weight' in t:
                    sched=t['time_weight']
                    feat=sched['feature']
                    if feat not in features or features[feat].shape!=ref.shape:
                        raise ValueError(f'Missing/invalid time_weight feature {feat} in {name}')
                    lo,hi=float(sched['start_step']),float(sched['end_step'])
                    progress=torch.clamp((features[feat]-lo)/(hi-lo),min=0.,max=1.)
                    factor=float(sched['start_multiplier'])+(float(sched['end_multiplier'])-float(sched['start_multiplier']))*progress
                    value=value*factor
                contrib=value*(t['weight']*float(t.get('bonus',1.0)))
                detail[name]=contrib
                total=total+contrib
            sums[group]=total
            details[group]=detail
        goal=sums['goal_terms']
        style=sums['style_terms']
        quality=-sums['quality_terms']
        violations={}
        for c in self.constraints:
            ok=self._constraint_mask(c,features,phases,ref)
            violations[c['name']]=~ok
        # Goal/Style are intentionally NOT multiplied by a discontinuous
        # binary gate. Constraints here report only; soft penalties use terms.
        task=(1-self.beta)*goal+self.beta*style-quality
        metrics={'goal':goal,'goal_after_gates':goal,'quality_penalty':quality,
                 'style':style,'style_after_gates':style,'task':task,
                 'violations':violations,
                 'goal_gate':torch.ones_like(ref,dtype=torch.bool),
                 'style_gate':torch.ones_like(ref,dtype=torch.bool)}
        return task,details,metrics


def blend(mimic,task,*,alpha=0.2):
    a=number(alpha,nonnegative=True,upper=1,name='alpha')
    if mimic.shape!=task.shape:
        raise ValueError('Mimic and task shapes differ')
    return a*mimic+(1-a)*task
