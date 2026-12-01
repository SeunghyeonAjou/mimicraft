"""Generic hysteretic threshold pulses. Upward and downward crossing supported.

Event detector is independent of motions; an adapter supplies source features and
prerequisite phases. Event names cannot collide with any built-in phase.
"""
from __future__ import annotations
import math
import torch


def validate_rules(rules,reserved_phases):
    if not isinstance(rules,list):raise ValueError('event_rules must be list')
    seen=set(reserved_phases)
    for r in rules:
        if not isinstance(r,dict) or not isinstance(r.get('name'),str) or not r['name'] or r['name'] in seen:
            raise ValueError(f'Duplicate or reserved event name: {r.get("name") if isinstance(r,dict) else r}')
        seen.add(r['name'])
        if not isinstance(r.get('feature'),str) or not r['feature']:
            raise ValueError('event feature name required')
        if r.get('requires_phase','all') not in reserved_phases:
            raise ValueError('event requires_phase must be a built-in mask; event chains need explicit design')
        if r.get('direction') not in ('rising','falling'):
            raise ValueError('event direction must be rising or falling')
        arm_key='arm_below' if r['direction']=='rising' else 'arm_above'
        fire_key='trigger_above' if r['direction']=='rising' else 'trigger_below'
        a,b=r.get(arm_key),r.get(fire_key)
        if type(a) not in (int,float) or type(b) not in (int,float) or not math.isfinite(a) or not math.isfinite(b):
            raise ValueError('event thresholds must be finite numbers')
        if r['direction']=='rising' and not a<b or r['direction']=='falling' and not a>b:
            raise ValueError('event thresholds must provide a hysteresis interval')
        if type(r.get('min_consecutive',1)) is not int or not 1<=r.get('min_consecutive',1)<=100:
            raise ValueError('min_consecutive must be 1..100')
        if type(r.get('once_per_episode',True)) is not bool:
            raise ValueError('once_per_episode must be bool')
        cap=r.get('max_occurrences')
        if cap is not None:
            if type(cap) is not int or not 1<=cap<=1000:
                raise ValueError('max_occurrences must be integer 1..1000')
            if r.get('once_per_episode',True) and cap!=1:
                raise ValueError('once_per_episode=true only allows max_occurrences=1')
    return rules


class ThresholdEvents:
    def __init__(self,n,device,rules,reserved_phases):
        self.n=int(n);self.device=torch.device(device)
        self.rules=validate_rules(list(rules),set(reserved_phases))
        self.state={r['name']:{'armed':torch.zeros(n,dtype=torch.bool,device=self.device),
                 'fired':torch.zeros(n,dtype=torch.bool,device=self.device),
                 'consecutive':torch.zeros(n,dtype=torch.long,device=self.device),
                 'count':torch.zeros(n,dtype=torch.long,device=self.device)} for r in self.rules}

    def reset(self,ids):
        for st in self.state.values():
            st['armed'][ids]=False;st['fired'][ids]=False;st['consecutive'][ids]=0;st['count'][ids]=0

    def step(self,features,phases):
        outputs={}
        for r in self.rules:
            x=features.get(r['feature'])
            if x is None or not isinstance(x,torch.Tensor) or x.shape!=(self.n,) or x.device!=self.device:
                raise ValueError(f'Event feature {r["feature"]} absent or invalid')
            pre=phases[r.get('requires_phase','all')].bool()
            if pre.shape!=(self.n,) or pre.device!=self.device:raise ValueError('Event prerequisite invalid')
            st=self.state[r['name']]
            eligible=pre & (~st['fired'] if r.get('once_per_episode',True) else torch.ones_like(pre))
            if r.get('max_occurrences') is not None:
                eligible &= st['count']<int(r['max_occurrences'])
            if r['direction']=='rising':
                arming=x<float(r['arm_below'])
                triggering=x>float(r['trigger_above'])
            else:
                arming=x>float(r['arm_above'])
                triggering=x<float(r['trigger_below'])
            st['armed']=(st['armed']| (eligible&arming)) & eligible
            hit=eligible&st['armed']&triggering
            st['consecutive']=torch.where(hit,st['consecutive']+1,torch.zeros_like(st['consecutive']))
            pulse=hit&(st['consecutive']>=r.get('min_consecutive',1))
            st['fired']|=pulse
            st['count']+=pulse.long()
            st['armed'] &= ~pulse
            st['consecutive']=torch.where(pulse,torch.zeros_like(st['consecutive']),st['consecutive'])
            outputs[r['name']]=pulse
        return outputs
