"""Generic, composable phase expressions. No motion/style recipe is stored here.

Semantics:
  after(E)           starts the step AFTER pulse E and persists
  before(E)          ends immediately BEFORE pulse E (event step excluded)
  between(A,B)       starts ON A, ends BEFORE B
  within_after(E,n)  starts step AFTER E for exactly n steps
  all_of/any_of/not  boolean composition
  when               instant scalar sensor condition
Events must be named one-step pulses, not sustained masks.
"""
from __future__ import annotations
import json, math
import torch


def phase_key(expr):
    return expr if isinstance(expr,str) else 'expr:'+json.dumps(expr,sort_keys=True,separators=(',',':'))


def dependencies(expr):
    if isinstance(expr,str): return {expr},set()
    if not isinstance(expr,dict) or len(expr)!=1: raise ValueError('Phase must be string or one-key expression')
    op,arg=next(iter(expr.items()))
    if op in ('after','before'):
        if not isinstance(arg,str) or not arg: raise ValueError(f'{op} expects an event name')
        return set(),{arg}
    if op=='between':
        if not isinstance(arg,list) or len(arg)!=2 or not all(isinstance(v,str) and v for v in arg) or arg[0]==arg[1]:
            raise ValueError('between needs two distinct event names')
        return set(),set(arg)
    if op=='within_after':
        if not isinstance(arg,dict) or set(arg)!={'event','steps'} or not isinstance(arg['event'],str) or type(arg['steps']) is not int or arg['steps']<1 or arg['steps']>10000:
            raise ValueError('within_after requires {event: name, steps: 1..10000}')
        return set(),{arg['event']}
    if op in ('all_of','any_of'):
        if not isinstance(arg,list) or not 1<=len(arg)<=16: raise ValueError(f'{op} needs 1..16 phases')
        masks,events=set(),set()
        for item in arg:
            a,b=dependencies(item);masks|=a;events|=b
        return masks,events
    if op=='not': return dependencies(arg)
    if op=='when':
        if not isinstance(arg,dict) or not isinstance(arg.get('feature'),str): raise ValueError('when needs feature')
        if arg.get('operator') not in ('at_least','at_most','inside_range'): raise ValueError('Unsupported when operator')
        if arg['operator']=='inside_range':
            bounds=arg.get('bounds')
            if not isinstance(bounds,list) or len(bounds)!=2 or not all(type(x) in (float,int) and math.isfinite(x) for x in bounds) or bounds[0]>bounds[1]:
                raise ValueError('when range requires two ordered finite numbers')
        elif type(arg.get('target')) not in (int,float) or not math.isfinite(arg['target']):
            raise ValueError('when target must be finite number')
        return set(),set()
    raise ValueError(f'Unknown phase expression {op}')


class PhaseComposer:
    def __init__(self,n,device,expressions,base_phases,event_names):
        self.n=n;self.device=torch.device(device)
        self.base_phases=set(base_phases)
        self.event_names=set(event_names)
        self.expressions={phase_key(x):x for x in expressions if isinstance(x,dict)}
        self.seen={name:torch.zeros(n,device=self.device,dtype=torch.bool) for name in event_names}
        self.age={name:torch.zeros(n,device=self.device,dtype=torch.long) for name in event_names}
        for ex in expressions:
            masks,events=dependencies(ex)
            if unknown:=masks-(self.base_phases|self.event_names): raise ValueError(f'Unknown phase masks: {sorted(unknown)}')
            if unknown:=events-self.event_names: raise ValueError(f'Unknown event pulses: {sorted(unknown)}')
        if len(self.expressions)>40: raise ValueError('Too many phase expressions')

    def reset(self,ids):
        for e in self.seen:
            self.seen[e][ids]=False
            self.age[e][ids]=0

    def step(self,features,base):
        previous={k:v.clone() for k,v in self.seen.items()}
        for name in self.seen:
            if name not in base: raise ValueError(f'Missing event {name}')
            pulse=base[name].bool()
            if pulse.shape!=(self.n,) or pulse.device!=self.device: raise ValueError(f'Event shape/device {name}')
            self.age[name]=torch.where(pulse,torch.zeros_like(self.age[name]),self.age[name]+previous[name].long())
            self.seen[name]|=pulse

        def eval_(ex):
            if isinstance(ex,str):return base[ex].bool()
            op,a=next(iter(ex.items()))
            if op=='after':return previous[a] & ~base[a].bool()
            if op=='before':return ~self.seen[a]
            if op=='between':return self.seen[a[0]] & ~self.seen[a[1]]
            if op=='within_after':return previous[a['event']] & ~base[a['event']].bool() & (self.age[a['event']]<=a['steps'])
            if op=='all_of':
                result=torch.ones(self.n,device=self.device,dtype=torch.bool)
                for item in a:result &= eval_(item)
                return result
            if op=='any_of':
                result=torch.zeros(self.n,device=self.device,dtype=torch.bool)
                for item in a:result |= eval_(item)
                return result
            if op=='not':return ~eval_(a)
            if op=='when':
                x=features.get(a['feature'])
                if x is None or x.shape!=(self.n,) or x.device!=self.device: raise ValueError(f'Missing or invalid phase feature {a["feature"]}')
                if a['operator']=='at_least':return x>=float(a['target'])
                if a['operator']=='at_most':return x<=float(a['target'])
                return (x>=float(a['bounds'][0])) & (x<=float(a['bounds'][1]))
            raise AssertionError('validated phase')
        return {key:eval_(ex) for key,ex in self.expressions.items()}


def phase_features(expr):
    if isinstance(expr,str):return set()
    op,arg=next(iter(expr.items()))
    if op=='when':return {arg['feature']}
    if op in ('all_of','any_of'):
        out=set()
        for x in arg:out|=phase_features(x)
        return out
    if op=='not':return phase_features(arg)
    return set()
