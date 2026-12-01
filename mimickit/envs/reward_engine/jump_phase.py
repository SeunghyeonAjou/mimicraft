"""Jump phase detector: takeoff / flight / landing events and built-in jump sensors.

Inputs are raw simulator state (root position, ground contact forces, optional
body positions and root velocity). Outputs per-env features and phase masks
consumed by the reward engine. Does not touch the imitation reward.
"""
from __future__ import annotations

import torch


class JumpPhaseFeatures:
    """Jump event detector (flight after >= min_flight_steps airborne steps, landing after
    >= stable_steps two-foot contact steps).

    Inputs: root_pos [N,3], ground_forces [N,B,3], actual two foot IDs.
    Optional: body_pos [N,B,3], root_vel [N,3], `extra` arbitrary sensor
    1D features [N] computed by a *verified* adapter (e.g. joint positions).

    The episode start position is captured on the first reward step after reset.
    """
    def __init__(self, n: int, device, foot_ids, min_flight_steps=3, stable_steps=3, contact_eps=.1):
        self.n = int(n)
        self.device = device
        self.foot_ids = torch.as_tensor(foot_ids,dtype=torch.long,device=device)
        if self.foot_ids.numel() != 2: raise ValueError('Need two actual foot body IDs')
        self.min_flight_steps = int(min_flight_steps)
        self.stable_steps = int(stable_steps)
        if self.min_flight_steps<1 or self.stable_steps<1: raise ValueError('Invalid consecutive-step thresholds')
        self.contact_eps = float(contact_eps)
        self.reset(torch.arange(n,device=device))

    def reset(self, idx):
        if not hasattr(self,'ready'):
            self.ready = torch.zeros(self.n,dtype=torch.bool,device=self.device)
            self.start = torch.zeros(self.n,3,device=self.device)
            self.step_index = torch.zeros(self.n,dtype=torch.long,device=self.device)
            self.flight_steps = torch.zeros(self.n,dtype=torch.long,device=self.device)
            self.seen_ground = torch.zeros(self.n,dtype=torch.bool,device=self.device)
            self.seen_flight = torch.zeros(self.n,dtype=torch.bool,device=self.device)
            self.landing_steps = torch.zeros(self.n,dtype=torch.long,device=self.device)
            self.landing_paid = torch.zeros(self.n,dtype=torch.bool,device=self.device)
            self.apex_delta = torch.zeros(self.n,device=self.device)
            self.landing_vertical_speed = torch.zeros(self.n,device=self.device)
            self.takeoff_index = torch.zeros(self.n,device=self.device)
            self.max_flight_steps = torch.zeros(self.n,device=self.device)
            self.takeoff_vertical_speed = torch.zeros(self.n,device=self.device)
        self.ready[idx] = False
        self.start[idx] = 0
        self.step_index[idx] = 0
        self.flight_steps[idx] = 0
        self.seen_ground[idx] = False
        self.seen_flight[idx] = False
        self.landing_steps[idx] = 0
        self.landing_paid[idx] = False
        self.apex_delta[idx] = 0
        self.landing_vertical_speed[idx] = 0
        self.takeoff_index[idx] = 0
        self.max_flight_steps[idx] = 0
        self.takeoff_vertical_speed[idx] = 0

    def step(self, root_pos, ground_forces, body_pos=None, root_vel=None, extra=None):
        if root_pos.shape != (self.n,3): raise ValueError('root_pos requires [N,3]')
        if ground_forces.ndim != 3 or ground_forces.shape[0] != self.n or ground_forces.shape[2] != 3:
            raise ValueError('ground_forces requires [N,B,3]')
        if not bool(torch.all((self.foot_ids >= 0) & (self.foot_ids < ground_forces.shape[1]))):
            raise ValueError('Invalid foot IDs')
        fresh = ~self.ready
        self.start[:] = torch.where(fresh[:,None],root_pos,self.start)
        self.ready[:] = True
        self.step_index += 1
        d = root_pos-self.start
        self.apex_delta[:] = torch.maximum(self.apex_delta,d[:,2])
        touching = torch.any(torch.abs(ground_forces)>self.contact_eps,dim=-1)
        foot_touch = touching[:,self.foot_ids]
        anyfoot = foot_touch.any(dim=-1)
        bothfeet = foot_touch.all(dim=-1)
        other = touching.clone()
        other[:,self.foot_ids] = False
        forbidden = other.any(dim=-1)
        airborne = ~anyfoot & ~forbidden
        self.seen_ground |= anyfoot & ~forbidden
        self.flight_steps[:] = torch.where(airborne,self.flight_steps+1,torch.zeros_like(self.flight_steps))
        previously_seen = self.seen_flight.clone()
        self.max_flight_steps[:] = torch.maximum(self.max_flight_steps, self.flight_steps.to(root_pos.dtype))
        self.seen_flight |= self.seen_ground & (self.flight_steps>=self.min_flight_steps)
        takeoff_event = self.seen_flight & ~previously_seen
        self.takeoff_index[:] = torch.where(takeoff_event,
            (self.step_index-self.flight_steps+1).to(root_pos.dtype),self.takeoff_index)
        flight = self.seen_flight & airborne & ~self.landing_paid
        candidate = self.seen_flight & bothfeet & ~forbidden & ~self.landing_paid
        first_contact = candidate & (self.landing_steps == 0)
        self.landing_steps[:] = torch.where(candidate,self.landing_steps+1,torch.zeros_like(self.landing_steps))
        if root_vel is not None:
            if root_vel.shape!=(self.n,3): raise ValueError('root_vel requires [N,3]')
            self.takeoff_vertical_speed[:] = torch.where(takeoff_event, root_vel[:,2], self.takeoff_vertical_speed)
            self.landing_vertical_speed[:] = torch.where(first_contact,root_vel[:,2].abs(),self.landing_vertical_speed)
        landed = candidate & (self.landing_steps>=self.stable_steps)
        self.landing_paid |= landed
        phases = {
            'all': torch.ones(self.n,dtype=torch.bool,device=self.device),
            'before_takeoff': ~self.seen_flight & ~airborne,
            'takeoff': takeoff_event,
            'flight': flight,
            'landing': landed,
            'after_landing': self.landing_paid & ~landed,
        }
        features = {
            'root_dx_m':d[:,0], 'root_dy_m':d[:,1], 'root_dz_m':d[:,2],
            'root_apex_dz_m':self.apex_delta.clone(),
            'feet_dx_m':torch.zeros(self.n,device=self.device,dtype=root_pos.dtype),
            'step_index':self.step_index.clone(),
            'flight_steps':self.flight_steps.clone().to(root_pos.dtype),
            'takeoff_step':self.takeoff_index.clone(),
            'airtime_steps':self.max_flight_steps.clone(),
            'takeoff_vz_m_s':self.takeoff_vertical_speed.clone(),
            'landing_vz_abs_m_s':self.landing_vertical_speed.clone(),
        }
        if body_pos is not None:
            if body_pos.ndim!=3 or body_pos.shape[0]!=self.n or body_pos.shape[-1]!=3 or body_pos.shape[1]<=int(self.foot_ids.max()):
                raise ValueError('body_pos [N,B,3] missing foot IDs')
            features['feet_dx_m'] = body_pos[:,self.foot_ids[0],0]-body_pos[:,self.foot_ids[1],0]
        else:
            features.pop('feet_dx_m')
        if root_vel is not None:
            features['root_vx_m_s']=root_vel[:,0]
            features['root_vz_m_s']=root_vel[:,2]
            features['root_speed_m_s']=torch.linalg.vector_norm(root_vel,dim=1)
            features['root_vz_abs_m_s']=root_vel[:,2].abs()
        if extra:
            for k,v in extra.items():
                if k in features: raise ValueError(f'Extra cannot overwrite built-in feature {k}')
                if not isinstance(v,torch.Tensor) or v.shape!=(self.n,):
                    raise ValueError(f'Extra feature {k!r} requires tensor [N]')
                features[k]=v
        diagnostics = {'landed':landed, 'flight':flight, 'takeoff_event':takeoff_event,
                       'airborne':airborne,'forbidden_contact':forbidden,
                       'seen_flight':self.seen_flight.clone(),
                       'landing_paid':self.landing_paid.clone()}
        return features, phases, diagnostics
