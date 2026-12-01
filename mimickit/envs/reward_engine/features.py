"""Motion-independent geometric scalar features.

Inputs are explicit Torch tensors. Quaternion layout and forward axis MUST be
specified by the runtime config; no guessed rig IDs or quaternion conventions.
All local-frame X/Y refer to forward/left, regardless of native model axis.
"""
from __future__ import annotations
import torch
from .base_features import FeatureBank as _BaseFeatureBank

NEW_KINDS = {
    'body_relative_heading_yaw_rad', 'body_yaw_difference_rad',
    'body_contact_slip_step_m',
}
COORD_KINDS = {'root_delta_axis','root_velocity_axis','body_axis_delta','body_distance'}


def _rotate(q, v, order):
    if order == 'wxyz':
        w, xyz = q[..., 0:1], q[..., 1:4]
    elif order == 'xyzw':
        w, xyz = q[..., 3:4], q[..., 0:3]
    else:
        raise ValueError('Quaternion order must be explicitly specified as wxyz or xyzw')
    unit_err = (q.square().sum(-1) - 1).abs()
    if not torch.isfinite(q).all() or bool((unit_err > .05).any()):
        raise ValueError('Invalid or non-normalized body/root quaternion')
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    if order == 'wxyz':w, xyz = q[..., 0:1], q[..., 1:4]
    else:w, xyz = q[..., 3:4], q[..., 0:3]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w*t + torch.cross(xyz, t, dim=-1)


def _forward(quaternion, order, axis):
    forward = torch.zeros_like(quaternion[..., :3])
    forward[..., 0 if axis == 'x' else 1] = 1
    unit_world = _rotate(quaternion, forward, order)
    planar = unit_world[..., :2]
    norm = torch.linalg.vector_norm(planar, dim=-1, keepdim=True)
    if bool((norm < 1e-4).any()):
        raise ValueError('Heading undefined: forward vector nearly vertical')
    return planar / norm


def _local_xy(vector, heading):
    x = (vector[..., :2] * heading).sum(-1)
    y = -vector[..., 0]*heading[..., 1] + vector[..., 1]*heading[..., 0]
    return torch.stack((x, y), -1)


def _angle_between(a, b):
    cross = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    dot = (a*b).sum(-1)
    return torch.atan2(cross, dot)


class FeatureBank(_BaseFeatureBank):
    def __init__(self, n, device, definitions, rig=None, contact_eps=.1, frame=None):
        self.frame = frame or {}
        self.advanced = {}
        legacy = {}
        for name, definition in definitions.items():
            kind = definition.get('kind')
            coord = definition.get('frame', 'world')
            if kind in NEW_KINDS or (kind in COORD_KINDS and coord != 'world'):
                self.advanced[name] = definition
            else:
                legacy[name] = definition
        if self.advanced:
            if set(self.frame) != {'quat_order','forward_axis'} or self.frame.get('quat_order') not in ('wxyz','xyzw') or self.frame.get('forward_axis') not in ('x','y'):
                raise ValueError('Advanced coordinate features require rig_frame {quat_order, forward_axis}, both explicit')
        for name, cfg in self.advanced.items():
            kind = cfg['kind']
            if kind not in NEW_KINDS | COORD_KINDS:
                raise ValueError(f'Unsupported kind {kind}')
            if kind in COORD_KINDS and cfg.get('frame') not in ('heading_initial','heading_current'):
                raise ValueError('Coordinate frame must be heading_initial or heading_current')
            if kind in ('body_relative_heading_yaw_rad','body_yaw_difference_rad','body_contact_slip_step_m'):
                if not isinstance(cfg.get('a'),str):raise ValueError(f'{kind} requires named body a')
            if kind=='body_yaw_difference_rad' and not isinstance(cfg.get('b'),str):raise ValueError('Two body names required')
            if kind=='body_contact_slip_step_m' and cfg.get('frame','world')!='world':
                raise ValueError('Slip distance is planar world displacement between frames')
            if kind in COORD_KINDS and kind != 'body_distance' and cfg.get('axis') not in ('x','y'):
                raise ValueError('Local heading features support only x=forward or y=left')
        super().__init__(n,device,legacy,rig=rig,contact_eps=contact_eps)
        self.origin_heading = torch.zeros(n,2,device=self.device)
        self.last_body_xy = None
        self.last_touch = None

    def reset(self, ids):
        super().reset(ids)
        ids=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        self.origin_heading[ids]=0
        if self.last_touch is not None: self.last_touch[ids]=False
        if self.last_body_xy is not None: self.last_body_xy[ids]=0

    def step(self, sources):
        fresh=(~self.started).clone()
        out=super().step(sources)
        if not self.advanced:return out
        q=self._source(sources,'root_rot',2,lastdim=4)
        heading=_forward(q,self.frame['quat_order'],self.frame['forward_axis'])
        self.origin_heading=torch.where(fresh[:,None],heading,self.origin_heading)
        positions=sources.get('body_pos')
        rotations=sources.get('body_rot')
        forces=sources.get('contact_forces')
        root=sources.get('root_pos')
        vel=sources.get('root_vel')
        for name,cfg in self.advanced.items():
            kind=cfg['kind']; coordinate=cfg.get('frame','world')
            h=self.origin_heading if coordinate=='heading_initial' else heading
            if kind=='root_delta_axis':
                r=self._source(sources,'root_pos',2,lastdim=3)
                result=_local_xy(r-self.start,h)[:,0 if cfg['axis']=='x' else 1]
            elif kind=='root_velocity_axis':
                v=self._source(sources,'root_vel',2,lastdim=3)
                result=_local_xy(v,h)[:,0 if cfg['axis']=='x' else 1]
            elif kind in ('body_axis_delta','body_distance'):
                pos=self._source(sources,'body_pos',3,lastdim=3)
                a=self._body_idx(cfg['a'],pos.shape[1]);b=self._body_idx(cfg['b'],pos.shape[1])
                d=pos[:,a]-pos[:,b]
                result=_local_xy(d,h)[:,0 if cfg['axis']=='x' else 1] if kind=='body_axis_delta' else torch.linalg.vector_norm(d,dim=1)
            elif kind in ('body_relative_heading_yaw_rad','body_yaw_difference_rad'):
                rot=self._source(sources,'body_rot',3,lastdim=4)
                a=self._body_idx(cfg['a'],rot.shape[1])
                fa=_forward(rot[:,a],self.frame['quat_order'],self.frame['forward_axis'])
                if kind=='body_relative_heading_yaw_rad': fb=heading
                else:
                    b=self._body_idx(cfg['b'],rot.shape[1])
                    fb=_forward(rot[:,b],self.frame['quat_order'],self.frame['forward_axis'])
                result=_angle_between(fb,fa)
            elif kind=='body_contact_slip_step_m':
                pos=self._source(sources,'body_pos',3,lastdim=3)
                force=self._source(sources,'contact_forces',3,lastdim=3)
                a=self._body_idx(cfg['a'],pos.shape[1])
                if force.shape[1]!=pos.shape[1]:raise ValueError('Body/contact indexing must refer to same body table')
                if self.last_body_xy is None:
                    self.last_body_xy=pos[:,:,:2].clone()
                    self.last_touch=torch.zeros((self.n,pos.shape[1]),device=self.device,dtype=torch.bool)
                if self.last_body_xy.shape!=(self.n,pos.shape[1],2):raise ValueError('Body count changed')
                touch=torch.linalg.vector_norm(force,dim=-1)>self.contact_eps
                was=self.last_touch[:,a]&touch[:,a]
                delta=torch.linalg.vector_norm(pos[:,a,:2]-self.last_body_xy[:,a,:],dim=-1)
                result=torch.where(was,delta,torch.zeros_like(delta))
            else: raise AssertionError(kind)
            if cfg.get('absolute',False):result=result.abs()
            if result.shape!=(self.n,) or not torch.isfinite(result).all():raise ValueError(f'Invalid scalar feature {name}')
            out[name]=result
        if any(x['kind']=='body_contact_slip_step_m' for x in self.advanced.values()):
            self.last_body_xy=positions[:,:,:2].clone()
            self.last_touch=(torch.linalg.vector_norm(forces,dim=-1)>self.contact_eps).clone()
        return out
