"""Declarative scalar Feature Bank; no game-specific reward rules or guessed rig IDs.

Available raw tensor channels: root_pos [N,3], root_vel [N,3], body_pos [N,B,3],
contact_forces [N,B,3], dof_pos [N,D], dof_vel [N,D].
Feature definitions refer to verified logical body/DOF names supplied by the caller.
"""
from __future__ import annotations
import torch

AXIS={'x':0,'y':1,'z':2}
KINDS=('root_delta_axis','root_velocity_axis','root_speed',
       'root_apex_delta_z', 'body_axis_delta','body_distance',
       'dof_group_rms_speed','dof_group_mean_abs_offset',
       'body_contact','external_scalar','dof_target_mae')


class FeatureBank:
    def __init__(self, n, device, definitions, rig=None, contact_eps=0.1):
        self.n=int(n)
        self.device=torch.device(device)
        self.definitions=dict(definitions)
        self.rig={} if rig is None else dict(rig)
        self.contact_eps=float(contact_eps)
        self.started=torch.zeros(n,device=self.device,dtype=torch.bool)
        self.start=torch.zeros(n,3,device=self.device)
        self.apex=torch.zeros(n,device=self.device)
        for name, cfg in self.definitions.items():
            if not isinstance(name,str) or not name or not isinstance(cfg,dict) or cfg.get('kind') not in KINDS:
                raise ValueError(f'Invalid feature binding: {name}')

    def reset(self,ids):
        ids=torch.as_tensor(ids,device=self.device,dtype=torch.long)
        self.started[ids]=False
        self.start[ids]=0
        self.apex[ids]=0

    def _source(self, sources, key, nd, *, lastdim=None):
        x=sources.get(key)
        if not isinstance(x,torch.Tensor) or x.ndim!=nd or x.shape[0]!=self.n or x.device!=self.device:
            raise ValueError(f'Required {key} as [{self.n},...] torch.Tensor on {self.device}')
        if lastdim is not None and x.shape[-1]!=lastdim:
            raise ValueError(f'{key} requires final dimension {lastdim}')
        return x

    def _body_idx(self,key,size):
        body_map=self.rig.get('bodies',{})
        if key not in body_map:
            raise ValueError(f'Unverified body {key!r}: supply rig.bodies mapping')
        idx=body_map[key]
        if isinstance(idx,bool) or not isinstance(idx,int) or not 0<=idx<size:
            raise ValueError(f'Invalid body ID for {key!r}: {idx!r}')
        return idx

    def _dofs(self,key,size):
        m=self.rig.get('dof_groups',{})
        if key not in m or not isinstance(m[key],list) or not m[key]:
            raise ValueError(f'Unverified DOF group {key!r}')
        ids=m[key]
        if any(isinstance(i,bool) or not isinstance(i,int) or i<0 or i>=size for i in ids):
            raise ValueError(f'Invalid DOF IDs in {key!r}')
        if len(ids)!=len(set(ids)):
            raise ValueError('Duplicate DOF ids')
        return ids

    def step(self,sources):
        if not isinstance(sources,dict):
            raise ValueError('sources must be dict')
        if not self.started.all():
            root=self._source(sources,'root_pos',2,lastdim=3)
            fresh=~self.started
            self.start=torch.where(fresh[:,None],root,self.start)
            self.started |= fresh
        feats={}
        for name,cfg in self.definitions.items():
            kind=cfg['kind']
            if kind in ('root_delta_axis','root_apex_delta_z'):
                r=self._source(sources,'root_pos',2,lastdim=3)
                if kind=='root_delta_axis':
                    val=(r-self.start)[:,AXIS[cfg['axis']]]
                else:
                    self.apex=torch.maximum(self.apex,(r-self.start)[:,2])
                    val=self.apex.clone()
            elif kind in ('root_velocity_axis','root_speed'):
                vel=self._source(sources,'root_vel',2,lastdim=3)
                val=vel[:,AXIS[cfg['axis']]] if kind=='root_velocity_axis' else torch.linalg.vector_norm(vel,dim=1)
            elif kind in ('body_axis_delta','body_distance'):
                pos=self._source(sources,'body_pos',3,lastdim=3)
                a=self._body_idx(cfg['a'],pos.shape[1]);b=self._body_idx(cfg['b'],pos.shape[1])
                diff=pos[:,a,:]-pos[:,b,:]
                val=diff[:,AXIS[cfg['axis']]] if kind=='body_axis_delta' else torch.linalg.vector_norm(diff,dim=1)
            elif kind in ('dof_group_rms_speed','dof_group_mean_abs_offset'):
                key='dof_vel' if kind=='dof_group_rms_speed' else 'dof_pos'
                data=self._source(sources,key,2)
                ids=self._dofs(cfg['group'],data.shape[1])
                if kind=='dof_group_rms_speed':
                    val=data[:,ids].square().mean(dim=1).sqrt()
                else:
                    neutral=cfg.get('neutral')
                    if not isinstance(neutral,list) or len(neutral)!=len(ids):
                        raise ValueError('Verified neutral positions required for DOF offset')
                    off=torch.as_tensor(neutral,dtype=data.dtype,device=data.device)
                    val=(data[:,ids]-off).abs().mean(dim=1)
            elif kind=='dof_target_mae':
                # Generic, strictly verified common-DOF target tracking.
                # Caller must generate indices from a validated rig map; there
                # is no implicit assumption that simulator index == common index.
                data=self._source(sources,'dof_pos',2)
                ids=cfg.get('indices');targets=cfg.get('targets_rad')
                if not isinstance(ids,list) or not ids or len(ids)>64 or any(type(i) is not int or i<0 or i>=data.shape[1] for i in ids) or len(set(ids))!=len(ids):
                    raise ValueError(f'Invalid verified common DOF indices in {name}')
                if not isinstance(targets,list) or len(targets)!=len(ids) or any(type(v) not in (int,float) or not __import__('math').isfinite(v) for v in targets):
                    raise ValueError(f'Invalid target joint angles in {name}')
                target=torch.as_tensor(targets,device=data.device,dtype=data.dtype)
                val=(data[:,ids]-target).abs().mean(dim=1)
            elif kind=='body_contact':
                force=self._source(sources,'contact_forces',3,lastdim=3)
                idx=self._body_idx(cfg['body'],force.shape[1])
                val=(torch.linalg.vector_norm(force[:,idx,:],dim=1)>self.contact_eps).to(force.dtype)
            elif kind=='external_scalar':
                external=sources.get('external',{})
                if cfg['key'] not in external:
                    raise ValueError(f'Adapter must provide external scalar: {cfg["key"]}')
                val=external[cfg['key']]
            else:
                raise ValueError(kind)
            if bool(cfg.get('absolute',False)):
                val=val.abs()
            if not isinstance(val,torch.Tensor) or val.shape!=(self.n,) or val.device!=self.device:
                raise ValueError(f'{name} must be scalar tensor [{self.n}] on {self.device}')
            feats[name]=val
        return feats
