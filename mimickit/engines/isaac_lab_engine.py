"""MimicKit Isaac Lab engine ported to Isaac Lab 3.0.0-beta2(-post1).

Modified by Mimicraft from MimicKit ``engines/isaac_lab_engine.py`` (Apache-2.0).

Drop-in replacement for MimicKit ``engines/isaac_lab_engine.py`` targeting
Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2-post1.

Isaac Lab 3.0 migrations in this backend:
- Native XYZW quaternions end-to-end (no WXYZ compatibility conversion).
- Explicit ``ProxyArray.torch`` access for asset/sensor state.
- Explicit ``*_index`` state-write and command APIs.
- Legacy ``isaacsim.core.cloner.Cloner`` removed.
- Environment roots are laid out with ``isaaclab.cloner.grid_transforms`` and
  ``usd_replicate``.
- MimicKit's original heterogeneous clone-group semantics are preserved and
  executed with ``isaaclab_physx.cloner.physx_replicate`` +
  ``isaaclab.cloner.usd_replicate``.
- Inter-environment collision isolation uses ``isaaclab.cloner.filter_collisions``.

The public MimicKit engine contract is intentionally kept intact.
"""

from isaaclab.app import AppLauncher

import carb

import numpy as np
import os
import torch
import time

import engines.engine as engine
import engines.isaac_lab_recorder as isaac_lab_recorder
from util.logger import Logger
import util.torch_util as torch_util

ENV_PATH_TEMPLATE = "/World/envs/env_{}"
OBJ_PATH_TEMPLATE = "/World/envs/env_{}/obj_{}"
GROUND_PATH = "/World/ground"
LIGHT_PATH = "/World/Light"

def _torch_view(value):
    """Return a Torch view for Isaac Lab 3.0 ProxyArray or a Torch tensor unchanged."""
    return value.torch if hasattr(value, "torch") else value


def _xyzw_identity(dtype=np.float32):
    """Identity quaternion in Isaac Lab 3.0 / MimicKit XYZW convention."""
    return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=dtype)


def str_to_key_code(key_str):
    key_name = key_str.upper()

    if (key_str == "ESC"):
        key_name = "ESCAPE"
    elif (key_str == "RETURN"):
        key_name = "ENTER"
    elif (key_str == "DELETE"):
        key_name = "DEL"
    elif (len(key_str) == 1 and key_str.isdigit()):
        key_name = "KEY_" + key_str
    
    key_code = getattr(carb.input.KeyboardInput, key_name)
    return key_code

class ObjCfg:
    def __init__(self, obj_type, asset_file, is_visual, enable_self_collisions, 
                fix_root, start_pos, start_rot, color, disable_motors):
        self.obj_type = obj_type
        self.asset_file = asset_file
        self.is_visual = is_visual
        self.enable_self_collisions = enable_self_collisions
        self.fix_root = fix_root
        self.start_pos = start_pos
        self.start_rot = start_rot
        self.color = color
        self.disable_motors = disable_motors
        return
    
    def is_valid_clone(self, other):
        is_same = self.obj_type == other.obj_type
        is_same &= self.asset_file == other.asset_file
        is_same &= self.is_visual == other.is_visual
        is_same &= self.enable_self_collisions == other.enable_self_collisions
        is_same &= self.fix_root == other.fix_root
        is_same &= self.disable_motors == other.disable_motors
        return is_same


class IsaacLabEngine(engine.Engine):
    def __init__(self, config, num_envs, device, visualize, record_video=False):
        super().__init__(visualize=visualize)

        self._device = device
        sim_freq = config.get("sim_freq", 60)
        control_freq = config.get("control_freq", 10)
        assert(sim_freq >= control_freq and sim_freq % control_freq == 0), \
            "Simulation frequency must be a multiple of the control frequency"

        self._timestep = 1.0 / control_freq
        self._sim_steps = int(sim_freq / control_freq)
        sim_timestep = 1.0 / sim_freq

        if (visualize):
            record_video = False

        self._create_simulator(sim_timestep, visualize, record_video)

        self._env_spacing = config["env_spacing"]
        self._obj_cfgs = []
        self._obj_control_modes = []
        
        if ("control_mode" in config):
            self._control_mode = engine.ControlMode[config["control_mode"]]
        else:
            self._control_mode = engine.ControlMode.none

        self._env_offsets = self._compute_env_offsets(num_envs)
        self._build_ground()
        
        if (visualize or record_video):
            self._build_lights()
            self._build_camera()

        if (visualize):
            self._build_draw_interface()
            self._setup_keyboard()

        if (record_video):
            self._recording = False
            self._build_video_recorder()
        
        return
    
    def get_name(self):
        return "isaac_lab"
    
    def create_env(self):
        env_id = len(self._obj_cfgs)
        assert(env_id < self.get_num_envs())

        self._obj_cfgs.append([])
        return env_id
    
    def initialize_sim(self):
        self._validate_envs()

        # Isaac Lab 3.0 direct-cloning lifecycle:
        #   env roots -> representative object prims -> PhysX/USD replication
        #   -> aggregate views/sensors -> collision filtering -> reset.
        self._build_envs()
        self._build_objs()

        self._build_ground_contact_sensors()
        self._filter_env_collisions()

        Logger.print("Initializing simulation...")

        self._sim.reset()

        self._build_body_order_tensors()
        self._build_sensor_order_tensors()
        self._build_sim_tensors()
        self._apply_initial_root_states()
        return
    
    def step(self):
        self._update_reset_objs()

        if (self.enabled_record_video() and self._recording):
            self._video_recorder.capture_frame()
        
        for i in range(self._sim_steps):
            self._pre_sim_step()
            self._sim_step()
            self._post_sim_step()
            
        self._clear_forces()
        return

    def create_obj(self, env_id, obj_type, asset_file, name, is_visual=False, enable_self_collisions=True, 
                   fix_root=False, start_pos=None, start_rot=None, 
                   color=None, disable_motors=False):
        # Isaac Lab 3.0 uses XYZW natively. MimicKit also exposes XYZW,
        # so no quaternion reordering is required at the engine boundary.
        if (start_rot is None):
            start_rot = _xyzw_identity()
        else:
            start_rot = np.asarray(start_rot, dtype=np.float32).copy()

        if (start_pos is None):
            start_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            start_pos = np.asarray(start_pos, dtype=np.float32).copy()

        # In the Lab-3 backend object start poses are environment-local.
        # ``/World/envs/env_i`` carries the grid transform; world-space state
        # reads/writes are converted through ``self._env_origins``.
        obj_cfg = ObjCfg(obj_type=obj_type,
                         asset_file=asset_file, 
                         is_visual=is_visual, 
                         enable_self_collisions=enable_self_collisions,
                         fix_root=fix_root, 
                         start_pos=start_pos, 
                         start_rot=start_rot,
                         color=color, 
                         disable_motors=disable_motors)
        
        obj_id = len(self._obj_cfgs[env_id])
        self._obj_cfgs[env_id].append(obj_cfg)
        
        return obj_id
    
    def set_cmd(self, obj_id, cmd):
        obj = self._objs[obj_id]
        dof_order_common2sim = self._dof_order_common2sim[obj_id]
        sim_cmd = cmd[:, dof_order_common2sim]

        if (self._control_mode == engine.ControlMode.none):
            pass
        elif (self._control_mode == engine.ControlMode.pos):
            obj.set_joint_position_target_index(target=sim_cmd)
        elif (self._control_mode == engine.ControlMode.vel):
            obj.set_joint_velocity_target_index(target=sim_cmd)
        elif (self._control_mode == engine.ControlMode.torque):
            obj.set_joint_effort_target_index(target=sim_cmd)
        elif (self._control_mode == engine.ControlMode.pd_explicit):
            obj.set_joint_position_target_index(target=sim_cmd)
        else:
            assert(False), "Unsupported control mode: {}".format(self._control_mode)
        return
    
    def set_camera_pose(self, pos, look_at):
        env_offset = self._env_offsets[0].cpu().numpy()
        cam_pos = pos.copy()
        cam_look_at = look_at.copy()

        cam_pos[:2] += env_offset
        cam_look_at[:2] += env_offset
        self._sim.set_camera_view(eye=cam_pos, target=cam_look_at)
        return
    
    def get_camera_pos(self):
        cam_state_pos = self._camera_state.position_world
        env_offset = self._env_offsets[0].cpu().numpy()
        cam_pos = np.array([cam_state_pos[0] - env_offset[0], 
                            cam_state_pos[1] - env_offset[1], 
                            cam_state_pos[2]])
        return cam_pos
    
    def get_camera_dir(self):
        cam_state_pos = self._camera_state.position_world
        cam_state_target = self._camera_state.target_world
        cam_delta = np.array([cam_state_target[0] - cam_state_pos[0],
                              cam_state_target[1] - cam_state_pos[1],
                              cam_state_target[2] - cam_state_pos[2]])
        cam_dir = cam_delta / np.linalg.norm(cam_delta)
        return cam_dir
    
    def render(self):
        self._sim.render()
        self._draw_interface.clear_lines()
        super().render()
        return
    
    def get_timestep(self):
        return self._timestep
    
    def get_sim_timestep(self):
        dt = self._sim.get_physics_dt()
        return dt
    
    def get_num_envs(self):
        return self._env_offsets.shape[0]
    
    def get_gravity(self):
        gravity = np.array(self._sim.cfg.gravity)
        return gravity
    
    def get_objs_per_env(self):
        return len(self._obj_cfgs[0])
    
    def get_root_pos(self, obj_id):
        obj = self._objs[obj_id]
        root_pose_w = _torch_view(obj.data.root_link_pose_w)
        root_pos = root_pose_w[:, :3].clone()
        root_pos -= self._env_origins
        return root_pos
    
    def get_root_rot(self, obj_id):
        obj = self._objs[obj_id]
        root_pose_w = _torch_view(obj.data.root_link_pose_w)
        return root_pose_w[:, 3:]
    
    def get_root_vel(self, obj_id):
        obj = self._objs[obj_id]
        root_vel_w = _torch_view(obj.data.root_link_vel_w)
        return root_vel_w[:, :3]
    
    def get_root_ang_vel(self, obj_id):
        obj = self._objs[obj_id]
        root_vel_w = _torch_view(obj.data.root_link_vel_w)
        return root_vel_w[:, 3:]
    
    def get_dof_pos(self, obj_id):
        obj = self._objs[obj_id]
        dof_pos = _torch_view(obj.data.joint_pos)

        dof_order_sim2common = self._dof_order_sim2common[obj_id]
        dof_pos = dof_pos[:, dof_order_sim2common]
        return dof_pos
    
    def get_dof_vel(self, obj_id):
        obj = self._objs[obj_id]
        dof_vel = _torch_view(obj.data.joint_vel)

        dof_order_sim2common = self._dof_order_sim2common[obj_id]
        dof_vel = dof_vel[:, dof_order_sim2common]
        return dof_vel
    
    def get_dof_forces(self, obj_id):
        obj = self._objs[obj_id]
        dof_forces = _torch_view(obj.data.applied_torque)

        dof_order_sim2common = self._dof_order_sim2common[obj_id]
        dof_forces = dof_forces[:, dof_order_sim2common]
        return dof_forces
    
    def get_body_pos(self, obj_id):
        obj = self._objs[obj_id]
        body_pose_w = _torch_view(obj.data.body_link_pose_w)
        body_pos = body_pose_w[:, :, :3].clone()

        body_order_sim2common = self._body_order_sim2common[obj_id]
        body_pos = body_pos[:, body_order_sim2common, :]

        env_origins = self._env_origins.unsqueeze(-2)
        body_pos -= env_origins
        return body_pos
    
    def get_body_rot(self, obj_id):
        obj = self._objs[obj_id]
        body_pose_w = _torch_view(obj.data.body_link_pose_w)
        body_rot_xyzw = body_pose_w[:, :, 3:]

        body_order_sim2common = self._body_order_sim2common[obj_id]
        return body_rot_xyzw[:, body_order_sim2common, :]
    
    def get_body_vel(self, obj_id):
        obj = self._objs[obj_id]
        body_link_vel_w = _torch_view(obj.data.body_link_vel_w)
        body_vel = body_link_vel_w[:, :, :3]

        body_order_sim2common = self._body_order_sim2common[obj_id]
        body_vel = body_vel[:, body_order_sim2common, :]
        return body_vel
    
    def get_body_ang_vel(self, obj_id):
        obj = self._objs[obj_id]
        body_link_vel_w = _torch_view(obj.data.body_link_vel_w)
        body_ang_vel = body_link_vel_w[:, :, 3:]

        body_order_sim2common = self._body_order_sim2common[obj_id]
        body_ang_vel = body_ang_vel[:, body_order_sim2common, :]
        return body_ang_vel
    
    def get_contact_forces(self, obj_id):
        sensor = self._ground_contact_sensors[obj_id]
        forces = _torch_view(sensor.data.net_forces_w)

        body_order_sim2common = self._sensor_body_order_sim2common[obj_id]
        forces = forces[:, body_order_sim2common, :]
        return forces
    
    def get_ground_contact_forces(self, obj_id):
        sensor = self._ground_contact_sensors[obj_id]
        forces = _torch_view(sensor.data.force_matrix_w)
        forces = forces.sum(dim=-2)

        body_order_sim2common = self._sensor_body_order_sim2common[obj_id]
        forces = forces[:, body_order_sim2common, :]
        return forces
    
    def set_root_pos(self, env_id, obj_id, root_pos):
        obj = self._objs[obj_id]
        root_pos = root_pos.clone()
        root_pose_w = _torch_view(obj.data.root_link_pose_w)

        if (env_id is None):
            root_pose_w[:, :3] = root_pos
            root_pose_w[:, :3] += self._env_origins
        else:
            root_pose_w[env_id, :3] = root_pos
            root_pose_w[env_id, :3] += self._env_origins[env_id]
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_rot(self, env_id, obj_id, root_rot):
        obj = self._objs[obj_id]
        root_pose_w = _torch_view(obj.data.root_link_pose_w)

        if (env_id is None):
            root_pose_w[:, 3:] = root_rot
        else:
            root_pose_w[env_id, 3:] = root_rot
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_vel(self, env_id, obj_id, root_vel):
        obj = self._objs[obj_id]
        root_vel_w = _torch_view(obj.data.root_link_vel_w)

        if (env_id is None):
            root_vel_w[:, :3] = root_vel
        else:
            root_vel_w[env_id, :3] = root_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_ang_vel(self, env_id, obj_id, root_ang_vel):
        obj = self._objs[obj_id]
        root_vel_w = _torch_view(obj.data.root_link_vel_w)

        if (env_id is None):
            root_vel_w[:, 3:] = root_ang_vel
        else:
            root_vel_w[env_id, 3:] = root_ang_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_dof_pos(self, env_id, obj_id, dof_pos):
        obj = self._objs[obj_id]

        if (not np.isscalar(dof_pos)):
            dof_order_common2sim = self._dof_order_common2sim[obj_id]
            dof_pos = dof_pos[..., dof_order_common2sim]

        joint_pos = _torch_view(obj.data.joint_pos)
        if (env_id is None):
            joint_pos[:, :] = dof_pos
        else:
            joint_pos[env_id, :] = dof_pos
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_dof_vel(self, env_id, obj_id, dof_vel):
        obj = self._objs[obj_id]

        if (not np.isscalar(dof_vel)):
            dof_order_common2sim = self._dof_order_common2sim[obj_id]
            dof_vel = dof_vel[..., dof_order_common2sim]

        joint_vel = _torch_view(obj.data.joint_vel)
        if (env_id is None):
            joint_vel[:, :] = dof_vel
        else:
            joint_vel[env_id, :] = dof_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_body_pos(self, env_id, obj_id, body_pos):
        obj = self._objs[obj_id]
        body_order_common2sim = self._body_order_common2sim[obj_id]
        body_pos = body_pos[..., body_order_common2sim, :]
        
        body_pose_w = _torch_view(obj.data.body_link_pose_w)
        if (env_id is None):
            body_pose_w[:, :, :3] = body_pos
            body_pose_w[:, :, :3] += self._env_origins.unsqueeze(-2)
        else:
            body_pose_w[env_id, :, :3] = body_pos
            body_pose_w[env_id, :, :3] += self._env_origins[env_id].unsqueeze(-2)

        # don't need to flag reset after setting body states since those 
        # do not directly affect the simulator
        return
    
    def set_body_rot(self, env_id, obj_id, body_rot):
        obj = self._objs[obj_id]
        body_order_common2sim = self._body_order_common2sim[obj_id]
        body_rot = body_rot[..., body_order_common2sim, :]
        body_pose_w = _torch_view(obj.data.body_link_pose_w)
        
        if (env_id is None):
            body_pose_w[:, :, 3:] = body_rot
        else:
            body_pose_w[env_id, :, 3:] = body_rot
        return
    
    def set_body_vel(self, env_id, obj_id, body_vel):
        obj = self._objs[obj_id]

        if (not np.isscalar(body_vel)):
            body_order_common2sim = self._body_order_common2sim[obj_id]
            body_vel = body_vel[..., body_order_common2sim, :]
        
        body_link_vel_w = _torch_view(obj.data.body_link_vel_w)
        if (env_id is None):
            body_link_vel_w[:, :, :3] = body_vel
        else:
            body_link_vel_w[env_id, :, :3] = body_vel
        return
    
    def set_body_ang_vel(self, env_id, obj_id, body_ang_vel):
        obj = self._objs[obj_id]
        body_order_common2sim = self._body_order_common2sim[obj_id]

        if (not np.isscalar(body_ang_vel)):
            body_order_common2sim = self._body_order_common2sim[obj_id]
            body_ang_vel = body_ang_vel[..., body_order_common2sim, :]
        
        body_link_vel_w = _torch_view(obj.data.body_link_vel_w)
        if (env_id is None):
            body_link_vel_w[:, :, 3:] = body_ang_vel
        else:
            body_link_vel_w[env_id, :, 3:] = body_ang_vel
        return
    
    def set_body_forces(self, env_id, obj_id, body_id, forces):
        if (env_id is None or len(env_id) > 0):
            assert(len(forces.shape) == 2)
            
            obj = self._objs[obj_id]
            obj_type = self.get_obj_type(obj_id)
            
            if (obj_type == engine.ObjType.articulated):
                forces = forces.unsqueeze(-2)

            torques = torch.zeros_like(forces)
            sim_body_id = self._body_order_sim2common[obj_id][body_id]

            obj.set_external_force_and_torque(forces=forces,
                                              torques=torques,
                                              positions=None,
                                              env_ids=env_id,
                                              body_ids=sim_body_id,
                                              is_global=True)
        return
    
    def get_obj_torque_limits(self, env_id, obj_id):
        obj = self._objs[obj_id]

        # Isaac Lab 3.0: use ArticulationData ProxyArray instead of
        # deprecated root_physx_view raw Warp arrays.
        torque_lim = obj.data.joint_effort_limits.torch[env_id]

        dof_order_sim2common = self._dof_order_sim2common[obj_id].to(
            device=torque_lim.device
        )
        torque_lim = torque_lim.index_select(0, dof_order_sim2common)

        return torque_lim.detach().cpu().numpy()

    def get_obj_dof_limits(self, env_id, obj_id):
        obj = self._objs[obj_id]

        # Shape after .torch:
        #   (num_envs, num_joints, 2)
        # with [..., 0] = lower and [..., 1] = upper.
        dof_limits = obj.data.joint_pos_limits.torch[env_id]

        dof_order_sim2common = self._dof_order_sim2common[obj_id].to(
            device=dof_limits.device
        )
        dof_limits = dof_limits.index_select(0, dof_order_sim2common)

        dof_low = dof_limits[:, 0]
        dof_high = dof_limits[:, 1]

        return (
            dof_low.detach().cpu().numpy(),
            dof_high.detach().cpu().numpy(),
        )

    def get_obj_pd_gains(self, env_id, obj_id):
        obj = self._objs[obj_id]
        actuator = obj.actuators["actuators"]
        kp = _torch_view(actuator.stiffness)[env_id]
        kd = _torch_view(actuator.damping)[env_id]

        dof_order_sim2common = self._dof_order_sim2common[obj_id]
        kp = kp[dof_order_sim2common]
        kd = kd[dof_order_sim2common]
        kp = kp.cpu().numpy()
        kd = kd.cpu().numpy()

        return kp, kd
    
    def find_obj_body_id(self, obj_id, body_name):
        obj = self._objs[obj_id]
        meta_data = obj.root_physx_view.shared_metatype
        body_names = meta_data.link_names
        sim_body_id = body_names.index(body_name)
        body_id = self._body_order_common2sim[obj_id][sim_body_id]
        return body_id
    
    def get_obj_type(self, obj_id):
        obj_type = self._obj_cfgs[0][obj_id].obj_type
        return obj_type
    
    def get_obj_num_bodies(self, obj_id):
        obj = self._objs[obj_id]
        num_bodies = obj.num_bodies
        return num_bodies
    
    def get_obj_num_dofs(self, obj_id):
        obj_type = self.get_obj_type(obj_id)
        if (obj_type == engine.ObjType.articulated):
            obj = self._objs[obj_id]
            num_dofs = obj.root_physx_view.max_dofs
        else:
            num_dofs = 0
        return num_dofs
    
    def get_obj_body_names(self, obj_id):
        obj = self._objs[obj_id]
        meta_data = obj.root_physx_view.shared_metatype
        body_names = meta_data.link_names
        body_order_sim2common = self._body_order_sim2common[obj_id]

        body_names = [body_names[i] for i in body_order_sim2common.tolist()]
        return body_names
    
    def calc_obj_mass(self, env_id, obj_id):
        obj = self._objs[obj_id]

        # Isaac Lab 3.0 ProxyArray -> explicit Torch view.
        masses = obj.data.body_mass.torch[env_id]
        return masses.sum().item()

    def get_control_mode(self):
        return self._control_mode
    
    def draw_lines(self, env_id, start_verts, end_verts, cols, line_width):
        env_offset = self._env_offsets[env_id].cpu().numpy()
        start_pts = start_verts.copy()
        end_pts = end_verts.copy()

        start_pts[:, :2] += env_offset
        end_pts[:, :2] += env_offset
        line_widths = [line_width] * start_pts.shape[0]

        self._draw_interface.draw_lines(start_pts.tolist(), end_pts.tolist(), cols.tolist(), line_widths)
        return

    def register_keyboard_callback(self, key_str, callback_func):
        key_code = str_to_key_code(key_str)
        assert(key_code not in self._keyboard_callbacks)
        self._keyboard_callbacks[key_code] = callback_func
        return
    
    def enabled_record_video(self):
        return hasattr(self, "_video_recorder")

    def get_video_recording(self):
        return self._video_recorder.get_video()

    def start_video_recording(self):
        self._video_recorder.clear()
        self._recording = True
        return
    
    def stop_video_recording(self):
        self._recording = False
        return
    
    def get_sim(self):
        return self._sim
    
    def _build_ground(self):
        import isaaclab.sim as sim_utils
        from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
        import omni.kit.commands
        from pxr import UsdPhysics

        ground_col = np.array([1.0, 0.9, 0.75])
        ground_col *= 0.017
        ground_path = GROUND_PATH

        env_offset_max = torch.max(torch.abs(self._env_offsets)).item()
        texture_width = 2.0 * env_offset_max + 100.0

        physics_material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                                                          restitution=0.0)
        plane_cfg = GroundPlaneCfg(physics_material=physics_material, color=ground_col,
                                    size=(texture_width, texture_width))
        self._ground = spawn_ground_plane(prim_path=ground_path, cfg=plane_cfg)

        # add rigid body schema to terrain to enable contact sensors
        UsdPhysics.RigidBodyAPI.Apply(self._stage.GetPrimAtPath(ground_path))
        UsdPhysics.RigidBodyAPI.Get(self._stage, ground_path).GetKinematicEnabledAttr().Set(True)

        shader_path = ground_path + "/Looks/theGrid/Shader"
        shader_prim = self._stage.GetPrimAtPath(shader_path)
        shader_prim.GetAttribute("inputs:albedo_add").Set(10.0)
        return
    
    def _compute_env_offsets(self, num_envs):
        # Use the same grid layout helper as Isaac Lab 3.0's scene/cloning
        # stack. Keep the legacy 2-D ``_env_offsets`` view for MimicKit camera
        # and debug-draw code, while all state conversion uses 3-D origins.
        from isaaclab import cloner

        env_origins, env_quaternions = cloner.grid_transforms(
            num_envs, spacing=self._get_env_spacing(), device=self._device
        )
        self._env_origins = env_origins
        self._env_quaternions = env_quaternions
        return env_origins[:, :2]
    
    def _build_lights(self):
        import isaaclab.sim as sim_utils
        from pxr import Gf, UsdGeom

        light_quat = torch_util.euler_xyz_to_quat(torch.tensor(0.7),
                                                  torch.tensor(0.0), 
                                                  torch.tensor(0.6))
        light_quat = light_quat.tolist()
        distant_light_path = LIGHT_PATH + "/distant_light_xform"
        light_xform = self._stage.DefinePrim(distant_light_path, "Xform")

        gf_quatf = Gf.Quatd()
        gf_quatf.SetReal(light_quat[-1])
        gf_quatf.SetImaginary(tuple(light_quat[:-1]))
        orient_op = UsdGeom.Xformable(light_xform).AddOrientOp(
            UsdGeom.XformOp.PrecisionDouble
        )
        orient_op.Set(gf_quatf)

        distant_light_cfg = sim_utils.DistantLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
        self._distant_light = distant_light_cfg.func(distant_light_path + "/distant_light", distant_light_cfg)

        dome_light_cfg = sim_utils.DomeLightCfg(intensity=800.0, color=(0.7, 0.7, 0.7))
        self._dome_light = dome_light_cfg.func(LIGHT_PATH + "/dome_light", dome_light_cfg)
        return
    
    def _build_camera(self):
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        self._camera_state = ViewportCameraState("/OmniverseKit_Persp")
        return
    
    def _build_draw_interface(self):
        from isaacsim.util.debug_draw import _debug_draw
        self._draw_interface = _debug_draw.acquire_debug_draw_interface()
        return
    
    def _setup_keyboard(self):
        import omni

        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)

        self._keyboard_callbacks = dict()
        return
    
    def _create_simulator(self, sim_timestep, visualize, record_video):
        self._app_launcher = AppLauncher({
            "headless": not visualize,
            "device": self._device,
            "enable_cameras": record_video or visualize,
            "visualizer": "kit" if record_video else None,
        })
        
        import isaaclab.sim as sim_utils
        
        from isaaclab_physx.physics import PhysxCfg

        physx_cfg = PhysxCfg(
            bounce_threshold_velocity=0.2,
            max_position_iteration_count=4,
            max_velocity_iteration_count=0,
            gpu_max_rigid_contact_count=8 * 1024 * 1024,
        )

        sim_cfg = sim_utils.SimulationCfg(
            device=self._device,
            dt=sim_timestep,
            render_interval=self._sim_steps,
            physics=physx_cfg,
        )

        sim_cfg.physics_material.static_friction = 1.0
        sim_cfg.physics_material.dynamic_friction = 1.0
        
        self._sim = sim_utils.SimulationContext(sim_cfg)
        self._stage = sim_utils.get_current_stage()
        Logger.print("MimicKit IsaacLabEngine: Isaac Lab 3.0 direct-cloning backend (XYZW / ProxyArray.torch / indexed writes)")
        
        # disable delays during rendering
        carb_settings = carb.settings.get_settings()
        carb_settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
        return
    
    def _get_env_spacing(self):
        return self._env_spacing
    
    def _parse_usd_path(self, asset_file):
        asset_root, asset_ext = os.path.splitext(asset_file)
        if (asset_ext != "usd" and asset_ext != "usda"):
            asset_file = asset_root + ".usd"
        return asset_file
    
    def _build_actuator_cfg(self, control_mode):
        from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg

        if (control_mode == engine.ControlMode.none):
            actuator_cfg = IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=0, damping=0, effort_limit=0)
        elif (control_mode == engine.ControlMode.pos):
            actuator_cfg = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None, effort_limit=None)
        elif (control_mode == engine.ControlMode.vel):
            actuator_cfg = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0, damping=None, effort_limit=None)
        elif (control_mode == engine.ControlMode.torque):
            actuator_cfg = IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=0, damping=0, effort_limit=None)
        elif (control_mode == engine.ControlMode.pd_explicit):
            actuator_cfg = IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None, effort_limit=None)
        else:
            assert(False), "Unsupported control mode: {}".format(self._control_mode)

        return actuator_cfg

    def _pre_sim_step(self):
        num_objs = self.get_objs_per_env()
        for obj_id in range(num_objs):
            obj = self._objs[obj_id]
            obj.write_data_to_sim()
        return

    def _sim_step(self):
        self._sim.step(render=False)
        return

    def _post_sim_step(self):
        sim_timestep = self.get_sim_timestep()
        
        for obj in self._objs:
            obj.update(sim_timestep)
            
        for sensor in self._ground_contact_sensors:
            if (sensor is not None):
                sensor.update(sim_timestep)
        return

    def _clear_forces(self):
        for obj in self._objs:
            if (getattr(obj, "has_external_wrentch", False)):
                forces = torch.zeros([1, 3], dtype=torch.float, device=self._device)
                torques = torch.zeros([1, 3], dtype=torch.float, device=self._device)
                obj.set_external_force_and_torque(forces=forces, torques=torques,
                                                  positions=None, env_ids=None,
                                                  body_ids=None, is_global=True)
        return
    
    def _validate_envs(self):
        num_envs = self.get_num_envs()
        objs_per_env = self.get_objs_per_env()

        for i in range(0, num_envs):
            curr_objs = self._obj_cfgs[i]
            num_objs = len(curr_objs)
            assert(num_objs == objs_per_env), "All envs must have the same number of objects."
        return
    
    def _build_envs(self):
        num_envs = self.get_num_envs()

        self._stage.DefinePrim("/World/envs", "Xform")

        env_ids = torch.arange(
            num_envs,
            dtype=torch.long,
            device=self._device,
        )
        self._replication_env_ids = env_ids

        # Single-env smoke test:
        # no cloning/replication API is required at all.
        if num_envs == 1:
            self._stage.DefinePrim(
                ENV_PATH_TEMPLATE.format(0),
                "Xform",
            )
            Logger.print("[LAB3] single-env env-root replication SKIPPED")
            return

        from isaaclab import cloner

        source_env_path = ENV_PATH_TEMPLATE.format(0)
        self._stage.DefinePrim(source_env_path, "Xform")

        cloner.usd_replicate(
            self._stage,
            [source_env_path],
            [ENV_PATH_TEMPLATE],
            env_ids,
            positions=self._env_origins,
        )
        return

    def _build_objs(self):
        self._objs = []
        objs_per_env = self.get_objs_per_env()

        for obj_id in range(objs_per_env):
            obj = self._build_obj(obj_id)
            self._objs.append(obj)
        return
    
    def _build_obj(self, obj_id):
        clone_groups = self._build_obj_clone_groups(obj_id)

        # Spawn one representative source prim for every MimicKit clone group.
        for group in clone_groups:
            source_env_id = group["source_env_id"]
            obj_cfg = self._obj_cfgs[source_env_id][obj_id]
            self._build_obj_prim(env_id=source_env_id, obj_id=obj_id, obj_cfg=obj_cfg)

        # ContactReportAPI must exist on representative source
        # bodies BEFORE PhysX/USD replication so all clones inherit it.
        self._apply_contact_report_api_to_clone_sources(
            obj_id, clone_groups
        )

        # Replicate all groups for this object id in one direct Lab-3 mapping.
        self._replicate_obj_clone_groups(obj_id, clone_groups)

        # Build one regex-backed object wrapper over every environment instance.
        obj_cfg = self._obj_cfgs[0][obj_id]
        return self._build_multi_obj_prim(obj_id, obj_cfg)

    def _build_obj_clone_groups(self, obj_id):
        num_envs = self.get_num_envs()
        created = [False for _ in range(num_envs)]
        groups = []

        for env_id in range(num_envs):
            if (created[env_id]):
                continue

            obj_cfg = self._obj_cfgs[env_id][obj_id]
            asset_file = obj_cfg.asset_file
            members = [env_id]
            created[env_id] = True

            for other_env_id in range(env_id + 1, num_envs):
                if (created[other_env_id]):
                    continue

                other_cfg = self._obj_cfgs[other_env_id][obj_id]
                if (other_cfg.asset_file == asset_file):
                    assert obj_cfg.is_valid_clone(other_cfg), \
                        "Cloning requires all objects that share the same asset file to have the same configurations."
                    members.append(other_env_id)
                    created[other_env_id] = True

            groups.append({
                "source_env_id": env_id,
                "members": members,
            })

            Logger.print(
                "Building Obj:{:d} clone group {:d}/{:d}".format(
                    obj_id, len(groups), num_envs
                ),
                end='\r',
            )

        Logger.print("")
        return groups

    def _apply_contact_report_api_to_clone_sources(
            self, obj_id, clone_groups):
        """
        Apply PhysxContactReportAPI to representative source prims
        BEFORE USD/PhysX replication.

        This allows cloned envs to inherit the schema without using
        UsdFileCfg.activate_contact_sensors=False, which previously
        modified articulation drive properties.
        """
        from pxr import UsdPhysics, PhysxSchema

        total = 0

        for group in clone_groups:
            source_env_id = group["source_env_id"]
            source_path = OBJ_PATH_TEMPLATE.format(
                source_env_id, obj_id
            )

            count = 0

            for prim in self._stage.Traverse():
                path = prim.GetPrimPath().pathString

                if not (
                    path == source_path
                    or path.startswith(source_path + "/")
                ):
                    continue

                if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue

                if not prim.HasAPI(
                    PhysxSchema.PhysxContactReportAPI
                ):
                    api = PhysxSchema.PhysxContactReportAPI.Apply(
                        prim
                    )
                    try:
                        api.CreateThresholdAttr().Set(0.0)
                    except Exception:
                        pass

                count += 1
                total += 1

            Logger.print(
                f"[LAB3-CONTACT] source env={source_env_id} "
                f"obj={obj_id} report_bodies={count}"
            )

        if total == 0:
            Logger.print(
                f"[LAB3-CONTACT] WARNING: no source rigid "
                f"bodies for obj={obj_id}"
            )

        return

    def _replicate_obj_clone_groups(self, obj_id, clone_groups):
        if (len(clone_groups) == 0):
            return

        from isaaclab import cloner
        from isaaclab_physx.cloner import physx_replicate

        num_envs = self.get_num_envs()

        # Fast path:
        # With one environment the representative source prim already IS
        # /World/envs/env_0/obj_X.  No object replication is necessary.
        if num_envs == 1:
            Logger.print("[LAB3] single-env object replication SKIPPED")
            return

        env_ids = self._replication_env_ids

        sources = []
        destinations = []
        clone_mask = torch.zeros(
            (len(clone_groups), num_envs),
            dtype=torch.bool,
            device=self._device,
        )

        destination_template = OBJ_PATH_TEMPLATE.format("{}", obj_id)
        for row, group in enumerate(clone_groups):
            source_env_id = group["source_env_id"]
            sources.append(OBJ_PATH_TEMPLATE.format(source_env_id, obj_id))
            destinations.append(destination_template)
            clone_mask[row, group["members"]] = True

        # Isaac Lab 3.0 direct cloning: replicate native PhysX state and then
        # author the corresponding USD prim topology with the same mapping.
        physx_replicate(
            self._stage, sources, destinations, env_ids, clone_mask, device=self._device
        )
        cloner.usd_replicate(
            self._stage, sources, destinations, env_ids, clone_mask
        )
        return

    def _build_obj_prim(self, env_id, obj_id, obj_cfg):
        obj_type = obj_cfg.obj_type
        if (obj_type == engine.ObjType.rigid):
            multi_obj_prim = self._build_rigid_prim(env_id, obj_id, obj_cfg)
        elif (obj_type == engine.ObjType.articulated):
            multi_obj_prim = self._build_articulated_prim(env_id, obj_id, obj_cfg)
        else:
            assert(False), "Unsupported obj type: {}".format(obj_type.name)
        return multi_obj_prim

    def _build_rigid_prim(self, env_id, obj_id, obj_cfg):
        import isaaclab.sim as sim_utils

        color = obj_cfg.color
        if (color is not None):
            visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(color[0], color[1], color[2]),
                metallic=0.5,
            )
        else:
            visual_material = None

        rigid_props = sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=obj_cfg.fix_root,
            max_depenetration_velocity=10.0,
            angular_damping=0.01,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
        )

        usd_asset_file = self._parse_usd_path(obj_cfg.asset_file)

        usd_cfg = sim_utils.UsdFileCfg(
            usd_path=usd_asset_file,
            visual_material=visual_material,
            rigid_props=rigid_props,
            activate_contact_sensors=False,
        )

        prim_path = OBJ_PATH_TEMPLATE.format(env_id, obj_id)

        # Lab 3.0:
        # Source objects are USD/physics prototypes only.
        # Do NOT create a RigidObject wrapper here because a single
        # regex-backed RigidObject will be created after replication.
        prim = usd_cfg.func(
            prim_path,
            usd_cfg,
            translation=obj_cfg.start_pos,
            orientation=obj_cfg.start_rot,
        )

        if (obj_cfg.is_visual):
            self._disable_prim_collisions(prim_path)

        return prim

    def _build_articulated_prim(self, env_id, obj_id, obj_cfg):
        import isaaclab.sim as sim_utils

        color = obj_cfg.color
        if (color is not None):
            visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(color[0], color[1], color[2]),
                metallic=0.5,
            )
        else:
            visual_material = None

        articulation_props = sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=obj_cfg.enable_self_collisions,
            fix_root_link=obj_cfg.fix_root,
        )

        rigid_props = sim_utils.RigidBodyPropertiesCfg(
            max_depenetration_velocity=10.0,
            angular_damping=0.01,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
        )

        usd_asset_file = self._parse_usd_path(obj_cfg.asset_file)

        usd_cfg = sim_utils.UsdFileCfg(
            usd_path=usd_asset_file,
            visual_material=visual_material,
            articulation_props=articulation_props,
            rigid_props=rigid_props,
            activate_contact_sensors=False,
        )

        prim_path = OBJ_PATH_TEMPLATE.format(env_id, obj_id)

        # Lab 3.0:
        # Spawn only the USD/physics source prim.
        #
        # Previously this method constructed Articulation(...) here and then
        # _build_multi_articulated_prim() constructed another Articulation
        # covering the same prim via /World/envs/env_.*/obj_X.  Both wrappers
        # were initialized during SimulationContext.reset(), which can cause
        # the PhysX initialization hang we observed.
        prim = usd_cfg.func(
            prim_path,
            usd_cfg,
            translation=obj_cfg.start_pos,
            orientation=obj_cfg.start_rot,
        )

        if (obj_cfg.is_visual):
            self._disable_prim_collisions(prim_path)

        return prim

    def _build_multi_obj_prim(self, obj_id, obj_cfg):
        obj_type = obj_cfg.obj_type
        if (obj_type == engine.ObjType.rigid):
            multi_obj_prim = self._build_multi_rigid_prim(obj_id)
        elif (obj_type == engine.ObjType.articulated):
            multi_obj_prim = self._build_multi_articulated_prim(obj_id, obj_cfg)
        else:
            assert(False), "Unsupported obj type: {}".format(obj_type.name)
        return multi_obj_prim

    def _build_multi_rigid_prim(self, obj_id):
        from isaaclab.assets import RigidObject, RigidObjectCfg

        regex = OBJ_PATH_TEMPLATE.format(".*", obj_id)
        multi_obj_cfg = RigidObjectCfg(prim_path=regex, spawn=None)
        multi_obj_prim = RigidObject(multi_obj_cfg)

        return multi_obj_prim

    def _build_multi_articulated_prim(self, obj_id, obj_cfg):
        from isaaclab.assets import Articulation, ArticulationCfg

        regex = OBJ_PATH_TEMPLATE.format(".*", obj_id)

        # Isaac Lab 3.0 beta2:
        # Do not attach a zeroed actuator configuration to passive
        # articulations. ViewMotion characters have disable_motors=True
        # and require state access only.
        if obj_cfg.disable_motors:
            actuators = {}
            Logger.print(
                "[LAB3] passive articulation: actuators disabled"
            )
        else:
            control_mode = self.get_control_mode()
            actuator_cfg = self._build_actuator_cfg(control_mode)
            actuators = {"actuators": actuator_cfg}

            Logger.print(
                "[LAB3] active articulation: actuators enabled "
                f"(control_mode={control_mode})"
            )

        multi_obj_cfg = ArticulationCfg(
            prim_path=regex,
            spawn=None,
            actuators=actuators,
        )

        return Articulation(multi_obj_cfg)

    def _disable_prim_collisions(self, prim_path):
        import isaaclab.sim as sim_utils

        child_prims = sim_utils.get_all_matching_child_prims(prim_path, traverse_instance_prims=True)
        for col_prim in child_prims:
            if (col_prim.IsInstanceable()):
                col_prim.SetInstanceable(False)

        collision_props = sim_utils.CollisionPropertiesCfg(collision_enabled=False)
        sim_utils.schemas.modify_collision_properties(prim_path, collision_props)
        return
    
    def _build_body_order_tensors(self):
        self._body_order_sim2common = []
        self._body_order_common2sim = []
        self._dof_order_sim2common = []
        self._dof_order_common2sim = []

        objs_per_env = self.get_objs_per_env()
        for obj_id in range(objs_per_env):
            obj_type = self.get_obj_type(obj_id)
            if (obj_type == engine.ObjType.articulated):
                obj = self._objs[obj_id]
                body_order_sim2common, body_order_common2sim, dof_order_sim2common, dof_order_common2sim = self._build_body_order(obj)

                body_order_sim2common = torch.tensor(body_order_sim2common, device=self._device, dtype=torch.long)
                body_order_common2sim = torch.tensor(body_order_common2sim, device=self._device, dtype=torch.long)
                dof_order_sim2common = torch.tensor(dof_order_sim2common, device=self._device, dtype=torch.long)
                dof_order_common2sim = torch.tensor(dof_order_common2sim, device=self._device, dtype=torch.long)
            else:
                body_order_sim2common = torch.zeros(1, device=self._device, dtype=torch.long)
                body_order_common2sim = torch.zeros(1, device=self._device, dtype=torch.long)
                dof_order_sim2common = torch.zeros(1, device=self._device, dtype=torch.long)
                dof_order_common2sim = torch.zeros(1, device=self._device, dtype=torch.long)
            
            self._body_order_sim2common.append(body_order_sim2common)
            self._body_order_common2sim.append(body_order_common2sim)
            self._dof_order_sim2common.append(dof_order_sim2common)
            self._dof_order_common2sim.append(dof_order_common2sim)

        return

    def _build_sensor_order_tensors(self):
        self._sensor_body_order_sim2common = []

        objs_per_env = self.get_objs_per_env()
        for obj_id in range(objs_per_env):
            sensor = self._ground_contact_sensors[obj_id]
            if (sensor is not None):
                obj_type = self.get_obj_type(obj_id)
                if (obj_type == engine.ObjType.articulated):
                    body_names = sensor.body_names
                    body_common2sim = [self.find_obj_body_id(obj_id, name) for name in body_names]
                    body_sim2common = [body_common2sim.index(i) for i in range(len(body_common2sim))]

                    body_sim2common = torch.tensor(body_sim2common, device=self._device, dtype=torch.long)
                    self._sensor_body_order_sim2common.append(body_sim2common)
                else:
                    body_sim2common = torch.tensor([0], device=self._device, dtype=torch.long)
                    self._sensor_body_order_sim2common.append(body_sim2common)
            else:
                self._sensor_body_order_sim2common.append(None)
        return
    
    def _build_ground_contact_sensors(self):
        from isaaclab.sensors import ContactSensorCfg, ContactSensor
        from pxr import UsdPhysics
        import os

        self._ground_contact_sensors = []

        objs_per_env = self.get_objs_per_env()
        timestep = self.get_timestep()

        for obj_id in range(objs_per_env):
            source_obj_path = OBJ_PATH_TEMPLATE.format(0, obj_id)
            source_rigid_paths = []

            for prim in self._stage.Traverse():
                path = prim.GetPrimPath().pathString

                if not (
                    path == source_obj_path
                    or path.startswith(source_obj_path + "/")
                ):
                    continue

                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    source_rigid_paths.append(path)

            Logger.print(
                f"[LAB3-CONTACT] obj={obj_id} "
                f"source_rigid_bodies="
                f"{len(source_rigid_paths)}"
            )

            if len(source_rigid_paths) == 0:
                self._ground_contact_sensors.append(None)
                continue

            common_parent = os.path.commonpath(
                source_rigid_paths
            )

            if common_parent in (source_obj_path, "/"):
                sensor_regex = (
                    OBJ_PATH_TEMPLATE.format(".*", obj_id)
                    + "/.*/.*"
                )
            else:
                rel_parent = common_parent[
                    len(source_obj_path):
                ].lstrip("/")

                sensor_regex = (
                    OBJ_PATH_TEMPLATE.format(".*", obj_id)
                    + "/"
                    + rel_parent
                    + "/.*"
                )

            Logger.print(
                f"[LAB3-CONTACT] sensor_regex="
                f"{sensor_regex}"
            )

            cfg = ContactSensorCfg(
                prim_path=sensor_regex,
                update_period=timestep,
                filter_prim_paths_expr=[
                    GROUND_PATH + ".*"
                ],
            )

            self._ground_contact_sensors.append(
                ContactSensor(cfg)
            )

        return



    
    def _build_body_order(self, obj):
        meta_data = obj.root_physx_view.shared_metatype
        link_names = meta_data.link_names
        link_parent_indices = meta_data.link_parent_indices
        joint_dof_counts = meta_data.joint_dof_counts
        joint_dof_offsets = meta_data.joint_dof_offsets

        num_links = len(link_names)
        link_children = [[] for i in range(num_links)]
        for link_name in link_names:
            if (link_name in link_parent_indices):
                parent_id = link_parent_indices[link_name]
                link_id = link_names.index(link_name)
                link_children[parent_id].append(link_id)
        
        body_order_sim2common = []
        def _dfs_children_links(link_id):
            body_order_sim2common.append(link_id)
            child_ids = link_children[link_id]
            for child_id in child_ids:
                _dfs_children_links(child_id)
        _dfs_children_links(0)

        dof_order_sim2common = []
        for link_id in body_order_sim2common[1:]:
            dof_offset = joint_dof_offsets[link_id - 1]
            dof_count = joint_dof_counts[link_id - 1]
            dof_indices = list(range(dof_offset, dof_offset + dof_count))
            dof_order_sim2common += dof_indices

        body_order_common2sim = [body_order_sim2common.index(i) for i in range(len(body_order_sim2common))]
        dof_order_common2sim = [dof_order_sim2common.index(i) for i in range(len(dof_order_sim2common))]

        return body_order_sim2common, body_order_common2sim, dof_order_sim2common, dof_order_common2sim

    def _build_sim_tensors(self):
        num_envs = self.get_num_envs()
        num_objs = self.get_objs_per_env()
        self._objs_need_reset = torch.zeros([num_envs, num_objs], device=self._device, dtype=torch.bool)
        return
    
    def _filter_env_collisions(self):
        if self.get_num_envs() <= 1:
            Logger.print("[LAB3] single-env collision filtering SKIPPED")
            return
        from isaaclab.cloner import filter_collisions

        num_envs = self.get_num_envs()
        physics_scene_path = self._physics_scene_path()
        env_prim_paths = [ENV_PATH_TEMPLATE.format(i) for i in range(num_envs)]

        filter_collisions(
            stage=self._stage,
            physicsscene_path=physics_scene_path,
            collision_root_path="/World/collisions",
            prim_paths=env_prim_paths,
            global_paths=[GROUND_PATH],
        )
        return
    
    def _apply_initial_root_states(self):
        # Heterogeneous clone rows inherit their representative source pose.
        # Re-apply each env's configured local start pose using the standard
        # MimicKit setters, which convert to world space via ``_env_origins``.
        num_envs = self.get_num_envs()
        env_ids = torch.arange(num_envs, dtype=torch.int32, device=self._device)

        for obj_id in range(self.get_objs_per_env()):
            start_pos = np.stack([self._obj_cfgs[i][obj_id].start_pos for i in range(num_envs)])
            start_rot = np.stack([self._obj_cfgs[i][obj_id].start_rot for i in range(num_envs)])

            start_pos = torch.as_tensor(start_pos, dtype=torch.float32, device=self._device)
            start_rot = torch.as_tensor(start_rot, dtype=torch.float32, device=self._device)

            obj = self._objs[obj_id]
            root_pose_w = _torch_view(obj.data.root_link_pose_w)
            root_pose_w[:, :3] = start_pos + self._env_origins
            root_pose_w[:, 3:] = start_rot

            self._objs_need_reset[:, obj_id] = True

        self._update_reset_objs()
        return

    def _flag_obj_needs_reset(self, env_id, obj_id):
        if (env_id is None):
            self._objs_need_reset[:, obj_id] = True
        elif (len(env_id) > 0):
            self._objs_need_reset[env_id, obj_id] = True
        return
    
    def _update_reset_objs(self):
        num_objs = self.get_objs_per_env()

        for obj_id in range(num_objs):
            reset_flags = self._objs_need_reset[:, obj_id]
            env_ids = reset_flags.nonzero(as_tuple=False)
            env_ids = env_ids.type(torch.int32).flatten()

            if (len(env_ids) > 0):
                self._reset_obj(obj_id, env_ids)
                self._objs_need_reset[:, obj_id] = False
        return
    
    def _reset_obj(self, obj_id, env_ids):
        obj = self._objs[obj_id]
        obj_type = self.get_obj_type(obj_id)

        # Isaac Lab 3.0 splits sparse index writes from mask writes.
        # These buffers use native XYZW quaternions. Clone the slices so
        # backend writes cannot alias the cached ProxyArray Torch views.
        root_pose_data = _torch_view(obj.data.root_link_pose_w)[env_ids].clone()
        root_vel_data = _torch_view(obj.data.root_link_vel_w)[env_ids].clone()
        obj.write_root_link_pose_to_sim_index(root_pose=root_pose_data, env_ids=env_ids)
        obj.write_root_link_velocity_to_sim_index(root_velocity=root_vel_data, env_ids=env_ids)

        if (obj_type == engine.ObjType.articulated):
            dof_pos_data = _torch_view(obj.data.joint_pos)[env_ids].clone()
            dof_vel_data = _torch_view(obj.data.joint_vel)[env_ids].clone()
            obj.write_joint_position_to_sim_index(position=dof_pos_data, env_ids=env_ids)
            obj.write_joint_velocity_to_sim_index(velocity=dof_vel_data, env_ids=env_ids)

        obj.reset(env_ids)

        ground_contact_sensor = self._ground_contact_sensors[obj_id]
        if (ground_contact_sensor is not None):
            ground_contact_sensor.reset(env_ids)
        return
    
    def _physics_scene_path(self):
        from pxr import PhysxSchema

        physics_scene_path = None
        for prim in self._stage.Traverse():
            if prim.HasAPI(PhysxSchema.PhysxSceneAPI):
                physics_scene_path = prim.GetPrimPath().pathString
                break

        if (physics_scene_path is None):
            assert(False), "No physics scene found! Please make sure one exists."
        
        return physics_scene_path
    
    def _find_contact_prim_path(self, obj_path):
        from pxr import PhysxSchema

        obj_prim = self._stage.GetPrimAtPath(obj_path)
        prim_children = obj_prim.GetAllChildren()
                
        contact_prim_path = None
        for prim_child in prim_children:
            prim_grandchildren = prim_child.GetAllChildren()
                
            if (len(prim_grandchildren) > 0):
                prim_grandchild = prim_grandchildren[0]
                has_contact_api = prim_grandchild.HasAPI(PhysxSchema.PhysxContactReportAPI)
                    
                if (has_contact_api):
                    contact_prim_path = prim_child.GetPrimPath().pathString
                    break
        
        return contact_prim_path
    
    def _on_keyboard_event(self, event):
        if (event.type == carb.input.KeyboardEventType.KEY_PRESS):
            if (event.input in self._keyboard_callbacks):
                callback = self._keyboard_callbacks[event.input]
                callback()
        return

    def _build_video_recorder(self):
        self._video_recorder = isaac_lab_recorder.IsaacLabVideoRecorder(self)
        Logger.print("Video recording enabled")
        return