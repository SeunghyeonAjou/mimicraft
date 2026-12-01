#!/usr/bin/env python3
"""Evaluate the base jump and every command model under identical conditions (inference only).

Usage (from the repository root, with Isaac Lab's python):
  python tools/mimicraft/evaluate.py --models tools/mimicraft/models.csv --n 16
Outputs: output/mimicraft_eval/<tag>/{per_model/<id>.json, per_model/<id>_steps.csv, summary.csv, frame_check.json}

Same conditions for every model: 54 control steps (30 Hz), rand_reset=False (same initial state = reference frame 0),
early/pose termination off (episode is never cut, falls are detected by head height), no camera/video.
Episodes: --n parallel envs. Default actions are sampled from the policy (stochastic) so mean/std are meaningful;
--deterministic uses the mean action (all envs identical -> std ~0).
Metrics are computed here from raw engine state, identically for every model (not from each model's reward adapter).
"""
from __future__ import annotations
import argparse, csv, json, math, subprocess, sys
from pathlib import Path

ROOT = Path.cwd().resolve()
BASE_DIR = ROOT / 'output/mimicraft/base'
STEPS = 54
# Original humanoid DeepMimic joint weights / pose scale (fallback if base env yaml not found).
ORIG_JOINT_W = [1.0, 0.6, 0.6, 0.4, 0.0, 0.6, 0.4, 0.0, 1.0, 0.6, 0.4, 1.0, 0.6, 0.4]
ORIG_POSE_SCALE = 0.25
COLS = ['id', 'command_ko', 'model_path', 'n_episodes',
        'landing_dx_mean', 'landing_dx_std', 'apex_mean', 'apex_std', 'landed_rate', 'fall_rate',
        'hand_x_flight_mean', 'hand_y_flight_mean', 'hand_z_flight_mean', 'hand_z_takeoff_mean',
        'mimic_pose_reward_mean', 'target_value', 'hand_frame']
HAND_FRAME = 'hand-upper_arm same side; X fwd,Y=|lateral| in current root heading (xyzw); Z world; mean of L/R'


def find_cfg(model: Path, name: str):
    for d in (model.parent, model.parent.parent):
        p = d / name
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------- single-model worker (inside Isaac)
def worker(a):
    import numpy as np, torch, yaml
    sys.path.insert(0, str(ROOT / 'mimickit'))
    import run as mk
    import util.torch_util as torch_util
    from learning.base_agent import AgentMode

    spec = json.loads(a.worker_spec)
    out_json, out_csv = Path(spec['out_json']), Path(spec['out_csv'])
    base_env = BASE_DIR / 'env_config.yaml'
    if base_env.is_file():
        bcfg = yaml.safe_load(base_env.read_text())
        joint_w = bcfg.get('joint_err_w', ORIG_JOINT_W); pose_scale = float(bcfg.get('reward_pose_scale', ORIG_POSE_SCALE))
        w_src = str(base_env.relative_to(ROOT))
    else:
        joint_w, pose_scale, w_src = ORIG_JOINT_W, ORIG_POSE_SCALE, 'fallback:original humanoid joint_err_w'

    def rot(q, v, order):  # rotate v by q
        if order == 'xyzw': w, xyz = q[..., 3:4], q[..., 0:3]
        else: w, xyz = q[..., 0:1], q[..., 1:4]
        t = 2 * torch.cross(xyz, v, dim=-1)
        return v + w * t + torch.cross(xyz, t, dim=-1)

    def heading(q, order):
        f = torch.zeros(q.shape[:-1] + (3,), device=q.device); f[..., 0] = 1
        p = rot(q, f, order)[..., :2]
        return p / torch.linalg.vector_norm(p, dim=-1, keepdim=True).clamp_min(1e-6)

    def local_xy(v, h):  # v [...,3], h [...,2]
        x = (v[..., :2] * h).sum(-1); y = -v[..., 0] * h[..., 1] + v[..., 1] * h[..., 0]
        return x, y

    def test_one(agent, test_episodes=None, **kw):
        env = agent._env; eng = env._engine; n = env.get_num_envs(); dev = env._device
        agent.eval(); agent.set_mode(AgentMode.TEST)
        if not a.deterministic:
            agent._mode = AgentMode.TRAIN  # sample actions; env stays in TEST mode, no training happens
        cid = env._get_char_id()
        names = list(env._kin_char_model.get_body_names())
        idx = {k: names.index(k) for k in ('head', 'right_hand', 'left_hand', 'right_upper_arm', 'left_upper_arm',
                                           'right_foot', 'left_foot', 'right_thigh', 'left_thigh', 'right_shin', 'left_shin')}
        jw = torch.tensor(joint_w, device=dev, dtype=torch.float32)
        obs, info = env.reset()
        rp0 = eng.get_root_pos(cid).clone(); rq0 = eng.get_root_rot(cid).clone()
        bp0 = eng.get_body_pos(cid).clone()
        h0 = heading(rq0, 'xyzw'); h0w = heading(rq0, 'wxyz')
        head_z0 = bp0[:, idx['head'], 2].clone()
        mlen = env._motion_lib.get_motion_length(env._motion_ids)
        rows = []
        with torch.no_grad():
            for s in range(1, STEPS + 1):
                act, _ = agent._decide_action(obs, info)
                obs, rew, done, info = env.step(act)
                rp = eng.get_root_pos(cid); rq = eng.get_root_rot(cid); bp = eng.get_body_pos(cid)
                gcf = eng.get_ground_contact_forces(cid)
                fc = torch.linalg.vector_norm(gcf[:, [idx['right_foot'], idx['left_foot']], :], dim=-1) > 1.0
                d = rp - rp0
                dx, dy = local_xy(d, h0)
                dxw, _ = local_xy(d, h0w)
                hc = heading(rq, 'xyzw')
                hand = []
                for side in ('right', 'left'):
                    v = bp[:, idx[side + '_hand']] - bp[:, idx[side + '_upper_arm']]
                    hx, hy = local_xy(v, hc); hand.append((hx, hy, v[:, 2]))
                knee = sum(local_xy(bp[:, idx[k + '_shin']] - bp[:, idx[k + '_thigh']], hc)[0] for k in ('right', 'left')) / 2
                kneew = sum(local_xy(bp[:, idx[k + '_shin']] - bp[:, idx[k + '_thigh']], heading(rq, 'wxyz'))[0] for k in ('right', 'left')) / 2
                jr = env._kin_char_model.dof_to_rot(eng.get_dof_pos(cid))
                pd = torch_util.quat_diff_angle(jr, env._ref_joint_rot)
                pose_r = torch.exp(-pose_scale * torch.sum(jw * pd * pd, dim=-1))
                t = env._get_motion_times()
                rows.append(dict(step=s, dx=dx, dy=dy, dxw=dxw, dz=rp[:, 2] - rp0[:, 2],
                                 hx=(hand[0][0] + hand[1][0]) / 2, hy=(hand[0][1].abs() + hand[1][1].abs()) / 2,
                                 hz=(hand[0][2] + hand[1][2]) / 2,
                                 rhx=hand[0][0], lhx=hand[1][0], rhz=hand[0][2], lhz=hand[1][2],
                                 contact=fc.any(-1), head_ratio=bp[:, idx['head'], 2] / head_z0,
                                 knee=knee, kneew=kneew, pose_r=pose_r, in_clip=t <= mlen,
                                 done=torch.as_tensor(done).reshape(-1).bool()))
        # ---------------- per-episode metrics (CPU)
        R = {k: torch.stack([r[k] for r in rows]).float().cpu().numpy() for k in rows[0] if k != 'step'}  # [T, n]
        eps = []
        for e in range(n):
            c = R['contact'][:, e] > 0.5
            air = ~c
            takeoff = next((i for i in range(1, STEPS) if air[i] and c[:i].any()), None)
            landing = None
            if takeoff is not None:
                for i in range(takeoff + 1, STEPS):
                    if c[i] and air[takeoff:i].sum() >= 3:
                        landing = i; break
            flight = list(range(takeoff, landing)) if (takeoff is not None and landing is not None) else []
            fell = bool(R['head_ratio'][:, e].min() < 0.5)
            clip = R['in_clip'][:, e] > 0.5
            eps.append(dict(
                takeoff_step=None if takeoff is None else takeoff + 1, landing_step=None if landing is None else landing + 1,
                landing_dx=None if landing is None else float(R['dx'][landing, e]),
                landing_dx_wxyz=None if landing is None else float(R['dxw'][landing, e]),
                apex=float(R['dz'][:, e].max()), fell=fell, landed=(landing is not None) and not fell,
                hand_x_flight=float(R['hx'][flight, e].mean()) if flight else None,
                hand_y_flight=float(R['hy'][flight, e].mean()) if flight else None,
                hand_z_flight=float(R['hz'][flight, e].mean()) if flight else None,
                hand_z_takeoff=None if takeoff is None else float(R['hz'][takeoff:takeoff + 3, e].mean()),
                pose_r=float(R['pose_r'][clip, e].mean()) if clip.any() else None,
                knee_fwd_crouch=float(R['knee'][:15, e].mean()), knee_fwd_crouch_wxyz=float(R['kneew'][:15, e].mean()),
                env_done_steps=[int(i + 1) for i in np.nonzero(R['done'][:, e] > 0.5)[0][:3]]))
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        keys = ['dx', 'dy', 'dz', 'hx', 'hy', 'hz', 'rhx', 'lhx', 'rhz', 'lhz', 'contact', 'head_ratio', 'pose_r', 'in_clip']
        with out_csv.open('w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['episode', 'step'] + keys)
            for e in range(n):
                for i in range(STEPS):
                    w.writerow([e, i + 1] + [round(float(R[k][i, e]), 5) for k in keys])
        payload = dict(spec, n_episodes=n, deterministic=bool(a.deterministic), steps=STEPS, mimic_weights_source=w_src,
                       start_root=[float(x) for x in rp0[0].cpu()], start_heading_xyzw=[float(x) for x in h0[0].cpu()],
                       episodes=eps)
        out_json.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
        print('[JUMPEVAL][OK]', spec['id'], 'n', n, flush=True)
        return {}

    cfg = yaml.safe_load(Path(spec['env_config']).read_text())
    cfg.update(rand_reset=False, visualize_ref_char=False, enable_early_termination=False, pose_termination=False,
               episode_length=max(float(cfg.get('episode_length', 1.77)), 1.9))
    eval_env = out_json.parent / f"{spec['id']}_eval_env.yaml"
    eval_env.parent.mkdir(parents=True, exist_ok=True)
    eval_env.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    mk.test = test_one
    mk.main(['jump_eval', '--mode', 'test', '--test_episodes', '1', '--num_envs', str(a.n),
             '--engine_config', spec['engine_config'], '--env_config', str(eval_env),
             '--agent_config', spec['agent_config'], '--model_file', spec['model_path'],
             '--visualize', 'false', '--video', 'false', '--out_dir', str(out_json.parent / f"proc_{spec['id']}")])


# ---------------------------------------------------------------- driver
def mean_std(v):
    v = [x for x in v if x is not None]
    if not v: return '', ''
    m = sum(v) / len(v)
    return round(m, 4), round(math.sqrt(sum((x - m) ** 2 for x in v) / len(v)), 4)


def summarize(rows_out, tag_dir):
    res, checks = [], {}
    for r in rows_out:
        j = json.loads(Path(r['out_json']).read_text()); E = j['episodes']; n = len(E)
        dxm, dxs = mean_std([e['landing_dx'] for e in E]); apm, aps = mean_std([e['apex'] for e in E])
        res.append(dict(id=r['id'], command_ko=r['command_ko'], model_path=r['model_path'], n_episodes=n,
                        landing_dx_mean=dxm, landing_dx_std=dxs, apex_mean=apm, apex_std=aps,
                        landed_rate=round(sum(e['landed'] for e in E) / n, 4), fall_rate=round(sum(e['fell'] for e in E) / n, 4),
                        hand_x_flight_mean=mean_std([e['hand_x_flight'] for e in E])[0],
                        hand_y_flight_mean=mean_std([e['hand_y_flight'] for e in E])[0],
                        hand_z_flight_mean=mean_std([e['hand_z_flight'] for e in E])[0],
                        hand_z_takeoff_mean=mean_std([e['hand_z_takeoff'] for e in E])[0],
                        mimic_pose_reward_mean=mean_std([e['pose_r'] for e in E])[0],
                        target_value=r['target_value'], hand_frame=HAND_FRAME))
        checks[r['id']] = dict(landing_dx_xyzw=dxm, landing_dx_wxyz=mean_std([e['landing_dx_wxyz'] for e in E])[0],
                               knee_forward_crouch_xyzw=mean_std([e['knee_fwd_crouch'] for e in E])[0],
                               knee_forward_crouch_wxyz=mean_std([e['knee_fwd_crouch_wxyz'] for e in E])[0])
    with (tag_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(res)
    ok = {k: (isinstance(v['landing_dx_xyzw'], float) and v['landing_dx_xyzw'] > 0 and isinstance(v['knee_forward_crouch_xyzw'], float)
              and v['knee_forward_crouch_xyzw'] > 0) for k, v in checks.items()}
    (tag_dir / 'frame_check.json').write_text(json.dumps(dict(
        rule='+X(xyzw heading) is forward if the jump travels to +X AND knees go in front of hips while crouching (steps 1-15)',
        plus_x_is_forward=ok, values=checks), indent=1, ensure_ascii=False))
    print('[JUMPEVAL][FRAME] +X forward (xyzw):', ok)
    print('[JUMPEVAL][DONE]', tag_dir / 'summary.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='tools/mimicraft/models.csv')
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--only', default='', help='comma-separated ids')
    p.add_argument('--worker_spec', default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not (ROOT / 'mimickit/run.py').is_file(): p.error('Run from the repository root')
    if a.worker_spec: return worker(a)
    tag_dir = ROOT / 'output/mimicraft_eval' / ('det' if a.deterministic else f'stoch_n{a.n}')
    rows = list(csv.DictReader(open(a.models, encoding='utf-8-sig')))
    only = set(x for x in a.only.split(',') if x)
    done_rows = []
    for r in rows:
        if only and r['id'] not in only: continue
        if not r['model_path'].strip():
            print('[JUMPEVAL][SKIP] empty model_path:', r['id'], r['command_ko']); continue
        model = ROOT / r['model_path']
        if not model.is_file(): raise SystemExit(f'[JUMPEVAL][ERROR] missing model {model}')
        env = Path(r['env_config']) if r.get('env_config', '').strip() else find_cfg(model, 'env_config.yaml')
        if env is None or not (ROOT / env).is_file():
            raise SystemExit(f'[JUMPEVAL][ERROR] {r["id"]}: env_config.yaml not found next to model; fill env_config column')
        agent = find_cfg(model, 'agent_config.yaml') or BASE_DIR / 'agent_config.yaml'
        engine = find_cfg(model, 'engine_config.yaml') or BASE_DIR / 'engine_config.yaml'
        spec = dict(r, env_config=str(ROOT / env), agent_config=str(agent), engine_config=str(engine),
                    out_json=str(tag_dir / 'per_model' / f"{r['id']}.json"), out_csv=str(tag_dir / 'per_model' / f"{r['id']}_steps.csv"))
        if Path(spec['out_json']).is_file():
            print('[JUMPEVAL][REUSE]', r['id']); done_rows.append(spec); continue
        log = tag_dir / 'logs' / f"{r['id']}.log"; log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), '--n', str(1 if a.deterministic else a.n),
               '--worker_spec', json.dumps(spec, ensure_ascii=False)] + (['--deterministic'] if a.deterministic else [])
        print('[JUMPEVAL][RUN]', r['id'], r['command_ko'], flush=True)
        with log.open('w') as fp:
            pr = subprocess.run(cmd, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT)
        if pr.returncode != 0 or not Path(spec['out_json']).is_file():
            print('\n'.join(log.read_text(errors='replace').splitlines()[-30:]))
            raise SystemExit(f'[JUMPEVAL][ERROR] {r["id"]} failed, see {log}')
        done_rows.append(spec)
    if done_rows: summarize(done_rows, tag_dir)


if __name__ == '__main__':
    main()
