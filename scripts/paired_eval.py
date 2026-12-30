"""One GPU scene, repeated physical test cases and private local PPO checkpoints."""

import hashlib
import json
import os
from pathlib import Path

import isaacgym  # noqa: F401
from ablations import SEEDS, compact, configure
from isaac_assets import ROOT, bind_assets, register_source
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

register_source()
import numpy as np
import torch
from efficient import filtered_action
from legged_gym.envs.anymal_c.anymal import Anymal
from legged_gym.utils import get_args, task_registry
from torch import nn

COUNT = 32
STEPS = 1000
RUNS = Path(os.environ["ISAAC_LOG_ROOT"])
STUDY = RUNS.parent / "study-v1"


def checkpoints():
    models = {}
    for variant in ("baseline", "efficient"):
        for seed in SEEDS:
            tag = f"{variant}-{seed}"
            folder = Path((STUDY / (tag + ".path")).read_text().strip()).resolve()
            if folder.parent != RUNS.resolve():
                raise ValueError("Checkpoint outside local runs")
            meta = json.loads((folder / "training.json").read_text())
            if (meta["seed"], meta["variant"], meta["updates"], meta["envs"]) != (
                seed,
                variant,
                100,
                32,
            ):
                raise ValueError(meta)
            if not (meta["gpu_pipeline"] and meta["gpu_physics"]):
                raise ValueError("GPU simulation required")
            path = folder / "model_100.pt"
            weights = torch.load(str(path), map_location="cpu")["model_state_dict"]
            actor = nn.Sequential(
                nn.Linear(235, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
                nn.Linear(64, 12),
            )
            actor.load_state_dict(
                {k[6:]: v for k, v in weights.items() if k.startswith("actor.")}
            )
            meta.update(
                checkpoint=folder.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            models[tag] = (actor.to("cuda:0").eval(), meta)
    return models


class PolicyBatch:
    """One GPU matrix product per layer across all checkpoint groups."""

    def __init__(self, actors):
        self.layers = []
        for layer in (0, 2, 4):
            weights = torch.stack([model[layer].weight.T for model in actors.values()])
            bias = torch.stack([model[layer].bias for model in actors.values()])
            self.layers.append((weights, bias[:, None, :]))
        self.filtered = torch.tensor(
            [not k.startswith("baseline") for k in actors], device="cuda:0"
        )[:, None, None]

    def __call__(self, observations, previous):
        x = observations[:-COUNT].reshape(-1, COUNT, 235)
        for i, (weights, bias) in enumerate(self.layers):
            x = torch.baddbmm(bias, x, weights)
            if i < 2:
                x = nn.functional.elu(x)
        targets = filtered_action(x, previous[:-COUNT].reshape_as(x))
        action = torch.where(self.filtered, targets, x).flatten(0, 1)
        return torch.cat((action, torch.zeros_like(previous[-COUNT:])))


class Matched(Anymal):
    """Each group of 32 has the same poses, start velocities, material and load."""

    slip_meter = None

    def post_physics_step(self):
        if self.slip_meter is not None:
            self.slip_meter.sample()
        super().post_physics_step()

    def _get_env_origins(self):
        super()._get_env_origins()
        self.env_origins[:] = self.terrain_origins[self.rows, self.cols].repeat(
            self.groups, 1
        )

    def _process_rigid_body_props(self, props, env_id):
        props[0].mass += float(self.loads[env_id % self.cases])
        return props

    def _process_rigid_shape_props(self, props, env_id):
        for item in props:
            item.friction = float(self.friction[env_id % self.cases])
        return props

    def _reset_dofs(self, ids):
        self.dof_pos[ids] = self.default_dof_pos * self.jitter[ids % self.cases]
        self.dof_vel[ids] = 0.0
        indices = ids.int()
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(indices),
            len(ids),
        )

    def _reset_root_states(self, ids):
        self.root_states[ids] = self.base_init_state
        self.root_states[ids, :3] += self.env_origins[ids]
        self.root_states[ids, :2] += self.offset[ids % self.cases]
        self.root_states[ids, 7:13] = self.velocity[ids % self.cases]
        indices = ids.int()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(indices),
            len(ids),
        )

    def _resample_commands(self, ids):
        self.commands[ids] = 0

    def _compute_torques(self, actions):
        if self.slip_meter is not None:
            self.slip_meter.before_substep()
        tau = super()._compute_torques(actions)
        self.work += self.sim_params.dt * (
            tau.view_as(self.dof_vel) * self.dof_vel
        ).abs().sum(1)
        return tau


def scene(args, groups, cases=COUNT):
    cfg, train = task_registry.get_cfgs(name=args.task)
    configure(cfg, train, "baseline", 11)
    compact(cfg, train, 32, 100)
    if cases < COUNT or groups > 12:
        # Repeated starts overlap in the broad phase before collision filtering.
        cfg.sim.physx.default_buffer_size_multiplier = 6
        cfg.sim.physx.max_gpu_contact_pairs = 2**19
    cfg.env.num_envs = cases * groups
    args.num_envs = cfg.env.num_envs
    cfg.seed = args.seed
    cfg.noise.add_noise = False
    cfg.terrain.curriculum = False
    cfg.commands.heading_command = False
    cfg.commands.resampling_time = 60
    cfg.domain_rand.push_robots = False
    bind_assets(cfg)
    rng = np.random.default_rng(args.seed)

    def tensor(x):
        return torch.as_tensor(x, device="cuda:0", dtype=torch.float32)

    class Cases(Matched):
        pass

    Cases.groups = groups
    Cases.cases = cases
    Cases.rows = torch.as_tensor(rng.integers(0, 3, cases), device="cuda:0")
    Cases.cols = torch.arange(cases, device="cuda:0") % 4
    Cases.friction = rng.uniform(0.5, 1.25, cases)
    Cases.loads = rng.uniform(-5, 5, cases)
    Cases.offset = tensor(rng.uniform(-1, 1, (cases, 2)))
    Cases.velocity = tensor(rng.uniform(-0.5, 0.5, (cases, 6)))
    Cases.jitter = tensor(rng.uniform(0.5, 1.5, (cases, 12)))
    task_registry.register(args.task, Cases, cfg, train)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=cfg)
    if env.device != "cuda:0" or not env.sim_params.physx.use_gpu:
        raise RuntimeError("Expected CUDA and GPU PhysX")
    env.work = torch.zeros(env.num_envs, device=env.device)
    return env


@torch.no_grad()
def benchmark(experiment=None):
    torch.backends.cudnn.enabled = False
    args = get_args()
    allowed = (
        (101, 103, 107, 109, 113) if experiment is None else (149, 151, 157, 163, 167)
    )
    if args.seed not in getattr(experiment, "maps", allowed) or not args.headless:
        raise ValueError("Only held-out seeds in headless mode")
    models = checkpoints()
    # Applying the same filter to the original checkpoints isolates the
    # inference-only effect from changing the training objective and noise.
    actors = {name: entry[0] for name, entry in models.items()}
    for seed in SEEDS:
        actors[f"filtered-{seed}"] = actors[f"baseline-{seed}"]
    names = list(actors) + ["stance"]
    params = None
    from trot import Trot, candidates, testing

    final = args.seed in (109, 113) or experiment is not None
    if final:
        stage = "walking"
        params = testing(SEEDS)
        names = list(params)
        actors = {f"blend-{s}": actors[f"baseline-{s}"] for s in SEEDS}
        if experiment is not None:
            params.pop("reference")
            names = list(params) + list(experiment.weights(args.seed))
    elif args.seed == 101:
        stage = os.getenv("GAIT_STAGE", "gait")
        if stage not in ("gait", "sweep", "fast"):
            raise ValueError("Unknown gait search")
        params = candidates(stage)
        names = list(params)
    env = scene(args, len(names))
    # BaseTask.reset() advances physics once. Contact resolution can already
    # differ across copies by then. Pair cases before the first integration.
    env.reset_idx(torch.arange(env.num_envs, device=env.device))
    env.base_quat[:] = env.root_states[:, 3:7]
    env.base_lin_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 7:10])
    env.base_ang_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 10:13])
    env.projected_gravity[:] = quat_rotate_inverse(env.base_quat, env.gravity_vec)
    env.measured_heights = env._get_heights()
    env.compute_observations()
    obs = env.obs_buf
    batch = PolicyBatch(actors) if args.seed != 101 else None
    gait = Trot(env, params, COUNT) if params else None
    if final:
        # PolicyBatch reserves one final group for zero actions.
        size = (len(actors) + 1) * COUNT
        residual = torch.zeros_like(env.actions[:size])
        if experiment is not None:
            feedback = experiment.policy(env, COUNT)
            snapshots = []
    print("Matched environments", env.num_envs, "on", env.device)
    # Paired starts, even when the order of evaluation changes.
    for x in (env.root_states, env.dof_pos, env.dof_vel, env.commands, obs):
        torch.testing.assert_close(x, x[:COUNT].repeat(len(names), 1), rtol=0, atol=0)
    index = torch.arange(COUNT, device=env.device)
    angle = (index % 8) * np.pi / 4
    speed = 0.25 + 0.15 * (index // 8)
    target = (
        torch.stack((torch.cos(angle), torch.sin(angle)), 1) * speed[:, None]
    ).repeat(len(names), 1)
    kick = (0.75 * (1 - 2 * ((index // 4) % 2))).repeat(len(names))
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    totals = torch.zeros((env.num_envs, 6), device=env.device)
    for tick in range(STEPS):
        if tick in (0, 500):
            if tick:
                target = -target
            env.commands[:, :2] = target
            env.compute_observations()
            obs = env.obs_buf
        if tick == 600:
            env.root_states[:, 8] += kick
            env.gym.set_actor_root_state_tensor(
                env.sim, gymtorch.unwrap_tensor(env.root_states)
            )
        if final:
            residual = batch(obs[:size], residual)
            if experiment is not None:
                actions = torch.cat(
                    (gait(tick, target[:size]), feedback(tick, target[size:], env))
                )
            else:
                actions = gait(tick, target)
            actions[:size] += 0.25 * residual
        else:
            actions = gait(tick, target) if gait else batch(obs, env.actions)
        if tick == 0 and batch:
            for j, (name, policy) in enumerate(actors.items()):
                sl = slice(j * COUNT, (j + 1) * COUNT)
                reference = policy(obs[sl])
                if not name.startswith("baseline"):
                    reference = filtered_action(reference, env.actions[sl])
                actual = residual if final else actions
                torch.testing.assert_close(actual[sl], reference, atol=1e-5, rtol=1e-4)
        env.work.zero_()
        if env.slip_meter is not None:
            env.slip_meter.begin(active)
        if hasattr(experiment, "observe"):
            experiment.observe(tick, env, active)
        obs, _, _, done, _ = env.step(actions)
        # Charge work through the terminal substep. Measure velocity using the
        # pre-reset body velocity cached by post_physics_step.
        v = env.base_lin_vel[:, :2]
        along = (v * target).sum(1) / target.norm(dim=1)
        totals[:, 0] += active
        totals[:, 1] += active * env.work
        totals[:, 2] += active * (v - target).square().sum(1)
        totals[:, 3] += active * env.dt * along
        totals[:, 4] += active * env.dt * target.norm(dim=1)
        totals[:, 5] += active * env.projected_gravity[:, :2].square().sum(1)
        active &= ~done.bool()
        if experiment is not None and tick % 50 == 49:
            snapshots.append(
                torch.stack((totals[:, 3], totals[:, 1], active.float()), 1)
                .view(len(names), COUNT, 3)
                .mean(1)
            )
        if tick % 250 == 249:
            print("Step", tick + 1, flush=True)
    if not torch.isfinite(totals).all():
        raise RuntimeError("Nonfinite metrics")
    rows = []
    completed = active.tolist()
    for i, (steps, work, err, progress, demand, tilt) in enumerate(totals.tolist()):
        rows.append(
            {
                "policy": names[i // COUNT],
                "case": i % COUNT,
                "steps": int(steps),
                "survived": completed[i],
                "work_j": work,
                "error_sq": err,
                "progress_m": progress,
                "demand_m": demand,
                "tilt_sq": tilt,
            }
        )
    result = {
        "start": "pre-integration",
        "terrain": args.seed,
        "terrain_digest": hashlib.sha256(
            env.terrain.heightsamples.tobytes()
        ).hexdigest(),
        "training": {k: v[1] for k, v in models.items()},
        "dt": float(env.dt),
        "horizon": STEPS,
        "friction": env.friction.tolist(),
        "mass_kg_added": env.loads.tolist(),
        "start_cells": torch.stack((env.rows, env.cols), 1).tolist(),
        "velocity": env.velocity.tolist(),
        "joint_factors": env.jitter.tolist(),
        "offset": env.offset.tolist(),
        "first_command": (-target[:COUNT]).tolist(),
        "kick": kick[:COUNT].tolist(),
        "rows": rows,
    }
    dest = ROOT / "isaac_trial" / f"paired-{args.seed}.json"
    if gait:
        result["gait"] = params
        if final:
            result["residual_gain"] = 0.25
        dest = ROOT / "isaac_trial" / f"{stage}-{args.seed}.json"
    if experiment is not None:
        if env.slip_meter is not None:
            env.slip_meter.export(rows)
        if hasattr(experiment, "diagnostics"):
            result["planner"] = experiment.diagnostics()
        result.update(
            weights=experiment.params,
            trace=dict(zip(names, torch.stack(snapshots, 1).tolist())),
        )
        dest = experiment.destination(args.seed)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Saved", dest)


if __name__ == "__main__":
    benchmark()
