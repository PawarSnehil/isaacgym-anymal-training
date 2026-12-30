"""Evaluate one checkpoint on new terrain seeds. Requires the original Linux simulator."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from ablations import compact, configure
from isaac_assets import bind_assets, register_source


def evaluate():
    import isaacgym  # noqa: F401 - register simulator extensions before torch

    register_source()
    import legged_gym.envs  # noqa: F401 - register task classes
    import torch
    from legged_gym.utils import get_args, task_registry

    args = get_args()
    weights = Path(os.environ["CHECKPOINT"]).resolve(strict=True)
    cfg = json.loads((weights.parent / "experiment.json").read_text())
    if args.task != "anymal_c_rough" or args.seed not in (101, 103, 107):
        raise ValueError("Choose anymal_c_rough and a held-out seed: 101, 103 or 107")
    env_cfg, train = task_registry.get_cfgs(name=args.task)
    configure(env_cfg, train, cfg["variant"], cfg["seed"])
    if cfg["variant"] == "efficient":
        from efficient import install

        install(task_registry, args.task, env_cfg, train)
    if cfg.get("compact"):
        torch.backends.cudnn.enabled = False
        compact(
            env_cfg,
            train,
            cfg["environment"]["env"]["num_envs"],
            cfg["training"]["runner"]["max_iterations"],
        )
    bind_assets(env_cfg)
    # The same evaluation disturbances apply to all variants.
    env_cfg.seed = train.seed = args.seed
    env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.randomize_base_mass = True
    env_cfg.domain_rand.push_robots = True
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    args.num_envs = env_cfg.env.num_envs
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(
        env=env, args=args, train_cfg=train, log_root=None
    )
    runner.load(str(weights), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    obs, _ = env.reset()
    terrain_digest = hashlib.sha256(env.terrain.heightsamples.tobytes()).hexdigest()
    first_command = env.commands[:, :2].detach().cpu().tolist()
    first_end = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    first_timeout = torch.zeros_like(first_end, dtype=torch.bool)
    first_return = torch.zeros(env.num_envs, device=env.device)
    sums = torch.zeros(env.num_envs, device=env.device)
    returns = []
    totals = torch.zeros(4, device=env.device)

    def sync():
        if str(env.device).startswith("cuda"):
            torch.cuda.synchronize(env.device)

    sync()
    start = perf_counter()
    steps = int(env.max_episode_length) * (1 if cfg.get("compact") else 3) + 1
    with torch.no_grad():
        for tick in range(steps):
            command = env.commands[:, :2].clone()
            obs, _, rewards, dones, _ = env.step(policy(obs))
            done = dones.bool()
            first = first_end == 0
            first_return += first * rewards
            first_end = torch.where(first & done, tick + 1, first_end)
            first_timeout |= first & done & env.time_out_buf.bool()
            sums += rewards
            returns.append(sums[done].clone())
            sums[done] = 0
            # Exclude reset states from tracking and mechanical power estimates.
            valid = ~done
            totals[0] += (done & ~env.time_out_buf.bool()).sum()
            totals[1] += ((env.base_lin_vel[valid, :2] - command[valid]) ** 2).sum()
            totals[2] += (env.torques[valid] * env.dof_vel[valid]).abs().sum()
            totals[3] += valid.sum()
    sync()
    seconds = perf_counter() - start
    completed = torch.cat(returns)
    falls, error, power, n = totals.tolist()
    if not completed.numel() or not n:
        raise RuntimeError("insufficient samples")
    if not first_end.all():
        raise RuntimeError("Missing first episode for at least one environment")
    summary = {
        "checkpoint": weights.name,
        "variant": cfg["variant"],
        "train_seed": cfg["seed"],
        "test_seed": args.seed,
        "device": str(env.device),
        "num_envs": env.num_envs,
        "timesteps": steps,
        "dt": float(env.dt),
        "terrain_digest": terrain_digest,
        "first_command": first_command,
        "first_end": first_end.tolist(),
        "first_timeout": first_timeout.tolist(),
        "first_return": first_return.tolist(),
        "first_mean_seconds": first_end.float().mean().item() * float(env.dt),
        "first_mean_return": first_return.mean().item(),
        "timeouts": int(completed.numel() - falls),
        "episodes": completed.numel(),
        "return_mean": completed.mean().item(),
        "early_termination_rate": falls / completed.numel(),
        "tracking_rmse": (error / n) ** 0.5,
        "mean_abs_joint_power": power / n,
        "steps_per_second": steps * env.num_envs / seconds,
    }
    dest = weights.parent / f"{weights.stem}-eval-{args.seed}.json"
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print({k: v for k, v in summary.items() if not isinstance(v, list)})


if __name__ == "__main__":
    evaluate()
