"""Launch one fresh process per experiment in a complete legged_gym installation."""

import json
import os
from pathlib import Path
from time import perf_counter

from isaac_assets import bind_assets, register_source

VARIANTS = ("baseline", "torque_penalty", "no_heights", "fixed_dynamics")
SEEDS = (11, 19, 23)


def configure(env, cfg, name, seed):
    if name not in (*VARIANTS, "efficient") or seed not in SEEDS:
        raise ValueError("unknown run")
    cfg.seed = env.seed = seed
    cfg.runner.run_name = f"{name}_{seed}"
    cfg.runner.max_iterations = 100
    env.env.num_envs = 64
    env.terrain.num_rows, env.terrain.num_cols = 5, 10
    env.terrain.max_init_terrain_level = env.terrain.num_rows - 1
    if name == "torque_penalty":
        env.rewards.scales.torques *= 2
    elif name == "no_heights":
        env.terrain.measure_heights = False
        env.env.num_observations = 48
    elif name == "fixed_dynamics":
        env.domain_rand.randomize_friction = False
        env.domain_rand.randomize_base_mass = False
        env.domain_rand.push_robots = False


def compact(env, cfg, count, iterations):
    """Scale the terrain and contact buffer together for the laptop trial."""
    if count not in (4, 8, 16, 32) or not 1 <= iterations <= 100:
        raise ValueError("Choose 4, 8, 16 or 32 environments and 1–100 updates")
    env.env.num_envs = count
    env.terrain.num_rows, env.terrain.num_cols = 3, 4
    env.terrain.border_size = 5.0
    env.terrain.max_init_terrain_level = 1
    env.sim.physx.max_gpu_contact_pairs = 2**17
    env.sim.physx.default_buffer_size_multiplier = 1
    env.sim.physx.num_threads = 2
    cfg.runner.max_iterations = iterations
    cfg.runner.save_interval = 25
    cfg.policy.actor_hidden_dims = [128, 64]
    cfg.policy.critic_hidden_dims = [128, 64]


def train():
    import isaacgym  # noqa: F401 - register simulator extensions before torch

    register_source()
    import legged_gym.envs  # noqa: F401 - register task classes
    import torch
    from legged_gym.utils import get_args, task_registry
    from legged_gym.utils.helpers import class_to_dict

    args = get_args()
    if args.task != "anymal_c_rough":
        raise ValueError("Use --task anymal_c_rough")
    name = os.environ["VARIANT"]
    env_cfg, cfg = task_registry.get_cfgs(name=args.task)
    configure(env_cfg, cfg, name, args.seed)
    trial = args.num_envs is not None
    if name == "efficient":
        from efficient import install

        if not trial:
            raise ValueError("Set a compact environment count")
        install(task_registry, args.task, env_cfg, cfg)
    if trial:
        compact(env_cfg, cfg, args.num_envs, args.max_iterations or 2)
        torch.backends.cudnn.enabled = False
    bind_assets(env_cfg)
    args.num_envs = env_cfg.env.num_envs
    args.max_iterations = cfg.runner.max_iterations
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    print("Spawned", env.num_envs, "robots on", env.device, flush=True)
    runner, _ = task_registry.make_alg_runner(
        env=env,
        args=args,
        train_cfg=cfg,
        log_root=os.getenv("ISAAC_LOG_ROOT", "default"),
    )
    path = Path(runner.log_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "experiment.json").write_text(
        json.dumps(
            {
                "variant": name,
                "compact": trial,
                "device": str(env.device),
                "rl_device": args.rl_device,
                "physics_gpu": bool(env.sim_params.physx.use_gpu),
                "seed": args.seed,
                "environment": class_to_dict(env_cfg),
                "training": class_to_dict(cfg),
            },
            default=str,
            indent=2,
        )
    )
    runner.save(str(path / "initial.pt"))
    if args.rl_device.startswith("cuda"):
        torch.cuda.synchronize()
    start = perf_counter()
    runner.learn(
        num_learning_iterations=cfg.runner.max_iterations, init_at_random_ep_len=True
    )
    if args.rl_device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    steps = env.num_envs * cfg.runner.num_steps_per_env * cfg.runner.max_iterations
    summary = {
        "variant": name,
        "seed": args.seed,
        "envs": env.num_envs,
        "updates": cfg.runner.max_iterations,
        "device": str(env.device),
        "gpu_pipeline": env.sim_params.use_gpu_pipeline,
        "gpu_physics": env.sim_params.physx.use_gpu,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name()
        if args.rl_device.startswith("cuda")
        else None,
        "seconds": seconds,
        "transitions": steps,
        "steps_per_second": steps / seconds,
    }
    (path / "training.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("Completed training in", path)


if __name__ == "__main__":
    if os.getenv("VARIANT"):
        train()
    else:
        for variant in VARIANTS:
            for seed in SEEDS:
                print(
                    f"VARIANT={variant} python scripts/ablations.py --task anymal_c_rough --seed {seed} --headless"
                )
