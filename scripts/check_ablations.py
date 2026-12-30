"""Check changes on repository configs without importing the Isaac Gym runtime."""

import runpy
import sys
from pathlib import Path
from types import ModuleType

from ablations import SEEDS, VARIANTS, compact, configure
from isaac_assets import bind_assets, register_source

root = Path(__file__).resolve().parents[1]
register_source()
for name in VARIANTS:
    for seed in SEEDS:
        for path in (
            "base/base_config",
            "base/legged_robot_config",
            "anymal_c/mixed_terrains/anymal_c_rough_config",
        ):
            key = "legged_gym.envs." + path.replace("/", ".")
            module = ModuleType(key)
            module.__dict__.update(
                runpy.run_path(str(root / "envs" / (path + ".py")), run_name=key)
            )
            sys.modules[key] = module
        env, cfg = module.AnymalCRoughCfg(), module.AnymalCRoughCfgPPO()
        configure(env, cfg, name, seed)
        bind_assets(env)
        assert env.seed == cfg.seed == seed and env.env.num_envs == 64
        assert env.env.num_observations == (48 if name == "no_heights" else 235)
        assert env.terrain.measure_heights == (name != "no_heights")
        assert env.domain_rand.randomize_base_mass == (name != "fixed_dynamics")
        assert env.rewards.scales.torques == (
            -0.00002 if name == "torque_penalty" else -0.00001
        )
        assert env.terrain.max_init_terrain_level < env.terrain.num_rows
        for count in (4, 8, 16, 32):
            compact(env, cfg, count, 2)
            assert env.terrain.max_init_terrain_level < env.terrain.num_rows
            assert cfg.runner.max_iterations == 2 and env.env.num_envs == count
            assert env.sim.physx.max_gpu_contact_pairs == 2**17
            assert cfg.policy.actor_hidden_dims == [128, 64]
            assert cfg.policy.critic_hidden_dims == [128, 64]
print(
    "Verified 12 configurations and their four compact sizes against the ANYmal C assets."
)
