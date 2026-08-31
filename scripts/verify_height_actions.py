from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import numpy as np
import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, task_registry, Logger

import torch


def verify_height_actions(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # Override some parameters for debugging
    env_cfg.env.num_envs = 1  # Use a single environment for focused debugging
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    # Prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()

    # Load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    # Ensure RNN weights are compacted (if using an RNN model)
    if hasattr(policy, "flatten_parameters"):
        policy.flatten_parameters()

    # Export policy as a JIT module (optional)
    EXPORT_POLICY = True
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as JIT script to:', path)

    logger = Logger(env.dt)

    # Define height-related commands
    height_commands = [
        {"name": "jumping", "command": [0.0, 0.0, 20.0]},  # Amplified jump command
        {"name": "crouching", "command": [0.0, 0.0, -10.0]},  # Deeper crouch command
    ]

    # Adjust command dimensions to match environment
    expected_command_length = env.commands.shape[1]
    for command in height_commands:
        command_data = command["command"]
        if len(command_data) < expected_command_length:
            command_data += [0.0] * (expected_command_length - len(command_data))  # Pad with zeros
        elif len(command_data) > expected_command_length:
            command_data = command_data[:expected_command_length]  # Truncate extra dimensions
        command["command"] = command_data

    # Verify height actions
    for command in height_commands:
        print(f"Testing height action: {command['name']}")
        try:
            initial_height = env.root_states[:, 2].clone()  # Initial height (z-coordinate)
            print(f"Initial height: {initial_height.mean().item():.4f}")

            for step in range(100):  # Run the command for 100 steps
                command_tensor = torch.tensor(command["command"], device=env.device)
                env.commands[:] = command_tensor.repeat(env.num_envs, 1)

                actions = policy(obs.detach())
                obs, _, _, _, _ = env.step(actions.detach())

                current_height = env.root_states[:, 2].clone()  # Current height (z-coordinate)
                height_change = current_height.mean().item() - initial_height.mean().item()
                print(f"Step {step + 1}: Current height: {current_height.mean().item():.4f}, Height change: {height_change:.4f}")

                # Update initial height dynamically for better tracking
                initial_height = current_height.clone()

        except Exception as e:
            print(f"Error during '{command['name']}': {e}")

    logger.plot_states()


if __name__ == '__main__':
    args = get_args()
    verify_height_actions(args)
