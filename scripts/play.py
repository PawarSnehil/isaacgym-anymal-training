import os
import numpy as np
import isaacgym  # First, import Isaac Gym
from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, task_registry, Logger

import torch  # Import torch after isaacgym


# Main function to run the simulation and interact with the policy
def play(args):
    # Retrieve environment and training configurations for the task
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # Override some parameters for testing (can be adjusted for different tests)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)  # Limit number of environments
    env_cfg.terrain.num_rows = 5  # Number of rows for terrain
    env_cfg.terrain.num_cols = 5  # Number of columns for terrain
    env_cfg.terrain.curriculum = False  # Disable curriculum
    env_cfg.noise.add_noise = False  # Disable noise in environment
    env_cfg.domain_rand.randomize_friction = False  # Disable friction randomization
    env_cfg.domain_rand.push_robots = False  # Disable random pushing of robots

    # Create the environment based on the configuration
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()  # Get initial observations from the environment

    # Debug: Print shape of env.commands to check if it matches expected size
    print("Expected shape of env.commands:", env.commands.shape)

    # Load the trained PPO policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    # Ensure RNN weights are compacted (if using an RNN model)
    if hasattr(policy, "flatten_parameters"):
        policy.flatten_parameters()

    # Optionally export the policy as a JIT module for optimized performance
    EXPORT_POLICY = True
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as JIT script to: ', path)

    # Logger to keep track of robot states
    logger = Logger(env.dt)

    # Predefined movement commands (walking, turning, etc.)
    movement_commands = [
        {"name": "walking", "command": [1.0, 0.0, 0.0]},
        {"name": "turning", "command": [0.3, 0.0, 0.0, -2]},
        {"name": "running", "command": [2.0, 0.0, 0.0]},
        {"name": "side-stepping", "command": [0.0, 1.0, 0.0]},
        {"name": "standing", "command": [0.0, 0.0, 0.0]},
        {"name": "sprinting", "command": [3.0, 0.0, 0.0]},
        {"name": "pacing", "command": [1.0, -0.3, 0.3]},
    ]

    # Adjust the movement commands to match the expected length (padded or truncated)
    expected_command_length = env.commands.shape[1]
    for movement in movement_commands:
        command = movement["command"]
        if len(command) < expected_command_length:
            command += [0.0] * (expected_command_length - len(command))  # Pad with zeros
        elif len(command) > expected_command_length:
            command = command[:expected_command_length]  # Truncate if too long
        movement["command"] = command

    # Iterate over each movement command to test the robot's response
    for movement in movement_commands:
        print(f"Testing movement: {movement['name']}")
        try:
            for step in range(100):  # Execute each movement for 100 steps
                # Prepare the command tensor for the robot's movement
                command_tensor = torch.tensor(movement["command"], device=env.device)
                env.commands[:] = command_tensor.repeat(env.num_envs, 1)  # Apply the command to all environments
                # Get actions from the policy based on the current observation
                actions = policy(obs.detach())
                # Step the environment using the actions from the policy
                obs, _, _, _, _ = env.step(actions.detach())
        except Exception as e:
            print(f"Error during movement '{movement['name']}': {e}")

    # Plot the states of the robot after testing
    logger.plot_states()

# Entry point for the script
if __name__ == '__main__':
    args = get_args()  # Get arguments from the command line or default
    play(args)  # Run the play function with the provided arguments
