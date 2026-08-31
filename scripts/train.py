# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
import numpy as np
import os
from datetime import datetime

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
import torch

def train(args):
    # Create environment with custom configurations
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    
    # Modify environment configuration for the additional motions and rewards
    env_cfg.motion_types = [
        "walking", "turning", "running", "side-stepping",
        "standing", "crawling", "jumping", "hopping",
        "walking_with_height_change", "sitting", "crouching", 
        "navigating_uneven_terrain", "sprinting", "pacing"
    ]
    
    # Reward configuration
    env_cfg.reward_config = {
        "forward_reward": 1.0,        # Encourage forward motion
        "turning_reward": 0.8,        # Encourage smooth turning
        "running_reward": 1.2,        # Reward for faster locomotion
        "side_step_reward": 0.7,      # Encourage controlled side-stepping
        "standing_reward": 0.5,       # Stability while standing
        "crawling_reward": 0.6,       # Reward for crawling behavior
        "jumping_reward": 1.5,        # Higher reward for jumping due to complexity
        "hopping_reward": 1.0,        # Reward for hopping
        "height_control_reward": 1.0, # Maintain a target height
        "smooth_motion_reward": 0.8,  # Penalize jerky movements
        "energy_efficiency_penalty": -0.2,  # Penalize high energy usage
        "fall_penalty": -5.0,         # Penalize falling
        "task_completion_reward": 2.0, # Reward for task completion
        "obstacle_avoidance_reward": 1.0,  # Reward for avoiding obstacles
        "adaptability_reward": 1.0,   # Reward for adapting to terrain
        "precision_reward": 0.9,      # Reward for precise movements
        "safety_reward": 1.2,         # Reward for safe movements
        "balance_reward": 1.0,        # Reward for maintaining balance
    }

    env_cfg.height_target = 0.5  # Target height to maintain for "walking_with_height_change"
    
    # Integrating sensors into the environment
    env_cfg.sensors = {
        "imu": True,  # IMU for measuring orientation and acceleration
        "joint_encoders": True,  # Joint encoders for position and velocity feedback
        "force_torque_sensors": True,  # Force sensors at feet to measure contact forces
    }
    
    # Define the target height for the height control task
    env_cfg.target_height = 0.5
    
    # Create PPO runner
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    
    # Train with the specified configurations
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    args = get_args()
    train(args)
