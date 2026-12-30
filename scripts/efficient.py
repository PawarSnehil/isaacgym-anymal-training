"""Compact PPO variant for the ANYmal C task. Simulation only."""

import torch
from legged_gym.envs.anymal_c.anymal import Anymal


def filtered_action(raw, previous):
    # Keep the existing 0.5 rad/action gain, with a soft ±0.30 rad target bound.
    target = 0.6 * torch.tanh(raw)
    return torch.lerp(previous, target, 0.3)


class EfficientAnymal(Anymal):
    def step(self, actions):
        previous = self.actions * (self.episode_length_buf > 0).unsqueeze(1)
        return super().step(filtered_action(actions, previous))

    def _reward_joint_power(self):
        return (self.torques * self.dof_vel).abs().sum(dim=1)

    def _reward_progress(self):
        command = self.commands[:, :2]
        speed = command.norm(dim=1)
        along = (command * self.base_lin_vel[:, :2]).sum(dim=1) / speed.clamp_min(0.2)
        return torch.minimum(along, speed).clamp_min(-1.0)

    def _reward_upright(self):
        return (-self.projected_gravity[:, 2]).clamp(0, 1)


def install(registry, task, env, train):
    registry.register(task, EfficientAnymal, env, train)
    train.policy.init_noise_std = 0.45
    train.algorithm.entropy_coef = 0.002
    train.algorithm.desired_kl = 0.006
    env.rewards.only_positive_rewards = False
    scales = env.rewards.scales
    scales.tracking_lin_vel = 2.5
    scales.tracking_ang_vel = 0.4
    scales.progress = 1.8
    scales.orientation = -1.5
    scales.upright = 0.75
    scales.joint_power = -0.002
    scales.action_rate = -0.045
    scales.feet_air_time = 0.25
    scales.termination = -25.0
