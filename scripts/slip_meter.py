"""Direct stance motion from the four rigid-body poses and ground forces."""

import torch


def sphere_center(body):
    # ANYmal C foot sphere is centred 22.5 mm above the foot link origin.
    x, y, z, w = body[..., 3:7].unbind(-1)
    return body[..., :3] + 0.0225 * torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), -1
    )


def sliding(center, previous, omega, dt):
    # Velocity of the bottom point on a 30 mm-radius sphere, including rolling.
    v = (center[..., :2] - previous[..., :2]) / dt
    spin = 0.03 * torch.stack((-omega[..., 1], omega[..., 0]), -1)
    return (v + spin).norm(dim=-1), v.norm(dim=-1)


class SlipMeter:
    def __init__(self, env, gymtorch):
        self.env = env
        self.dt = env.sim_params.dt
        self.body = gymtorch.wrap_tensor(
            env.gym.acquire_rigid_body_state_tensor(env.sim)
        ).view(env.num_envs, -1, 13)
        names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
        self.feet = [names[i] for i in env.feet_indices.tolist()]
        if len(self.feet) != 4 or not all(name.endswith("_FOOT") for name in self.feet):
            raise ValueError(self.feet)
        self.prev = None
        self.contact = torch.zeros(
            (env.num_envs, 4), dtype=torch.bool, device=env.device
        )
        self.sums = torch.zeros((env.num_envs, 4, 5), device=env.device)
        self.speed = torch.zeros((env.num_envs, 1), device=env.device)
        self.samples = 0

    def begin(self, active):
        self.active = active[:, None]
        self.first = True

    def reset(self):
        self.sums.zero_()
        self.speed.zero_()
        self.contact.zero_()
        self.prev = None
        self.samples = 0

    def before_substep(self):
        if not self.first:
            self.sample()
        self.first = False

    def sample(self):
        e = self.env
        e.gym.refresh_rigid_body_state_tensor(e.sim)
        e.gym.refresh_net_contact_force_tensor(e.sim)
        body = self.body[:, e.feet_indices]
        p = sphere_center(body)
        loaded = (e.contact_forces[:, e.feet_indices, 2] > 5.0) & self.active
        if self.prev is not None:
            speed, raw = sliding(p, self.prev, body[:, :, 10:13], self.dt)
            stance = loaded & self.contact
            self.sums[:, :, 0] += stance * self.dt
            self.sums[:, :, 1] += stance * speed * self.dt
            self.sums[:, :, 2] += stance * raw * self.dt
            self.sums[:, :, 3] += (stance & (speed > 0.1)) * self.dt
            self.speed.lerp_(
                (speed * stance).sum(1, keepdim=True)
                / stance.sum(1, keepdim=True).clamp_min(1),
                0.08,
            )
        self.sums[:, :, 4] += loaded * self.dt
        self.contact = loaded
        self.prev = p
        self.samples += 1

    def export(self, rows):
        if (
            self.samples != 4000
            or not torch.isfinite(self.sums).all()
            or self.sums[:, :, 0].sum() == 0
        ):
            raise ValueError("No usable foot samples")
        for r, values in zip(rows, self.sums.tolist()):
            r["feet"] = dict(zip(self.feet, values))
