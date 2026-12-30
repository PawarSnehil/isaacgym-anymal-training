"""Stream one illustrative trajectory from a smaller GPU scene. No score writes."""

import json
import math
import time

import recovery as rl
import torch
from fit_slope import cool


@torch.no_grad()
def main():
    sim = rl.tr.sim
    args = sim.get_args()
    if args.seed != 419 or not args.headless:
        raise ValueError("Use the fixed demo configuration")
    torch.backends.cudnn.enabled = False
    cool()
    env = sim.scene(args, 3, 32)
    rl.reset(env)
    ctl = rl.Controller(env, 32)
    models = torch.load(rl.OUT / "fit-409.pt", map_location=env.device)
    actors = []
    for m in models:
        a = rl.network(4).to(env.device)
        a.load_state_dict(m["actor"])
        actors.append(a.eval())
    names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
    print("Rigid links", names)
    ids = [
        names.index(leg + "_" + joint)
        for leg in ("LF", "RF", "LH", "RH")
        for joint in ("HIP", "THIGH", "SHANK", "FOOT")
    ]
    idx = torch.arange(32, device=env.device)
    angle = idx % 8 * math.pi / 4
    cmd = (
        torch.stack((angle.cos(), angle.sin()), 1) * (0.25 + 0.15 * (idx // 8))[:, None]
    ).repeat(3, 1)
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    j = 25
    progress = env.work.new_zeros(())
    start = time.monotonic()
    for tick in range(1000):
        if tick == 500:
            cmd = -cmd
        env.commands[:, :2] = cmd
        if tick == 600:
            env.root_states[:, 8] += (0.75 * (1 - 2 * ((idx // 4) % 2))).repeat(3)
            env.gym.set_actor_root_state_tensor(
                env.sim, sim.gymtorch.unwrap_tensor(env.root_states)
            )
        if tick % 5 == 0:
            obs = ctl.observe(cmd)
            u = torch.cat([a(x).tanh() for a, x in zip(actors, obs.chunk(3))])
        ctl.meter.begin(active)
        env.work.zero_()
        _, _, _, done, _ = env.step(ctl.step(tick, cmd, u))
        active &= ~done.bool()
        if not active[j].item():
            raise RuntimeError("Selected first episode ended early")
        progress += env.dt * (env.base_lin_vel[j, :2] * cmd[j]).sum() / cmd[j].norm()
        # Refresh after the last substep. Render the body frames directly.
        env.gym.refresh_rigid_body_state_tensor(env.sim)
        data = dict(
            step=tick + 1,
            body=env.root_states[j, :3].tolist(),
            legs=ctl.meter.body[j, ids, :3].tolist(),
            loaded=ctl.meter.contact[j].tolist(),
            labels=ctl.meter.feet,
            tilt=float(env.projected_gravity[j, :2].norm()),
            slip=float(ctl.meter.speed[j, 0]),
            distance=float(progress),
            power=float(env.work[j] / env.dt),
            gain=float(ctl.planner.gain[j, 0]),
        )
        print("FRAME " + json.dumps(data, allow_nan=False), flush=True)
        time.sleep(max(0, start + (tick + 1) * 0.055 - time.monotonic()))


if __name__ == "__main__":
    main()
