# ANYmal C · Balance after a push

[Watch the recorded trial](https://pawarsnehil.github.io/isaacgym-anymal-training/) · [First test](isaac_trial/ppo_recovery/scores.csv) · [Independent confirmation](isaac_trial/ppo_recovery/confirm-scores.csv)

[![ANYmal C just after the sideways push, reconstructed from frame 606 in Blender](docs/anymal-pose.jpg)](https://pawarsnehil.github.io/isaacgym-anymal-training/)

*Blender reconstruction at 12.12 seconds. The pose comes from the recorded link positions. The studio lighting and floor are illustrative. [ANYbotics model license](ANYmal_c_license.txt).*

I wanted to know whether a small learned correction could make a quadruped walk farther without spending more energy or losing its footing. The difficult part was deciding what to do with a small gain in distance when one of the feet started sliding more.

Open the replay and select **Watch push**. The command reverses at 10 seconds. At 12 seconds the simulator adds 0.75 m/s of lateral velocity. The replay uses measured joint positions from one example on map 419. You can switch views, pause and scrub through all 1,000 frames.

## Results

Across 96 starting conditions and three seeds, the full correction added **1.46 cm** on average. Its paired 95% bootstrap interval ran from −0.33 to +3.16 cm. Slip increased by 1.2%. I kept the guarded gait.

| First three maps | Guarded gait | Full residual PPO | Half gain |
| --- | ---: | ---: | ---: |
| Mean signed progress | 2.360 m | 2.375 m | 2.361 m |
| Finished | 288/288 | 288/288 | 288/288 |
| Recovered and finished | 269/288 | 270/288 | 269/288 |
| Work per metre | 504.58 J | 500.76 J | 503.37 J |
| Mean joint power | 59.55 W | 59.47 W | 59.42 W |
| Stance slip | 21.85 mm/s | 22.11 mm/s | 21.73 mm/s |

Half gain looked promising enough to check on three fresh maps. It finished 281 of 288 trials against 284 for the guarded gait. Its average progress also fell short, at 2.291 m against 2.297 m.

The mean commanded distance was **9.50 m**. Progress integrates velocity along the current body-frame command, including the reversal. Joint work estimates mechanical effort in simulation. These runs give no measurement of battery use or physical robot performance.

## Check the results

Python 3.11 and the standard library are enough to recompute the tables from the saved trials. The tests check the map split, recorded checkpoint identity, foot measurements and controller selection. The trained weights are excluded.

```sh
python scripts/test_recovery.py
python scripts/recovery_report.py
python scripts/export_replay.py
```

Open [docs/index.html](docs/index.html) locally after cloning. The browser draws an illustrative run from a smaller 96-robot scene. The measured comparisons use separate scenes with 416 robots. A loaded foot is green, an unloaded foot is orange.

## How it works

- [Controller](scripts/recovery.py) · Three PPO policies adjust stride, knee motion, levelling and damping every five control ticks. The terrain guard can still override the correction. Training used two maps, six rounds per seed and three pushes per round.
- [Evaluation](scripts/recovery_eval.py) · Each trial lasts up to 20 seconds. Recovery requires 0.20 continuous seconds with horizontal gravity below 0.10 g and velocity within 0.20 m/s of the pre-push average. Misses and early stops receive the two-second cap.
- [Decision](scripts/recovery_report.py) · Progress must increase without a regression in completion, recovery, tilt, power, work per metre or slip. Resampling keeps all seeds for each start together. The interval applies to these maps.
- [Contact measurement](scripts/slip_meter.py) · The simulator samples each foot at 200 Hz. The estimate uses the loaded contact point and includes the foot's rotation.

## Training environment

The GPU experiment used Ubuntu 24.04 under WSL, an RTX 3050 Laptop GPU, Isaac Gym Preview 4, Python 3.8, PyTorch 1.13.1 with CUDA 11.7 and rsl_rl 1.0.2. The [launcher](scripts/trial.sh) expects a prepared environment with a Python virtual environment, Isaac Gym and rsl_rl under `ISAAC_HOME`. Set `ANYMAL_RESOURCES` to the resources directory from [legged_gym at the tested revision](https://github.com/leggedrobotics/legged_gym/tree/8fa29acc6fd1910c3d9659eef6310bdd301cde0a/resources). Obtain the simulator and robot assets separately under their terms.

On a configured machine with a systemd user session, run these steps in order. They recreate the reference policies, then train and evaluate the correction using the saved controller parameters. Run in a separate checkout to preserve the archived results. GPU physics can vary between runs.

```bash
bash scripts/trial.sh check
bash scripts/seed_runs.sh baseline 11 19 23
bash scripts/seed_runs.sh efficient 11 19 23
bash scripts/recovery.sh 401 409 419 421 431 433 439 443
python scripts/recovery_report.py
```

The environment and training infrastructure build on [legged_gym](https://github.com/leggedrobotics/legged_gym). The original notices remain in the source. The route search, foot-contact measurements, recovery experiment and browser replay are the focus of this study.
