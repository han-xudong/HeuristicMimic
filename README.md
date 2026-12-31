# HeuristicMimic

**Online motion tracking for the Unitree G1 in MuJoCo.** One controller follows a human motion reference at 50 Hz with 200 ms of preview. It uses no neural network, clip labels or precomputed commands.

![Simulated G1 and its synchronized blue reference move side by side, then overlap.](assets/teaser.gif)

[Quick start](#quick-start) · [Controller](src/controller.py#L163) · [Results](#results) · [MPC comparison](#original-mpc-comparison)

The silver G1 shows the simulated rollout. Blue shows the same instant in the reference. The overlay preserves horizontal drift.

## How it works

The [controller](src/controller.py#L163) uses recent observations and ten future reference frames to produce 29 joint targets. It updates feedback every tick and runs [iLQR-MPC](src/solver.cc) every one or two ticks.

The [contact model](src/mpc.hpp#L314) predicts how ground support changes horizontal momentum. The [objective](src/mpc.hpp#L564) weights the remaining error by vertical impulse. As support changes, [path feedback](src/controller.py#L311) uses projected center-of-mass error to correct drift.

## Results

**G1 completed all 40 LAFAN40 clips with a mean horizontal pelvis RMSE of 4.15 cm.** All 40 met the 20 cm threshold and 38 met the 10 cm threshold. One late command reduced the first run’s timed score to **39/40** at 20 cm.

| Evaluation | Completed | ≤20 cm | ≤10 cm | Timed ≤20 cm | Timed ≤10 cm | XY RMSE | Joint RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LAFAN40 | 40/40 | 40/40 | 38/40 | 39/40 | 37/40 | 4.15 cm | 4.10° |
| LAFAN40 repeat | 40/40 | 40/40 | 38/40 | 38/40 | 36/40 | 4.15 cm | 4.10° |
| External holdout | 27/40 | 26/40 | 20/40 | 26/40 | 20/40 | 14.87 cm | 9.51° |

Completion requires the full clip with pelvis height error ≤25 cm and error in the vertical component of the pelvis up vector ≤0.8. The distance thresholds apply to whole-clip world-frame pelvis XY RMSE. Timed scores also require every decision and the interval from each scheduled start to its command write to stay within 20 ms. Errors average per-clip RMSE over executed frames, including failures.

<details>
<summary>Timing across runs</summary>

Ten independent simulations ran on a Ryzen 9 9950X, one controller per simulation. Each LAFAN40 run contained 441,100 decisions. The GIF uses the first run.

| Run | Mean decision | Peak decision | Late decisions | Peak command latency | Late commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| LAFAN40 | 4.10 ms | 18.43 ms | 0 | 20.445 ms | 1 |
| LAFAN40 repeat | 4.17 ms | 28.06 ms | 1 | 35.075 ms | 3 |
| External holdout | 4.81 ms | 13.79 ms | 0 | 13.792 ms | 0 |

Two earlier runs with 14 workers scored 33/40 and 7/40 at 20 cm including deadlines. All four LAFAN40 runs produced identical trajectories. Scheduling affected deadlines, so these measurements provide no hard real-time guarantee.

</details>

<details>
<summary>External holdout and the effect of projected center-of-mass feedback</summary>

The previous and current controllers each ran once on the same 40 new trials. The timed 20 cm score rose from 24/40 to 26/40. One get-up improved and one run stopped missing its deadline. The timed 10 cm score stayed at 20/40. Only three of ten jumping clips finished.

| Motion | Timed ≤20 cm | Timed ≤10 cm | XY RMSE (cm) | Joint RMSE (°) |
| --- | ---: | ---: | ---: | ---: |
| Get-ups | 6 → 7 | 3 → 3 | 16.25 → 13.91 | 10.15 → 10.63 |
| Jumps | 3 → 3 | 3 → 3 | 14.19 → 14.94 | 10.90 → 11.95 |
| Fast runs | 9 → 10 | 9 → 9 | 5.75 → 5.81 | 7.29 → 7.31 |
| Boxing and martial arts | 6 → 6 | 5 → 5 | 22.54 → 22.36 | 7.68 → 7.65 |
| **All 40** | **24 → 26** | **20 → 20** | **14.68 → 14.25** | **9.01 → 9.39** |

The arrows compare the previous controller with the current one. Each group contains ten clips. These paired errors use only the frames both versions reached. The main table uses every frame the current controller reached.

The holdout includes 38 G1 retargetings of [AMASS](https://amass.is.tue.mpg.de/) from [fleaven](https://huggingface.co/datasets/fleaven/Retargeted_AMASS_for_robotics) and [any4hdmi](https://huggingface.co/datasets/elijahgalahad/any4hdmi-g1-amass), plus two karate trials from [G1 Moves](https://huggingface.co/datasets/exptech/g1-moves/tree/9ed267dcd6d1938e31eb4068dfead483b76f817c/karate). Some performers recur. The runner below covers LAFAN40. External tests used separately prepared motions.

</details>

## Original MPC comparison

On the earlier holdout, MPC with a centroidal terminal cost matched the original HeuristicMimic at **31/40** with lower tracking errors.

<details>
<summary>Historical benchmark on a different holdout</summary>

These runs predate pruning and the XY pass criterion. This repository contains the current controller only. Each controller ran once per clip with the same initial state, observation format, 200 ms preview and 20 ms budget on one CPU core.

| Set | Controller | Finished | On time | XY (cm) | Joints (°) | Mean / max (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LAFAN40 | Fixed-weight iLQR-MPC | 21/40 | 21/40 | 43.06 | 5.06 | 3.78 / 16.03 |
| LAFAN40 | MPC + centroidal cost | 19/40 | 19/40 | 7.44 | 5.12 | 3.75 / 8.99 |
| LAFAN40 | **HeuristicMimic** | **40/40** | **33/40** | 3.58 | 3.40 | 3.48 / 74.35 |
| Held-out | Fixed-weight iLQR-MPC | 28/40 | 28/40 | 25.14 | 5.01 | 3.73 / 9.22 |
| Held-out | MPC + centroidal cost | 31/40 | 31/40 | 7.61 | 5.22 | 3.76 / 8.64 |
| Held-out | **HeuristicMimic** | **31/40** | **31/40** | 11.01 | 6.40 | 3.32 / 10.33 |

- **Finished** counts clips within pelvis height and tilt limits. **On time** also requires zero missed deadlines. The original HeuristicMimic run missed 18 deadlines across seven clips.
- **Errors** average per-clip RMSE for pelvis XY and 29 joint angles over frames all three controllers reached. **Decision times** cover every executed step from observation to target write.

</details>

## Quick start

Use Linux, Python 3.11, `g++` with C++17 and Eigen 3.4 (`libeigen3-dev` on Ubuntu). The runner uses PyTorch on CPU to resample the raw CSV files before control starts.

```bash
python -m pip install -r requirements.txt huggingface_hub==0.35.3
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu

hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset \
    --revision ce1572906efe6157840e8474d5a0d7aa87481e74 --local-dir raw \
    --include 'g1/*.csv' 'robot_description/g1/*' README.md LICENSE
python scripts/run.py --clip sprint1_subject4 --pace
```

To reproduce the timed run on a compatible CPU, use one core per simulation and a new output directory. The OpenBLAS kernel setting matches the test machine. On CPUs without AVX-512, omit it. Timing and trajectories can vary across machines.

```bash
OPENBLAS_CORETYPE=SkylakeX python scripts/run.py --pace --pin --stagger --jobs 10 --record runs/lafan40
```

The [runner](scripts/run.py) reports both timed scores and exits with status 1 if any clip misses the timed 20 cm criterion. The saved traces contain the states, references and timestamps used for the error and timing tables.

Use `--data PATH` for a different download directory or an existing 50 Hz archive containing `motion.npz` and `robot/`.

## Credits and license

We used failure logs, ablations and replays to revise and retest the control code, following Jiayi Weng’s [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/#en). The [observations](src/observation.py) follow the [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) input layout.

[Apache 2.0](LICENSE) covers the code. The demo uses the [Unitree G1 model and retargeted motions](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) from Unitree Robotics and the [LAFAN1 motion dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) from Ubisoft La Forge ([CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)). The model and motion files are separate downloads.
