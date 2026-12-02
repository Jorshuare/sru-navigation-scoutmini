# SRU Mapless Navigation for the AgileX Scout Mini

Code for the paper **"Mapless Indoor Navigation for a Skid-Steer Robot Using a Depth Camera and
Spatially-Enhanced Recurrent Memory"** (J. O. Ogunlade, J. Huai, G. Fu; UPINLBS 2026, to appear).

The repository adapts the [SRU navigation stack](https://michaelfyang.github.io/sru-project-website/)
(Yang et al., IJRR 2025), originally built for legged and wheeled-legged robots, to a four-wheel skid-steer robot,
the AgileX Scout Mini, with a single forward-facing depth camera. It contains:

- **Isaac Lab tasks** for the Scout Mini: robot model, 2-DOF velocity action `(v, ω)`, maze/pit/indoor-room
  terrains, rewards, and the indoor curriculum with route-constrained goal sampling.
- **The SRU training framework** (a copy of `sru-navigation-learning`'s `rsl_rl`) with the memory baselines used
  in the paper: plain LSTM, memory-free MLP and a sliding-window transformer.
- **Training, evaluation and export scripts** that reproduce the paper's policies.
- **ROS 2 / Gazebo Harmonic deployment**: the navigation controller, the corrected Scout Mini Gazebo model,
  the test worlds, the experiment scripts, the Nav2 map-based baseline and the OpenVINS visual-inertial
  odometry setup.
- **Pretrained policies** (ONNX) ready for the controller.

## Contents

```
exts/navigation_template/      Isaac Lab extension: tasks, robot asset, terrains, MDP terms
rsl_rl/                        SRU training framework (PPO, ActorCriticSRU) + memory baselines
scripts/
  rsl_rl/train.py, play.py     training and visualization
  eval_nav_policy.py           evaluation on fixed terrain layouts (success, crash, timeout, ...)
  export_policy.py             checkpoint -> ONNX for the ROS 2 controller, with a numerical check
  list_envs.py                 list the registered tasks
training/
  train_curriculum.sh          SRU-3.0 -> SRU-1.2 -> indoor stages 1-3 (SRU-Indoor)
  train_memory_baselines.sh    LSTM / memory-free / transformer / SRU from scratch
deployment/
  rl_nav_controller/           ROS 2 package: depth + odometry + goal -> velocity command (ONNX Runtime)
    deployment_policies/       vae_encoder.onnx, nav_policy.onnx (SRU-Indoor), SRU-1.2, SRU-3.0
  gazebo/                      Scout Mini Gazebo model (urdf/, launch/), worlds/, experiment scripts/
  nav2_baseline/               Nav2 map-based baseline (maps, parameters, run scripts)
  vio_openvins/                OpenVINS configuration for the simulated ZED 2 (stereo + IMU)
```

## Policies

| Name in the paper | Task (`Isaac-Nav-PPO-ScoutMini-<task>-v0`) | Iterations | Starts from | Shipped ONNX |
|---|---|---|---|---|
| SRU-3.0 | `V5SteerFix` | 0-2999 | scratch | `nav_policy_sru_3p0.onnx` |
| SRU-1.2 | `V5SteerFixLin12` (forward speed 1.2 m/s) | 3000-4498 | SRU-3.0 | `nav_policy_sru_1p2.onnx` |
| Indoor stage 1 | `V5SteerFixLin12IndoorPersistBack` | 4499-5247 | SRU-1.2 | |
| Indoor stage 2 | `V5SteerFixLin12IndoorEasyPersistBack` | 5248-5996 | stage 1 | |
| SRU-Indoor | `V5SteerFixLin12IndoorDetourPersistBack` | 5997-6745 | stage 2 | `nav_policy.onnx` |
| LSTM / memory-free / transformer | `V5SteerFixPlainLSTM` / `V5SteerFixMemoryFree` / `V5SteerFixTransformer` | 0-2999 | scratch | |
| SRU-3.0 with the TGS solver | `V5SteerFixTGS` | 0-2999 | scratch | |

The ONNX files are in `deployment/rl_nav_controller/deployment_policies/`. The PyTorch checkpoints
(`model_*.pt`, needed to resume training or to evaluate in Isaac Lab) are attached to the GitHub release.

## Installation (simulation and training)

Tested with Isaac Sim 4.5.0, Isaac Lab 2.1.1, Python 3.10, PyTorch 2.7, Ubuntu 22.04, one RTX 4090.

1. Install [Isaac Sim and Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
2. Replace Isaac Lab's `rsl_rl` with the SRU version in this repository, then install the extension:

```bash
git clone https://github.com/Jorshuare/sru-navigation-learning-scoutmini.git
cd sru-navigation-learning-scoutmini
python -m pip uninstall -y rsl-rl-lib rsl_rl     # Isaac Lab's pre-installed rsl_rl
python -m pip install -e rsl_rl
python -m pip install -e exts/navigation_template
python scripts/list_envs.py                       # should list Isaac-Nav-PPO-ScoutMini-* tasks
```

Use the Python of your Isaac Lab environment (`./isaaclab.sh -p` or the conda environment).

## Training

Run the commands from your Isaac Lab folder; logs go to `logs/rsl_rl/scout_mini_navigation_ppo/`.

```bash
# the whole chain, SRU-3.0 to SRU-Indoor (about 8 h for SRU-3.0, then about 2 h per stage, on one RTX 4090)
bash /path/to/repo/training/train_curriculum.sh
# a single run, e.g. SRU-3.0
python /path/to/repo/scripts/rsl_rl/train.py --task Isaac-Nav-PPO-ScoutMini-V5SteerFix-v0 \
    --seed 60 --num_envs 2048 --max_iterations 3000 --headless --logger tensorboard --run_name sru30
# memory baselines (three seeds each in the paper)
bash /path/to/repo/training/train_memory_baselines.sh lstm 60
```

## Evaluation

```bash
# watch a policy
python /path/to/repo/scripts/rsl_rl/play.py --task Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12IndoorDetourPersistBack-v0 \
    --num_envs 16 --load_run <run folder> --checkpoint model_6745.pt

# success / crash / timeout statistics on a fixed terrain layout
python /path/to/repo/scripts/eval_nav_policy.py --task Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12IndoorDetourPersistBack-v0 \
    --experiment_name scout_mini_navigation_ppo --load_run <run folder> --checkpoint model_6745.pt \
    --base_link_crash --terrain_seed 60 --terrain_override rooms_detour --result detour.txt
```

`--terrain_override` selects the test: `standard` (the training terrain mix), `trap` (dead-end benchmark),
`maze_d1` (hard maze), `rooms`, `rooms_easy` (nearby goals) or `rooms_detour` (goal behind a wall).
`--terrain_seed` picks the layout; the paper reports held-out layouts. The dead-end and maze tests also use
`--episode_s 120 --num_envs 192 --steps 1200`, and `maze_d1` uses `--min_goal_dist 15`.

## Export for deployment

```bash
python scripts/export_policy.py --checkpoint <run folder>/model_6745.pt --out exported/sru_indoor
```

The script checks the ONNX model against PyTorch over a 30-step sequence with the recurrent memory carried.

## Deployment in Gazebo (ROS 2 Jazzy, Gazebo Harmonic)

1. **Controller.** Copy or link `deployment/rl_nav_controller` into a colcon workspace (`~/sru_ws/src`) and build it
   (`colcon build --symlink-install`). It needs `onnxruntime`, `scipy` and `opencv-python`. It subscribes to the
   depth image, odometry and `/goal_pose`, and publishes the velocity command at 5 Hz, as in training.
2. **Robot model.** Clone [scout_ros2](https://github.com/agilexrobotics/scout_ros2) into the same workspace and
   copy `deployment/gazebo/urdf/*` into `scout_description/urdf/` and `deployment/gazebo/launch/*` into
   `scout_description/launch/`. These files correct the stock description (Scout 2.0 dimensions, a 20°
   pitched B2W camera) to the Scout Mini and the camera used in training (0.06 m forward and 0.257 m above
   `base_link`, level, 110° horizontal field of view).
3. **Worlds** (`deployment/gazebo/worlds/`):
   - `warehouse/`: uses the OpenRobotics warehouse model from Gazebo Fuel (downloaded on first start).
   - `husarion_office/`: needs [husarion_gz_worlds](https://github.com/husarion/husarion_gz_worlds); set
     `HUSARION_GZ_WORLDS` to the clone and add `$HUSARION_GZ_WORLDS/models` to `GZ_SIM_RESOURCE_PATH`.
     `make_office_doors12.py` and `make_office_navigation.py` rebuild the modified offices.
   - `pal_small_office/`: self-contained, converted from PAL Robotics' `small_office.world` (Apache-2.0).
   - `block_field/`: the SRU project's Gazebo block world with the stairs removed; see its README to build the mesh.
4. **Experiments.** `deployment/gazebo/scripts/` has the scripts behind the paper's Gazebo results:
   `run_warehouse_compare.sh` (24 trials per policy), `run_office_compare_D.sh`, `run_office_chain_D.sh`
   (detour goal with seven subgoals), `run_small_office_compare.sh`, and the visual-inertial odometry runs
   `run_warehouse_vio.sh` and `run_office12_vio_compare.sh`. `gz_session.sh` starts Gazebo, the controller and a
   depth viewer in one terminal; `send_goal.sh` sends a goal in world coordinates. We ran ROS 2 and OpenVINS inside
   Apptainer images; the scripts that use them read the image paths from `ROS_SANDBOX`, `OPENVINS_SANDBOX` and
   `NAV2_SANDBOX` (definitions in `deployment/*/container/`).
5. **Nav2 baseline.** `deployment/nav2_baseline/` holds the prior maps, the parameters and the run scripts.

## Results

From the paper (simulation, Isaac Lab, held-out terrain layouts unless noted):

| Test | Result |
|---|---|
| Held-out success, SRU-3.0 task | 90.5 % |
| Dead-end benchmark: SRU / transformer / LSTM / memory-free (3 seeds each) | 89.6 / 76.6 / 71.9 / 20.4 % |
| Indoor curriculum: nearby rooms, before -> after | 74.4 -> 89.6 % |
| Indoor curriculum: detour rooms, before -> after | 36.3 -> 57.1 % |
| Gazebo, simulator pose, SRU-1.2: Warehouse / Block Field / PAL Office | 24 / 24, 15 / 15, 9 / 9 trials |
| Gazebo Warehouse on visual-inertial odometry, SRU-Indoor | 6 / 6 goals, 67 m, 0.55 % drift |
| Gazebo Husarion office, SRU-Indoor | 9 / 12 trials; detour goal 3 / 3 with seven subgoals |

## Not included

- The active-perception (pan-tilt camera) work that continues this project.
- Real-robot field-test tools.
- The depth-encoder pretraining (the pretrained encoder `vae_pretrain_new.pth` from the SRU project is included).

## Citation

```bibtex
@inproceedings{ogunlade2026mapless,
  author    = {Ogunlade, Joshua Oluwaseun and Huai, Jianzhu and Fu, Guowei},
  title     = {Mapless Indoor Navigation for a Skid-Steer Robot Using a Depth Camera and Spatially-Enhanced Recurrent Memory},
  booktitle = {Proceedings of the International Conference on Ubiquitous Positioning, Indoor Navigation and Location-Based Services (UPINLBS)},
  year      = {2026},
  note      = {To appear}
}
```

Please also cite the SRU work this builds on:

```bibtex
@article{yang2025sru,
  author  = {Yang, Fan and Frivik, Per and Hoeller, David and Wang, Chen and Cadena, Cesar and Hutter, Marco},
  title   = {Spatially-enhanced recurrent memory for long-range mapless navigation via end-to-end reinforcement learning},
  journal = {The International Journal of Robotics Research},
  year    = {2025},
  doi     = {10.1177/02783649251401926}
}
```

## Acknowledgements and licenses

Built on [sru-navigation-sim](https://github.com/leggedrobotics/sru-navigation-sim) (MIT),
[sru-navigation-learning](https://github.com/leggedrobotics/sru-navigation-learning) (BSD-3-Clause; itself based on
[rsl_rl](https://github.com/leggedrobotics/rsl_rl)),
[sru-robot-deployment](https://github.com/leggedrobotics/sru-robot-deployment) (MIT),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause),
[scout_ros2](https://github.com/agilexrobotics/scout_ros2) (Apache-2.0),
[husarion_gz_worlds](https://github.com/husarion/husarion_gz_worlds) (Apache-2.0),
[pal_gazebo_worlds](https://github.com/pal-robotics/pal_gazebo_worlds) (Apache-2.0),
[OpenVINS](https://github.com/rpng/open_vins) (GPL-3.0, used as an external tool) and
[Nav2](https://github.com/ros-navigation/navigation2) (Apache-2.0, used as an external tool).

The code written for this project is under the MIT license (`LICENSE`). Folders that come from other projects keep
their own license: `rsl_rl/` (BSD-3-Clause, `rsl_rl/LICENSE`), `deployment/rl_nav_controller/` (MIT,
`deployment/rl_nav_controller/LICENSE`) and `deployment/gazebo/worlds/pal_small_office/source/` (Apache-2.0).
See `THIRD_PARTY_LICENSES.md`.
