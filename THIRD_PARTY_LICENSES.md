# Third-party components

| Path | Origin | License |
|---|---|---|
| `exts/navigation_template/` | Based on [sru-navigation-sim](https://github.com/leggedrobotics/sru-navigation-sim) (Fan Yang, Per Frivik, ETH Zurich) and the Isaac Lab extension template; Scout Mini tasks, terrains and MDP terms added | MIT (`LICENSE`) |
| `exts/navigation_template/navigation_template/assets/data/Policies/` | Pretrained depth and height-scan encoders from the SRU project | as distributed with sru-navigation-sim |
| `rsl_rl/` | [sru-navigation-learning](https://github.com/leggedrobotics/sru-navigation-learning) (ETH Zurich, NVIDIA, Fan Yang); memory baselines added in `rsl_rl/modules/actor_critic_sru.py` | BSD-3-Clause (`rsl_rl/LICENSE`) |
| `deployment/rl_nav_controller/` | [sru-robot-deployment](https://github.com/leggedrobotics/sru-robot-deployment) `rl_nav_controller` (Fan Yang, Per Frivik, ETH Zurich); adapted to the Scout Mini | MIT (`deployment/rl_nav_controller/LICENSE`) |
| `deployment/rl_nav_controller/deployment_policies/vae_encoder.onnx` | Depth encoder from sru-robot-deployment | MIT |
| `deployment/gazebo/urdf/`, `deployment/gazebo/launch/` | Derived from [scout_ros2](https://github.com/agilexrobotics/scout_ros2) `scout_description` (AgileX Robotics) | Apache-2.0 |
| `deployment/gazebo/worlds/husarion_office/` | Derived from [husarion_gz_worlds](https://github.com/husarion/husarion_gz_worlds) (Husarion) | Apache-2.0 |
| `deployment/gazebo/worlds/pal_small_office/` | Converted from [pal_gazebo_worlds](https://github.com/pal-robotics/pal_gazebo_worlds) `small_office.world` (PAL Robotics); original and license in `source/` | Apache-2.0 |
| `deployment/gazebo/worlds/block_field/` | Built from sru-robot-deployment's `ISAACLAB_TRAIN` world | MIT |
| `deployment/gazebo/worlds/warehouse/` | Uses the OpenRobotics Warehouse model from Gazebo Fuel (downloaded at run time) | see the model's Fuel page |

External tools used but not included: Isaac Sim / Isaac Lab, ROS 2 Jazzy, Gazebo Harmonic, Nav2, OpenVINS (GPL-3.0).
