# Block Field world

The SRU project's Gazebo training-like world (`ISAACLAB_TRAIN.world` in
[sru-robot-deployment](https://github.com/leggedrobotics/sru-robot-deployment), `b2w_sim/b2w_sim_worlds`, MIT)
with its staircases lowered to the floor, because the Scout Mini cannot climb stairs. Platforms and ordinary
blocks are unchanged (`before_after.png`).

The edited mesh (37 MB) is not stored here. Make it once:

```bash
git clone https://github.com/leggedrobotics/sru-robot-deployment.git
export ISAACLAB_TRAIN_DAE=$PWD/sru-robot-deployment/b2w_sim/b2w_sim_worlds/models/ISAACLAB_TRAIN/meshes/ISAACLAB_TRAIN.dae
cd deployment/gazebo/worlds/block_field/tools
python3 heightmap.py          # writes heightmap_0.10.npy, used by the next step
python3 flatten_stairs.py ../models/ISAACLAB_TRAIN_NOSTAIRS/meshes/ISAACLAB_TRAIN_NOSTAIRS.dae
```

Needs numpy, scipy and matplotlib. The result is byte-identical to the mesh used in the paper
(MD5 `c8af38f8ea1f3d3a2f7ac8119cc0c616`).

Then start Gazebo with `world_file:=<absolute path>/ISAACLAB_TRAIN_NOSTAIRS.world`.
