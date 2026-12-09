# The world around the robot

Around the robot, humanoid-sim has a ground (a flat plane, a heightfield terrain, a surface given as a grid of heights, or a triangle-mesh terrain such as stairs), optional static boxes standing on it (a room's walls and furniture, such as Controls' hangar), optional moving and free objects (people, a tug, a cart, a crate to push), an optional [support](glossary.md#support) that holds the robot up, and external [disturbances](glossary.md#disturbance). The code is in `src/humanoid_sim/world/` and in the scene builders that use it: `robot_scene_cfg` for training (`src/humanoid_sim/train/scene.py`) and `SimCore` (`src/humanoid_sim/sim.py`) for replays and the real-time runtime.

| Feature | Training | Replay | Runtime (`serve`) |
|---|---|---|---|
| Flat ground | default; friction set by `ground_friction` | profile friction | profile friction |
| Heightfield terrain | `robot_scene_cfg(..., terrain=...)` | `SimCore(..., terrain=...)`, `replay --terrain FILE` | `serve --terrain FILE` |
| Mesh terrain (stairs, edged ramps; [Kamino](#triangle-mesh-terrain)) | `robot_scene_cfg(..., terrain=mesh_terrain_cfg(...))` | `SimCore(..., terrain=...)`, `replay --terrain FILE` | `serve --terrain FILE` |
| Static boxes (walls, furniture) | `robot_scene_cfg(..., scene=...)` | none | `--scene` and `--spawn` |
| A whole room in one USD file ([below](#a-room-in-one-usd-file)) | `robot_scene_cfg(..., room=Room.load(...))` | none | `--room` and `--spawn-at` |
| Moving and free objects | `robot_scene_cfg(..., objects=...)`, driven by `ObjectsDriver` | `SimCore(..., objects=...)` | `--objects` |
| Start pose | `robot_scene_cfg(..., pose=...)`: `"home"` (default) or `"standing"` | the capture's first measured drive positions | the profile's `poses.start` (V1 `standing`, G1 `home`) or `--pose`; `RESET` can pick either |
| Free base | always | none | `--support free` |
| Fixed base | none | `--base fixed` | none |
| Lab gantry (harness cable on the torso) | none | none | `--support suspended` (default) |
| Base orientation prescribed through base joints | none | `--base yaw` (default) or `--base orientation` | none |
| Gantry rope | `plant.gantry`, hung by your task | none | `SET_SUPPORT` command |
| Gantry crane (rope top moving in x, y; hoist in z) | `plant.gantry.mount(rig)` | none | `--gantry`, then `MOVE_GANTRY` |
| Force pushes on a body | `ForcePush` | none | `APPLY_DISTURBANCE` body wrench |
| Torque on a joint | `plant.core.external_torque` | none | `APPLY_DISTURBANCE` joint torque |

## Ground

The flat ground is a plane at z = 0 from `ground_cfg` (`src/humanoid_sim/physics/isaaclab.py`), with restitution 0 and the same static and dynamic friction. Its friction defaults to the profile's `model.ground_friction`, 1.0, which matches the floor of Controls' MuJoCo scene (`urdf/scene.xml`: friction 1, condim 3). Training can override it with `robot_scene_cfg(..., ground_friction=...)`; replays and the runtime always use the profile's value.

MJWarp gives a contact the larger friction coefficient of its two shapes. The ground and the robot both have one, and the higher wins. Training randomizes friction on the robot side (the `friction` parameter in [training.md](training.md#randomization) writes every robot shape), which only has an effect when the ground or terrain friction is 0. With ground friction 0 and no friction randomization, the robot shapes' own friction from the asset decides.

The robot touches the world through one convex hull per body and a thin box under each sole; the collision model is described in [robot-model.md](robot-model.md).

## Heightfield terrain

Isaac Lab's terrain generator builds the whole terrain as one triangle mesh and tags it for conversion to a heightfield only when every sub-terrain sets `convert_to_heightfield`, which the `Hf*` configs do by default; Newton then replaces the mesh by a heightfield at the terrain's horizontal resolution. `heightfield_terrain_cfg` (`src/humanoid_sim/world/terrain.py`) enforces this and raises a `ValueError` for any sub-terrain that is not an `Hf*` config with conversion on. Mesh sub-terrains (Isaac Lab's `Mesh*` configs, such as stairs with vertical risers) go through `mesh_terrain_cfg` instead ([Triangle-mesh terrain](#triangle-mesh-terrain)).

This module is the mechanism only. Which tiles a task trains on, how many, how hard, and any curriculum over them are the task's choice and live in humanoid-learning with its terrain generators; humanoid-sim fixes only what the physics can collide with. So `heightfield_terrain_cfg` has no stock tile mix and no default layout: the caller states the grid.

`heightfield_terrain_cfg(sub_terrains, *, size_m, rows, cols, border_m, curriculum, ...)` takes a dict of `Hf*` sub-terrain configs, whose `proportion` fields act as weights, and returns an Isaac Lab `TerrainImporterCfg`:

| Option | Default | Meaning |
|---|---|---|
| `size_m` | required | Side of one square tile (m) |
| `rows`, `cols` | required | Tile grid; with `curriculum`, rows are difficulty levels |
| `border_m` | required | Border around the grid (m) |
| `curriculum` | required | Difficulty grows with the row; without it each tile draws a random difficulty |
| `friction` | 1.0 | Static and dynamic friction of the terrain; 0 when robot friction is randomized |
| `horizontal_scale_m`, `vertical_scale_m` | 0.1, 0.005 | Heightfield grid spacing and height step (m) |
| `seed` | `None` | Seed of the terrain generator |

How envs land on tiles:

- With `curriculum`, each column holds one tile type, assigned by the `proportion` weights, and each row is a difficulty level: row `r` of `rows` draws its difficulty uniformly from `[r / rows, (r + 1) / rows)`. Without it, every tile draws its type by the weights and its difficulty uniformly from [0, 1].
- The importer is created with `max_init_terrain_level=0`, so every env starts on the first row. Envs are split over the columns in index order, `num_envs / cols` to a column.
- Every env on a tile has its origin at that tile's origin, so envs that share a tile spawn on the same spot. Robots in different envs never touch each other (each env is its own world in the solver), so sharing a tile only changes what a recording shows and how many different tiles the envs see. `examples/train_scene.py` gives each robot its own tile with `rows=1, cols=num_envs, size_m=2.5, curriculum=False`.
- The origin's height is the highest point of the heightfield within 1 m of the tile centre. The robot's default state puts it upright in its initial pose with its lowest sole corner 1 mm above that height ([training.md](training.md#the-initial-pose)), so on rough tiles the feet start above the surface and drop by at most the local height variation.

Moving envs between rows is Isaac Lab's terrain curriculum (`TerrainImporter.update_env_origins`), driven from your task.

```python
from isaaclab.terrains.height_field import HfPyramidSlopedTerrainCfg, HfWaveTerrainCfg

from humanoid_sim.train.scene import robot_scene_cfg
from humanoid_sim.world.terrain import heightfield_terrain_cfg

# Slopes and waves on a 10 by 20 grid of 8 m tiles, rows as difficulty levels, the terrain at zero friction
# because the robot's friction is randomized:
terrain = heightfield_terrain_cfg({
    "slopes": HfPyramidSlopedTerrainCfg(proportion=0.5, slope_range=(0.0, 0.1), platform_width=2.0),
    "waves": HfWaveTerrainCfg(proportion=0.5, amplitude_range=(0.0, 0.03), num_waves=4),
}, size_m=8.0, rows=10, cols=20, border_m=20.0, curriculum=True, friction=0.0)
cfg.scene = robot_scene_cfg(4096, usd, terrain=terrain)
```

`cfg` and `usd` are the env config and robot USD from [training.md](training.md#a-minimal-environment). When a terrain is given, the scene has no flat ground and `ground_friction` is ignored. Replays and the runtime take the same config ([below](#terrain-in-replays-and-the-runtime)).

### Terrain in replays and the runtime

Replays and the runtime host build the terrain the way training does, from the same config object: `SimCore(usd, ..., terrain=cfg)`, `RuntimeHost(..., terrain=cfg)`, with `cfg` what `heightfield_terrain_cfg` returned (or a `Terrain`, which also records the file it came from). Nothing about the surface is generated a second time or differently: the importer, the generator, the collision geometry and, on MJWarp's own contacts, the solid base are training's. A policy trained on a tile layout can therefore be checked on the same ground, through the full Controls stack, by passing the same tiles and seed. Generators and curricula stay with the task; this repo takes the finished config or a file.

The command line takes a file, `serve --terrain FILE` and `replay --terrain FILE` (`load_terrain` in `src/humanoid_sim/world/terrain_io.py`), of two kinds:

| File | Holds | Becomes |
|---|---|---|
| `.npz` of heights | `heights` `[n, n]` (m, the surface at the grid points) and `horizontal_scale_m` (the grid spacing). `write_heightfield_file` writes one. | One tile, `(n - 1) * horizontal_scale_m` on a side, centred at the world origin, flat at z = 0 for 4 m around it (the border), friction 1.0, heights to the millimetre. Make its edges meet z = 0, or the apron starts with a step. |
| `.json` of tiles | `size_m`, `rows`, `cols`, `border_m`, `curriculum`, and optionally `friction`, `horizontal_scale_m`, `vertical_scale_m`, `seed`, as for `heightfield_terrain_cfg`, and `tiles`: `{name: {"type": "HfRandomUniformTerrainCfg", ...fields}}` of Isaac Lab's heightfield sub-terrain configs (lists become tuples) | `heightfield_terrain_cfg` called with them. Set `seed` for the same ground every time (see below). |

A task whose generator is its own (humanoid-learning's) writes a heights file from it, or builds the config in Python.

Seeds. Isaac Lab's height-field functions (random bumps, stepping stones, discrete obstacles) draw their heights from NumPy's global random state, which the generator's `seed` does not set (it seeds the draws of tile types and difficulties). A `SimCore` therefore seeds NumPy's global generator with the config's `seed`, when it has one, before it builds the scene, so the same config is the same ground in every replay and runtime session. To get the very ground a training run saw, the training process has to seed NumPy the same way before it builds its scene (`np.random.seed(seed)`), or hand over a heights file.

Where the robot starts. Every env starts at its tile's origin, the highest point of the tile within 1 m of its centre, as in training; a replay's `base_height_m` is measured from that point, and `SimCore.env_origins` gives it. Replays and the runtime have one robot on the first tile (row 0, column 0), so a file with several tiles starts the robot on the first. The terrain is centred on the world origin, so the start is the world origin for a one-tile file and elsewhere for a grid; the truth is in that world frame. `SimCore.ground` and the host read the surface back from the scene (`Ground`, NumPy, a vertical ray through the generated triangles), so they stand a robot on the ground that is really there, whatever generated it.

The runtime starts the robot standing, as on flat ground, but on the terrain "standing height" is a function of where the feet are. `rest_base_height` puts the upright base at the height where every collision shape just clears the surface under it (a sole box on a grid of points 1 cm apart, a foot sphere by its bottom, a hull by its vertices) plus the 1 mm standing clearance, so no foot starts inside the ground and the other, on lower ground, starts above it. A suspended session adds its 0.3 m lift on top. Every named pose (`RESET`, a new session, `SET_SUPPORT` `free` letting the robot down where it hung) does the same at the robot's own x, y and heading.

What the runtime tells its clients. The descriptor's `terrain` is null on flat ground; else the file and its SHA-256, the layout the config states (`size_m`, `rows`, `cols`, `border_m`, `curriculum`, `horizontal_scale_m`, `vertical_scale_m`, `seed`, `tiles`, `friction`), `spawn_m` (x, y, z of the start, in the world frame) and `extent_m` (the mesh's x and y ranges). `serve --trajectory` copies the block into the recording's header, so a recording says which ground it was made on. Rendering sensors from such a recording, or from a live session, is refused: the render scene has the flat ground only.

Refused: a terrain with static boxes (they stand on the flat ground; stairs as boxes are below) and, in the runtime, with a gantry crane (placed in the room's frame).

### Which pipeline collides the robot

MJWarp steps the robot either with contacts from Newton's collision pipeline or with its own (`physics.mjwarp.contacts` in the profile: `newton`, the default, or `mujoco`). On a plane the two agree: a V1 holding its stance on a plane lasted 137.5 and 137.8 policy steps on average over 4,096 robots with the two.

On a heightfield MJWarp's own pipeline is wrong now and then. A rollout of 4,096 V1s under a half-trained walking policy, on the flat tiles of the training terrain, flagged about 5,400 spins or energy jumps per million policy steps: a sole box against a prism came back between 2 and 7.6 m deep, and the solver pushed that contact out in one step, so the robot spun at up to 54 rad/s and gained up to 20 kJ. A thicker sole box (20 mm), more GJK/EPA iterations (100) and multi-contact detection changed nothing. With Newton's pipeline the same rollouts on flat and rough tiles, and with the training's start states and pushes, flagged none in 3 million policy steps, and the episodes were as long as on a plane.

`tests/test_world.py::test_a_robot_falling_on_a_heightfield_gains_no_energy` tips each robot onto a bumpy tile with its drives off, a passive system, and checks that its centre-of-mass kinetic plus potential energy never exceeds its start and that no contact is deeper than 3 cm. With `contacts: mujoco` it fails on every robot, with terrain contacts 4 to 28 cm deep in different runs.

The two sections below apply to `contacts: mujoco` only.

### The heightfield's base

MuJoCo collides a shape with a heightfield cell by cell, each cell a prism from the surface down to the heightfield's base, and pushes a shape that has sunk into a prism out the nearest way. Newton exports a heightfield to MuJoCo with a base 0.1 mm below its lowest point, so over the lowest cells a prism is thinner than a landing foot sinks into it (soft contact), and the foot is pushed out downwards, through the terrain. The G1's feet, four 5 mm spheres each, fell 1 to 2 cm into a bumpy tile on landing and kept falling; the V1's sole plates sank about 3 cm.

`apply_heightfield_base` (`src/humanoid_sim/physics/isaaclab.py`, called by `RobotPlant`) therefore deepens every heightfield's base in the running MJWarp model to the profile's `physics.mjwarp.heightfield_base_m` (1.0 m), together with the heightfield's bounding box and radius. The surface is unchanged, and nothing lies under the terrain for the deeper base to touch. `tests/test_world.py::test_heightfield_terrain_carries_the_feet` drops each robot onto a bumpy tile and checks that its soles settle on top, within a few millimetres of soft contact. Kamino collides heightfields in Newton's own pipeline and is not affected.

### Heightfield collision overflow

When a fallen robot lies on a heightfield, MJWarp prints this, often many times in one step (four robots down in `examples/train_scene.py` print it thousands of times per simulated second):

```text
height field collision overflow, number of collisions >= 50 - please adjust resolution:
 decrease the number of hfield rows/cols or modify size of colliding geom
```

MJWarp tests each robot shape against the heightfield cells under it, collects up to 50 candidate contacts per shape and heightfield pair (MuJoCo's `mjMAXCONPAIR`) and keeps up to four of them. A large hull lying flat across many cells finds more than 50 candidates. The cells after the 50th are skipped for that pair in that step, so the part of the shape over them can sink into the terrain until the shape covers fewer cells. For a fallen robot that the task is about to reset this is harmless. A sole box (0.25 by 0.09 m) covers too few cells to reach the cap at the default grid, so robots standing on their soles do not cause the message. It is one reason to keep the heightfield grid coarse (`horizontal_scale_m`, 0.1 m by default): a finer grid puts more cells under every body. A task that needs a lying robot's contacts, such as getting up, needs a grid coarse enough that a lying torso stays under the cap.

The message is separate from MJWarp's `nconmax` and `njmax` overflow warnings, which mean the contact or constraint buffers of the step ran out (`physics` block of `profiles/ethrc_v1.yaml`).

## Triangle-mesh terrain

`mesh_terrain_cfg(sub_terrains, *, size_m, rows, cols, border_m, curriculum, friction)` (`src/humanoid_sim/world/terrain.py`) is `heightfield_terrain_cfg` for Isaac Lab's mesh sub-terrains (`isaaclab.terrains.trimesh`: `MeshPyramidStairsTerrainCfg`, `MeshInvertedPyramidStairsTerrainCfg`, `MeshBoxTerrainCfg`, `MeshGapTerrainCfg`, `MeshPitTerrainCfg`, `MeshRailsTerrainCfg` and the others). It returns the same `TerrainImporterCfg`, so `robot_scene_cfg`, `SimCore` and the runtime take it unchanged, and `load_terrain` reads mesh tiles from the `.json` tile spec (`{"type": "MeshPyramidStairsTerrainCfg", "step_height_range": [0.15, 0.15], "step_width": 0.4}`). Heightfield tiles may be mixed in; the terrain is then one collision mesh and none of it is converted. A terrain of heightfield tiles only is refused, use `heightfield_terrain_cfg`. The runtime descriptor's terrain `type` is `mesh` for such a terrain, and `Ground` reads the stage's triangles, so the start pose, `rest_base_height` and the origins work as on a heightfield (a pyramid's origin is the top of its platform).

The mesh collides because Newton's collision pipeline tests every robot shape against the triangles under it (`narrow_phase.py`: a triangle midphase, then GJK/MPR between the triangle and the box, sphere or convex hull). It was our own guard that kept meshes out of the training scene; the "meshes do not collide" in earlier versions of this page was about MJWarp's own pipeline (`contacts: mujoco`), which this page's heightfield section already rules out. What the pipeline's contacts do next depends on the solver:

| Ground | Kamino | MJWarp (`contacts: newton`) |
|---|---|---|
| Mesh stairs, the V1 | Works. Rests on the platform, on a lower ring and near an edge with its soles at the surface within 1 mm; landing from 0.3 m (2.4 m/s) on stairs does not go through | Falls through: on landing the soft contact lets the 5 mm sole boxes sink past the zero-thickness triangle, the contact normal flips and nothing pushes back (`xfail` in `tests/test_mesh_terrain.py`) |
| Mesh stairs, the G1 | Works (soles within 1 mm of the surface) | Works as far as tested: soles within 4 mm of the surface on the platform and on a ring |
| A flat, open mesh (a scan's floor) | Works (V1 rests on it) | MuJoCo refuses to compile it (`mesh volume is too small`) |
| The same stairs as static boxes on the flat ground | Works | Works (the soles sink up to 2 cm into a box for an instant on a 2.4 m/s landing, then rest on it) |

A triangle has no inside. Kamino's contacts are hard constraints that keep the penetration near zero, so the sole never gets far enough in for the normal to flip. MJWarp's are soft: a robot landing with a thin shape (the V1's sole is 5 mm) goes deeper than the shape's half thickness and is pushed the wrong way. A heightfield does not have this because MJWarp collides it as solid prisms down to its base. Shape margins on the terrain (`newton:contactMargin`, `physxCollision:restOffset`) changed nothing in the V1 case, and neither did `nconmax`, the integrator or the cone. So on MJWarp, build steps from static boxes (below), and use mesh terrain on Kamino.

Stairs as boxes. `StaticBoxes` ([Static boxes](#static-boxes)) collide on both solvers, so nested boxes standing on z = 0, one per step as Isaac Lab's pyramid stairs build them, make stairs on MJWarp too. The costs: every env starts at the world origin on the same stairs (boxes are not per tile), and no terrain curriculum.

Contacts. A robot on a mesh makes more contacts than on a plane (a V1 on stairs makes about 30 per world on the terrain, on top of its self-contacts). Kamino's capacity (`max_contacts_per_world`) is checked by the plant as before and stops rather than drop contacts; raise it if a task with stairs hits it.

Not tried: the hangar scan (832k triangles) as ground, a mesh terrain under thousands of envs on Kamino (speed and memory), Kamino with a terrain of many tiles of different shapes, and `contacts: mujoco`. A scanned room still enters as boxes; its mesh is only drawn.

The checks are in `tests/test_mesh_terrain.py` (construction runs on any machine with Isaac Lab; the physics runs on CUDA): a V1 and a G1 hold the home pose on the stairs on each solver, and a V1 lands on them.

## Static boxes

A room enters the scene as static boxes fitted to its walls and furniture. They stand on the flat ground, which stays the walking surface. A scan's triangle mesh is not collided here (see [Triangle-mesh terrain](#triangle-mesh-terrain) for what mesh collision does and does not do), but boxes collide like any convex shape, on both solvers. The code is in `src/humanoid_sim/world/boxes.py`.

Controls' hangar is such a room. Its MuJoCo simulation stands the robot among 470 boxes fitted to a scan of the ETHRC hangar: 82 wall slabs and one or a few blocks per piece of furniture, all turned by the same 1.75° about the vertical. The boxes are in Controls' `ros2_ws/src/sim/ethrc_sim/environments/hangar/hangar_proxy.npz` (a git-lfs file: run `git lfs pull` in the Controls checkout), and its spawn point, `HANGAR_SPAWN` in `ethrc_sim/environments.py`, is (-4.42, 3.48) m, open floor 1.35 m from the nearest box. humanoid-sim does not copy the file: you pass its path.

### The file

An `.npz` in metres and radians, z up, with the floor at z = 0:

| Array | Shape | Meaning |
|---|---|---|
| `center` | `[N, 3]` | Box centres in the file's frame |
| `half` | `[N, 3]` | Half extents along the box's own axes |
| `yaw` | scalar or `[N]` | Rotation of each box about the vertical through its centre: one value for every box, or one per box |
| `rgb` | `[N, 3]`, optional | Colour in [0, 1], for drawing |
| `wall` | `[N]` bool, optional | Which boxes are walls; they are drawn light grey, and the RTX lidar keeps seeing them over a scan mesh ([rtx-sensors.md](rtx-sensors.md#what-each-sensor-sees-of-a-scanned-room)) |

Other arrays are ignored, such as Controls' `floor_corners`, the outline of its scan's floor. `StaticBoxes.load(path, spawn_m)` reads a file and refuses a git-lfs pointer, a box without a positive half extent in every axis, mismatched shapes or non-finite values.

### Placement

`spawn_m` is the point of the file's frame, (x, y) in metres, that goes to the world origin, where the robot starts. Every box is moved by `-spawn_m` and keeps its yaw about its own centre. This is how Controls' MuJoCo scene places the hangar (`add_environment` in `ethrc_sim/environments.py` at 44353e2b), so with the same spawn point a box is at the same world coordinates in both simulators. `tests/test_static_boxes.py` checks this corner by corner, against MuJoCo's own kinematics on boxes added as Controls adds them, both for the file as loaded and for the shapes the solver ends up with.

The truth (base pose, body poses) is in the world frame. A point of the file's frame is the world point plus `spawn_m`, which is how a client maps the truth onto a map drawn in the file's frame.

### In a scene

The boxes become USD `Cube` prims with the physics collision API, under `/World/StaticBoxes`, each with the ground's friction and no restitution, and with the box's colour as its display colour. They are outside the environment namespace, so the solver has one set of static shapes that every environment's world collides with at the same world coordinates. For that reason a scene with boxes starts every environment's robot at the world origin: each environment is its own solver world, so robots at one spot never touch each other.

| Front end | How |
|---|---|
| Training | `robot_scene_cfg(n, usd, scene=StaticBoxes.load(path, spawn_m))`. `env_spacing` becomes 0 and may not be set to anything else, and a `terrain` is refused: the boxes stand on the flat ground. Pass `ground_friction=0` as usual when friction is randomized on the robot; the boxes take the same value. |
| `SimCore` | `SimCore(usd, ..., scene=StaticBoxes.load(path, spawn_m))` |
| Runtime | `humanoid-sim serve ... --scene PATH --spawn X Y`. A spawn point inside a box is refused. The descriptor's `scene` names the file, its SHA-256, the number of boxes, the spawn point and the spawn's clearance (see [runtime.md](runtime.md#descriptor)). |
| Benchmarks | `humanoid-sim bench ... --scene PATH --spawn X Y`, for each workload |

A robot standing at the spawn point of the hangar:

```bash
python examples/scene_stand.py --scene <controls>/ros2_ws/src/sim/ethrc_sim/environments/hangar/hangar_proxy.npz \
  --spawn -4.42 3.48 --seconds 10 --device cuda:0 --rrd outputs/hangar_v1.rrd
```

![The V1 standing at the hangar's spawn point among its boxes](images/world-hangar.png)

`SceneRecorder` draws the boxes as one mesh at `/world/scene/boxes` and sizes the ground square to reach 2 m beyond them. `view-runtime` draws a host's boxes too, when the descriptor's file is readable where the viewer runs and has the same digest. For a scanned room, the viewers can draw the scan instead (next section).

### The scan, for viewers

A scanned room can come with its look: the photo-textured mesh of the scan and a flat textured floor. They are drawn in Rerun, never collided: the robot collides with the boxes. The code is in `src/humanoid_sim/world/scan.py`.

Controls' hangar has these next to its boxes, in the same folder and also in git-lfs: `hangar_visual.obj` (832k triangles, every corner with its own texture coordinate, the scan's own floor cut out), its texture `hangar_visual.png` (7740 by 7740 pixels, the light baked in) and `hangar_floor.png`, the floor seen from above. As with the boxes, humanoid-sim does not copy them: `ScanFiles.of(mesh, texture, floor_texture)` names them and records their SHA-256 digests, and `StaticBoxes.load(path, spawn_m, scan=...)` attaches them to the scene.

They are drawn as Controls' MuJoCo `hangar_scan` environment draws them (`ethrc_sim/environments.py` at 44353e2b):

- The mesh moves by `-spawn_m`, like the boxes, without rotation or scale.
- Its texture sits on it as MuJoCo puts it: MuJoCo flips an OBJ's v coordinate (the OBJ's origin is the image's bottom left) and keeps the image's first row at v = 0, so each corner shows the texel at (u, 1 - v) from the image's top left, which is how Rerun reads a texture coordinate.
- The floor is a quad over the boxes file's `floor_corners`, 1 mm above the ground the boxes stand on, its texture's corners (0, 0), (1, 0), (1, 1) and (0, 1) on the four corners in order.
- The ground plane is not drawn, the sky is a neutral grey, and the scan is not lit: its texture holds the light. Controls gives every OBJ normal +z and tints the texture to 70 % for MuJoCo's lights to the same end; Rerun draws a mesh without normals unlit, so neither is needed.

`tests/test_scan.py` builds a scan and its floor into a MuJoCo world as Controls does and checks every face corner's position and the texel it shows against what humanoid-sim logs.

![The V1 at the hangar's spawn point, in the photo-textured scan](images/world-hangar-scan.png)

The scan comes at two levels of detail:

| Detail | Scan | Floor texture | Hangar, in a recording | For |
|---|---|---|---|---|
| `full` | every triangle with its texture coordinates, and the whole texture | 1691 by 1065 | 150 MB | recordings to a file |
| `live` | vertices merged on a 0.15 m grid (93k vertices, 164k triangles), each coloured with the texture averaged over the face corners merged into it | at most 512 across | 3 MB | viewers that stream |

The texture packs every triangle on its own patch, so a decimated mesh cannot keep texture coordinates; the live detail carries the texture as vertex colours instead. Building either takes about 3 s, most of it reading the OBJ. The boxes alone add about 0.1 MB.

| Where | How |
|---|---|
| `SceneRecorder(env, usd, ..., scene=boxes)` | Draws the scene's scan with its floor in place of the ground (`draw="boxes"` keeps the boxes), at `detail` (`full` into a file, `live` when streaming, unless given), and gives the recording a default layout against the neutral sky. Entities `/world/scene/scan` and `/world/scene/floor`. |
| `serve --scene ... --scan-mesh OBJ --scan-texture PNG --scan-floor-texture PNG` | The descriptor names the files and their digests, for viewers |
| `view-runtime --draw scan\|boxes --detail full\|live` | Draws the host's scan when its files are readable here with the same digests |
| `examples/scene_stand.py --scan-mesh ... --draw ... --detail ...` | A robot standing in the scan |

```bash
H=<controls>/ros2_ws/src/sim/ethrc_sim/environments/hangar
python examples/scene_stand.py --scene $H/hangar_proxy.npz --spawn -4.42 3.48 --scan-mesh $H/hangar_visual.obj \
  --scan-texture $H/hangar_visual.png --scan-floor-texture $H/hangar_floor.png --seconds 6 --device cuda:0 \
  --rrd outputs/hangar_v1_scan.rrd
```

### The splat, for cameras

Controls' hangar also has a Gaussian splat of the room, `hangar_splat.ply` (4.5 million Gaussians, a standard 3D Gaussian Splatting PLY). `humanoid-sim splat-usd` writes it as an OpenUSD `ParticleField3DGaussianSplat`, which Isaac Sim's RTX cameras render ([rtx-sensors.md](rtx-sensors.md)) and Newton's Warp renderer reads too. It is placed like the boxes and the scan: moved by `-spawn`, without rotation or scale. The code is in `src/humanoid_sim/world/splat.py`; its docstring gives the PLY's conventions and how each is converted.

```bash
humanoid-sim splat-usd $H/hangar_splat.ply outputs/rtx/hangar_splat.usdc --spawn -4.42 3.48 --half
```

`--crop BOXES.json` keeps only the Gaussians whose centres lie in one of the listed boxes (the PLY's frame, `{"center", "half", "yaw"}` as below), for a scene that uses one corner of the room, such as a work table and what a robot facing it sees; it applies before `--parts`. `--parts PARTS.json` cuts parts that move out of the room, each into a prim of its own (`/Splat/<part>/Gaussians` under an Xform), and leaves out Gaussians in `drop` boxes. The file maps part names to boxes in the PLY's frame, `{"center": [x, y, z], "half": [x, y, z], "yaw": rad}`; a Gaussian in several boxes goes to the first part. The render runtime moves parts named `bridge`, `trolley` and `hook` with the [gantry crane](#gantry-crane).

`--half` stores the colour coefficients at half precision (the hangar's file is then 632 MB, written in about 10 s); `--sh-degree` drops the higher spherical-harmonic degrees, which shade by viewing direction. Physics never sees the splat. `tests/test_splat.py` writes a PLY from known Gaussians and reads the USD back through the schema and through Newton.

### What the boxes cost

Measured on one L40S with the hangar's 470 boxes and every robot at the spawn point, holding the home pose at the baseline gains:

- Contacts. A robot clear of the boxes has none with them: a standing V1 had 16 contacts per world and a G1 lying on the floor 8, with and without the hangar, and no step overflowed `nconmax` or `njmax`. A robot that leans on or lies across boxes adds its contacts with them to the same pool (`nconmax` in the profile's `physics` block, an average per world shared by all worlds).
- Broadphase. MJWarp's all-pairs broadphase tests every robot shape against every box in every world: per world, the V1's 290 candidate pairs become 12,040 and the G1's 36 become 16,956.
- Physics time per step (the scene write, the solver step with collision detection, the scene update):

| Robots | Without boxes | With the hangar |
|---|---|---|
| 1 V1 | 0.43 ms | 0.43 ms |
| 4,096 V1 | 1.49 ms | 1.86 ms |
| 16,384 V1 | 5.58 ms | 7.01 ms |
| 4,096 G1, lying on the floor | 1.90 ms | 2.69 ms |

- The runtime host (`humanoid-sim bench --runtime`, one free V1): 1.37 ms per step without boxes and 1.36 ms with the hangar, 2.9 times faster than real time either way.

The hangar costs nothing in the runtime, and in training about a quarter more physics time per step for the V1 (two fifths for the G1, which has more shapes). With the plant's work around the physics, the whole step of 16,384 V1s grows from 7.5 to 8.9 ms.

## Collision from the scan (convex pieces)

A room can collide as convex pieces fitted to its scan instead of as its boxes. The boxes enclose the furniture by up to tens of centimetres and leave out what has no box (the gantry's posts); the pieces follow the scan. Convex shapes collide on both solvers, as boxes and the robot's own hulls do, where the scan's triangles would not ([Triangle-mesh terrain](#triangle-mesh-terrain)). The pieces stand on the flat ground, which stays the walking surface, as the boxes do. The code is in `src/humanoid_sim/world/hulls.py`.

### The file

An `.npz` in metres, z up, the floor at z = 0, in the scan's frame:

| Array | Shape | Meaning |
|---|---|---|
| `points` | `[P, 3]` | Every piece's points, piece after piece; a piece is the convex hull of its points |
| `counts` | `[N]` | Points per piece, at least 4 |
| `rgb` | `[N, 3]`, optional | Colour in [0, 1], for drawing |

`StaticHulls.load(path, spawn_m)` places the pieces as `StaticBoxes.load` places boxes (moved by `-spawn_m`) and refuses a git-lfs pointer, mismatched shapes, non-finite values and a piece thinner than 1 cm (`MIN_THICKNESS_M`: MuJoCo refuses to compile a sheet). In a scene each piece is a USD `Mesh` with the collision API and the `convexHull` approximation under `/World/StaticHulls`, outside the env namespace, so every env's world collides with one set of pieces and every env's robot starts at the spawn point.

### In a scene

The pieces come with the room's boxes or alone. With both, the pieces collide and the boxes stay on the stage without the collision API, for the lidar's walls ([rtx-sensors.md](rtx-sensors.md#what-each-sensor-sees-of-a-scanned-room)) and for drawing; the two must have the same spawn point. The pieces are hidden from every camera and lidar ray: the sensors see the splat and the scan.

| Front end | How |
|---|---|
| Training | `robot_scene_cfg(n, usd, scene=boxes, collision=StaticHulls.load(path, spawn_m))`, the same rules as boxes (no terrain, `env_spacing` 0) |
| `SimCore` | `SimCore(usd, ..., scene=boxes, collision=hulls)` |
| Runtime | `humanoid-sim serve ... --scene BOXES --collision PIECES --spawn X Y`. A spawn point inside a piece's footprint is refused. The descriptor's `collision` names the file, its SHA-256, the number of pieces, the spawn point and its clearance. |
| Benchmarks | `humanoid-sim bench ... --scene BOXES --collision PIECES --spawn X Y` |
| RTX sensors | `SessionCfg(scene=..., collision=...)` |

### Fitting the pieces to a scan

`spikes/hangar_collision/decompose.py` builds a pieces file from a scan OBJ:

1. It drops what lies entirely below 15 cm (`--low-m`): the floor's reconstruction noise and objects a foot steps over. Thickened into pieces they become slabs a foot catches on, which is why Controls replaced its first convex hulls of the hangar with boxes. It also drops what lies above 2.5 m and what is in the crop boxes of `examples/hangar_crane_parts.json`: the crane's moving parts, and the robot the scan caught hanging in the gantry (its `drop` box, taken down to the floor).
2. It samples the triangles into a 5 cm voxel grid, thickens it by one voxel and fills enclosed holes (the scan's walls have no thickness), and extends every column that crosses 15 cm straight down to the floor, so walls and furniture legs stand on it without leaving a slab around them.
3. It cuts the solid into square tiles, decomposes each tile's connected solids with [CoACD](https://github.com/SarahWeiii/CoACD), and drops any piece thinner than 1 cm or whose top is below 20 cm.
4. It reports the same figures for the room's boxes.

```bash
uv run --with coacd --with trimesh --with scipy --with scikit-image python spikes/hangar_collision/decompose.py   $H/hangar_visual.obj $H/hangar_proxy.npz --drop examples/hangar_crane_parts.json --min-voxels 64 --tile-m 6   --threshold 0.4 --max-hull-vertices 32 --out hangar_hulls.npz
```

For Controls' hangar, against its 470 boxes (scan content above 15 cm):

| | Pieces | Thinnest | Scan within 3 cm of a shape | Shape surface over 30 cm from the scan | Shapes under 15 cm on open floor |
|---|---|---|---|---|---|
| The boxes | 469 | 10 cm | 81.2 % | 52 % | 0 |
| CoACD 0.5, 6 m tiles | 195 | 5 cm | 99.8 % | 28 % | 0 |
| CoACD 0.4, 6 m tiles | 269 | 5 cm | 99.8 % | 23 % | 0 |

The first figure is coverage (how much of the scan a robot would collide with), the second the phantom (collision with nothing scanned near it); both are measured on 200k scan vertices and on points sampled over the shapes above 15 cm. The one-voxel thickening puts every piece about 5 cm proud of the scan. `spikes/hangar_collision/low_pieces.py` lists a file's shapes whose top is under 15 cm and those on open floor (outside every box), and `spikes/hangar_collision/view.py` writes a Rerun recording of the scan, the pieces (the low ones in red) and the boxes. Before the 15 cm rule, a fit of 235 pieces had 43 slabs 14 cm high on 12 m² of open floor, made from scan bumps a few centimetres high.

The cost is that nothing under 15 cm collides, as with the boxes, and an object that rests on the floor with a gap under it (a table) is collided from its top down to the floor only where it crosses 15 cm. The 269-piece fit is 1.6 m from `HANGAR_SPAWN`, (-4.42, 3.48), and 0.36 m from Controls' spawn point under the gantry, (-7.24, -2.85).

### What the pieces cost

Physics step time on one L4 (MJWarp, `spikes/hangar_collision/step_time.py`: every V1 at `HANGAR_SPAWN` holding its home pose, the boxes on the stage in every case with them). The 235, 600 and 2632 pieces are fits made before the 15 cm rule; the 269-piece fit was measured on another L4, with the no-room and boxes cases again, in brackets:

| Robots | No room | The 470 boxes | 269 pieces (15 cm rule) | 235 pieces | 600 pieces | 2632 pieces |
|---|---|---|---|---|---|---|
| 1 V1, runtime host's whole step | 2.53 ms | 2.61 ms | | 2.62 ms | | 2.64 ms |
| 1024 V1 | 7.98 ms (8.00) | 11.68 ms (11.70) | (9.95 ms) | 9.80 ms | 12.40 ms | out of GPU memory |

The broadphase tests every robot shape against every static shape in every world, so the cost grows with the pieces times the envs: 235 pieces cost less than the 470 boxes, 600 about as much, and 2632 do not fit an L4's 24 GB at 1024 envs. At 4096 envs the L4 runs out of memory with the boxes as well (the boxes' figures at 4096 and 16384 envs above are an L40S's). A room's fit for training should stay in the low hundreds of pieces; the runtime's single robot does not notice the count.

### Solver support

`tests/test_mesh_terrain.py` stands the V1 (and the G1 on MJWarp) on the same pyramid of stairs as convex pieces, on the platform, on a lower ring and at the platform's edge, and lands the V1 on it from 0.3 m. On an L4 every piece case passed on MJWarp and on Kamino, as the boxes cases do; the triangle-mesh cases on MJWarp are the expected failures.

## A room in one USD file

A room's parts can come as one USD file instead of separate files and options: its boxes, its convex pieces, its scan, its splat, its lights, its gantry crane and the named points the robot can start at, each with the heading and the pose it starts in. The code is in `src/humanoid_sim/world/room.py`.

### The file

The file (schema `humanoid-sim-room/v1`, written as `.usda`) is in the room's own frame, the scan's, in metres, z up, the floor at z = 0. Its default prim is `/Room`:

| Prim | What it holds |
|---|---|
| `/Room/Boxes/box_NNNN` | The static boxes as `Cube` prims, as a scene writes them; `humanoid:wall` on each when the boxes say which are walls, `humanoid:floorCorners` (the scan floor's outline) on `/Room/Boxes` |
| `/Room/Hulls/hull_NNNN` | The convex pieces as `Mesh` prims with the `convexHull` approximation |
| `/Room/Scan` | The scan's mesh, texture and floor texture as asset attributes (`humanoid:mesh`, `humanoid:texture`, `humanoid:floorTexture`), their SHA-256 digests in its custom data |
| `/Room/Splat` | The splat file as a payload, its digest in its custom data |
| `/Room/Lights`, `/Room/Sun` | The [lighting](rtx-sensors.md#lights) as UsdLux prims, fixtures in the room's frame; the dome and ambient settings as attributes of `/Room/Lights` |
| `/Room/Gantry` | The [gantry crane](#gantry-crane), one `humanoid:gantry:<field>` attribute per `GantryRig` field, in the room's frame |
| `/Room/Spawns/<name>` | A spawn point: an Xform with a translation in x and y and a turn about z (its yaw), and `humanoid:pose`, `home` or `standing`; `humanoid:defaultSpawn` on `/Room` names the one used when none is asked for |

Every part but the spawn points is optional. The colliding set carries the collision API: the pieces when the room has them, else the boxes, as in a scene ([Collision from the scan](#in-a-scene-1)). Paths to other files are relative to the room file. The splat is a payload, so reading the room never reads the splat's Gaussians.

### Placement and pose

`Room.load(path, spawn=None, *, files=True)` loads the room at the spawn point `spawn` (default: the room's default). The boxes, pieces and crane are placed as the separate files are: the spawn point goes to the world origin and everything moves by its `-spawn`, with no rotation. The robot starts at the origin turned to the spawn point's yaw. A spawn point inside a box or piece is refused, in every front end. Its pose is the session's start pose unless one is asked for: `--pose` (or `robot_scene_cfg(pose=...)`) wins over the spawn point's, which wins over the profile's `poses.start`.

`Room.load` also refuses a file that is not a room, a room that is not in metres with z up, an unknown spawn point, and, with `files`, a scan or splat file whose digest is not the one the room records. Without `files` the scan's and splat's files are neither read nor checked; the physics front ends (`serve`, `bench`, training) load a room this way, and the front ends that read those files (the RTX sensors, the viewers) check them.

### Writing one

`humanoid-sim room-usd OUT.usda` writes a room from its separate files, all in the room's frame: `--boxes`, `--collision`, `--scan-mesh`, `--scan-texture`, `--scan-floor-texture`, `--splat` (written by `splat-usd` without `--spawn`: a splat placed with a spawn point is refused), `--lights`, `--gantry`, one `--spawn-point NAME X Y YAW POSE` per spawn point (m and rad), and `--default-spawn` (default: the first). It reads the room back at every spawn point and prints its description. `write_room` does the same in code.

For Controls' hangar, with its spawn point on open floor (`HANGAR_SPAWN`) and the one under the gantry:

```bash
H=<controls>/ros2_ws/src/sim/ethrc_sim/environments/hangar
humanoid-sim splat-usd $H/hangar_splat.ply outputs/rooms/hangar_splat.usdc --half --parts examples/hangar_crane_parts.json
humanoid-sim room-usd outputs/rooms/hangar.usda --boxes $H/hangar_proxy.npz --collision hangar_hulls.npz \
  --scan-mesh $H/hangar_visual.obj --scan-texture $H/hangar_visual.png --scan-floor-texture $H/hangar_floor.png \
  --splat outputs/rooms/hangar_splat.usdc --gantry examples/hangar_gantry.json \
  --spawn-point open_floor -4.42 3.48 0 standing --spawn-point under_gantry -7.24 -2.85 0 standing
```

`hangar_hulls.npz` is a fit of `spikes/hangar_collision/decompose.py` ([Fitting the pieces to a scan](#fitting-the-pieces-to-a-scan)); without `--collision` the boxes collide. The room refers to Controls' files where they are: humanoid-sim does not copy them.

### In the front ends

| Front end | How |
|---|---|
| Training | `robot_scene_cfg(n, usd, room=Room.load(path, spawn, files=False))`, in place of `scene` and `collision`: the same rules (no terrain, `env_spacing` 0), every env's robot at the spawn point turned to its yaw (`init_state.rot`) |
| `SimCore` | `SimCore(usd, ..., scene=room.boxes, collision=room.hulls)`; the caller writes the base's yaw |
| Runtime | `humanoid-sim serve ... --room PATH [--spawn-at NAME]`, in place of `--scene`, `--collision`, `--spawn`, `--scan-*` and `--gantry`. The descriptor's `room` names the file, its digest, the spawn point and the room's files ([runtime.md](runtime.md#descriptor)); `scene`, `collision` and `gantry` are filled as with the separate options. Sessions and `RESET` to a named pose start at the spawn point's yaw |
| Benchmarks | `humanoid-sim bench ... --room PATH [--spawn-at NAME]` |
| RTX sensors | `SessionCfg(room=path, spawn=name)`, in place of `scene`, `collision`, `spawn_m`, `scan_mesh`, `splat` and `lights`; `render-runtime` and `render-trajectory` take the host's room ([rtx-sensors.md](rtx-sensors.md#on-a-running-runtime-render-runtime)) |
| Viewers | `view-runtime` draws the host's boxes and scan from the descriptor's `scene`, as without a room |
| `examples/scene_stand.py` | `--room PATH [--spawn-at NAME]` |

## Moving and free objects

Two kinds of primitive body (box, capsule or cylinder) join the scene besides the static boxes. A moving object is kinematic: it follows a path you give, the solver treats it as immovable, so it pushes the robot and nothing pushes it back. People, a tug and a cart are moving objects. A free object is a dynamic rigid body with a mass and a friction that the robot can push. Both collide with the robot and the ground, and they are USD prims on the stage, so the RTX cameras and lidars see them where the physics has them ([rtx-sensors.md](rtx-sensors.md)). There are none by default. The code is in `src/humanoid_sim/world/objects.py`.

This is the mechanism only. Which objects a task spawns, along which paths, and any sweep over them live in humanoid-learning; the knobs are the per-env `phase_ns` and `offset_m` of the driver.

### The specs

```python
from humanoid_sim.world.objects import FreeObject, MovingObject, ObjectPath, WorldObjects

person = MovingObject(
    "person", "capsule", (0.2, 1.3), friction=0.8, rgb=(0.2, 0.4, 0.8),   # (radius, straight height)
    path=ObjectPath.of([0, 4, 8], [[3, -2, 0.85], [3, 2, 0.85], [3, -2, 0.85]], [1.57, -1.57, 1.57],
                       interpolation="spline", loop=True))
crate = FreeObject("crate", "box", (0.4, 0.4, 0.4), mass_kg=6.0, friction=0.6, position_m=(1.2, 0.0, 0.2))
objects = WorldObjects(moving=(person,), free=(crate,))
```

| Shape | `size_m` |
|---|---|
| `box` | full extents `(x, y, z)` |
| `capsule` | `(radius, height)` along z, the height being the straight part |
| `cylinder` | `(radius, height)` along z |
| `mesh` (free objects only) | full extents `(x, y, z)`; `usd` names the object's file |

A `mesh` object has its own shape: a USD file with a textured mesh for the cameras and convex pieces for the solver, the centre of mass and the inertia authored for 1 kg and scaled to `mass_kg` when it is spawned. `write_mesh_object` in `src/humanoid_sim/world/mesh_object.py` writes one; `real2sim/object_usd.py` does it for an object fitted to a capture. Its origin is the middle of its extents, so `position_m` is its centre, as for the other shapes. In an objects file: `{"name": "mug", "shape": "mesh", "size": [0.087, 0.087, 0.095], "usd": "mug.usdc", ...}`, the path relative to the objects file.

Positions are the body's centre, `yaw` turns it about the vertical, both in the env's frame: the world frame shifted by the env's origin (`scene.env_origins`; the world origin in a scene with static boxes). `friction` is the contact friction, static and dynamic. The solver takes the larger of the two shapes' friction in a contact, so an object with friction 1.0 overrides a robot whose friction is randomized below 1.0; give an object the friction it should have.

`ObjectPath.of(times_s, positions_m, yaw_rad, interpolation=, loop=)` takes waypoint times in seconds (rounded to integer nanoseconds), centre positions `[K, 3]` and yaws `[K]`:

- `interpolation="linear"` moves at constant velocity between waypoints. `"spline"` is a cubic Hermite curve through them with Catmull-Rom tangents, so the velocity is continuous; the end tangents of a one-shot path continue the end segments' slope.
- A one-shot path holds its first pose before its first waypoint's time and its last pose after its last one. `loop=True` repeats with the path's duration as period; the path must end where it starts (the same position, and the same yaw up to whole turns), which a loop checks at construction.
- The path's clock is whatever you pass to `ObjectsDriver.update`: the plant's `t_ns`, or a per-env episode clock. The first waypoint's time is the path's start.

`WorldObjects.load(path)` reads the same from JSON, which is what `--objects` takes:

```json
{"moving": [{"name": "person", "shape": "capsule", "size": [0.2, 1.3], "friction": 0.8, "rgb": [0.2, 0.4, 0.8],
             "path": {"times_s": [0, 4, 8], "positions_m": [[3, -2, 0.85], [3, 2, 0.85], [3, -2, 0.85]],
                      "yaw_rad": [1.57, -1.57, 1.57], "interpolation": "spline", "loop": true}}],
 "free": [{"name": "crate", "shape": "box", "size": [0.4, 0.4, 0.4], "mass_kg": 6.0, "friction": 0.6,
           "position_m": [1.2, 0, 0.2], "yaw_rad": 0}]}
```

`rgb` and `yaw_rad` are optional.

### In a scene

| Front end | How |
|---|---|
| Training | `robot_scene_cfg(n, usd, objects=objects)`, then `driver = ObjectsDriver(scene, objects)` once the scene is built and `driver.update(plant.t_ns)` before each physics step. Free objects are reset by Isaac Lab's scene reset like any rigid object (`driver.reset(env_ids)` does it by hand). Objects are per env, so they work with `env_spacing`, with a terrain and with static boxes. |
| `SimCore` (replays, benchmarks, sessions) | `SimCore(usd, ..., objects=objects)`. Each step puts the moving objects where their paths are at the plant time since the last `reset_objects()`. |
| Runtime | `humanoid-sim serve ... --objects objects.json`. RESET and each new session start the paths again and put the free objects back. The descriptor's `objects` lists them. |
| Benchmarks | `humanoid-sim bench ... --objects objects.json`, for each workload |
| RTX sensors | `SessionCfg(objects="objects.json")` |

`ObjectsDriver.update(t_ns)` evaluates every env's every moving object at once (torch over `[envs, objects]`, no Python per env) and writes the poses and velocities into the solver state with no host sync. Pass `t_ns` as an int, or as a device int64 scalar (one clock) or `[envs]` tensor (a clock per env); the update is then safe inside a CUDA graph. `driver.phase_ns` `[envs, moving]` (int64, ns) starts each env's object earlier or later along its path and `driver.offset_m` `[envs, moving, 3]` shifts its positions; both are zero until you write them. `driver.pose(t_ns)` returns the world-frame poses `[envs, moving, 7]` and velocities `[envs, moving, 6]` without writing, and `driver.state()` reads the objects' positions and velocities back from the solver.

The kinematic body moves at its path's velocity through each step (the solver integrates the velocity written with the pose), so a contact sees the body's real speed and the robot is pushed by momentum, not only by the penetration. Isaac Lab's own pose writers would flag the written worlds for a solver reset and a forward-kinematics pass before the next step; with every env written every step that resets the robots' solver warm start, so the driver writes the arrays directly and flags nothing.

### Solver support

Both solvers have kinematic bodies in Newton 1.6.1 (`BodyFlags.KINEMATIC`), but they take their poses differently. MJWarp turns a world-fixed kinematic body into a mocap body, which Newton updates only on a model-change notification (not per step, not graph safe), and a kinematic body with a free joint into a body with a locked armature whose pose and velocity are read from the state every step. The driver uses the second form. Kamino treats a kinematic body as immovable and expects its pose in `state_in.body_q` between steps.

- MJWarp: verified on an L40S (`tests/test_objects.py`): a kinematic box follows its path and moves at the path's velocity, a V1 shoved by it takes a contact force and is pushed off its feet's line, the robot pushes a free box, and the update runs in a CUDA graph under torch's sync debug mode.
- Kamino: not working yet. On the same L40S the two solver tests fail (the box and the robot did not interact), and they are marked `xfail`. The driver writes `body_q` and `body_qd` as Kamino's contract says; why that is not enough is not known.
- The RTX camera and lidar check (`tests/test_rtx_objects.py`) was written but has not been run.

### What the objects cost

Not measured yet. `humanoid-sim bench --train --num-envs 4096 --objects PATH` reports the step time with one and eight objects; the update is a few dozen small torch kernels per physics step.

## Supports

A support holds the robot up while it is tested, the way the real robot hangs in its gantry. Which ones a front end offers is in the table at the top of this page.

### Free

No support: the robot stands or falls on the ground. Training scenes are free (`robot_scene_cfg` has no fixed-base option). A training robot spawns upright in the pose that `robot_scene_cfg`'s `pose` names; held rigidly, the V1's default home pose stands still on flat ground and its standing pose tips over within a second, and the G1 tips over from its home pose too, its ankles too soft at Unitree's deploy gains ([training.md](training.md#the-initial-pose)). In the runtime, `--support free` starts the robot standing on the ground; until a client attaches, the host holds it in its start pose, base included ([runtime.md](runtime.md)).

### Suspended (the lab gantry)

The runtime starts this way by default (`--support suspended`): the robot hangs from one cable, as on the lab's gantry, with its feet 0.3 m above the ground in the start pose. The cable runs from an anchor `support.overhead_m` (1.25 m) above the harness hook, the midpoint of the shoulders on the torso (the profile's `support.harness`: `torso_link` on the G1, `Component171_1` on the V1), to a spreader bar there, with a strap from each end of the bar to a shoulder, and stretches `support.full_weight_stretch_m` (2 cm) under the robot's weight, critically damped. Both figures are the test hypotheses of Controls' G1 gantry, not gantry measurements. Each hang starts with the robot turned about the hook until its centre of mass is straight below it, the attitude it comes to rest in, so a robot at rest stays at rest; across the rope the cable damps the harness point's motion at `support.swing_damping_ratio` (0.05) of the swing, so a push dies away over several periods, as on the lab gantry (a modeling choice, not measured). The bar is `support.spreader_width_m` wide, or as wide as the shoulders are apart when hung (the default), and keeps its heading, so a robot turned about the vertical is turned back as a bifilar pendulum is, and a spin dies away as a swing does. Holding the torso, the waist carries the hanging legs; welding the base instead would hold the G1 by its pelvis and fold its torso over the waist onto the stops whenever the drives are not stiff. 

### Fixed base (replays)

The articulation's root is fixed to the world (`fix_root_link` in `articulation_cfg`). Replays use it with `--base fixed`. Writing the base pose back every step would not suspend the robot: the whole robot falls freely within each step, so the joints never carry its weight (`src/humanoid_sim/world/supports.py`).

### Base joints (replays)

Replays of captures taken on the gantry can move the base with the capture's IMU. They use an asset built with `humanoid-sim build-asset --base-joints`, which adds yaw, pitch and roll joints above the base; the root is fixed to the world and the three joints follow position and velocity targets through a stiff PD (1e5 Nm/rad, 2e3 Nm s/rad, `BASE_JOINT_STIFFNESS` and `BASE_JOINT_DAMPING` in `src/humanoid_sim/physics/isaaclab.py`). `--base yaw` (the default) follows only the yaw, `--base orientation` the full orientation. See [replay-and-sysid.md](replay-and-sysid.md).

### Gantry rope

`Gantry` (`src/humanoid_sim/world/supports.py`) follows Controls' test gantry (`ethrc_sim/support.py`), batched over envs. Each env has one rope or none, all on one body: the base (the articulation root) for base-frame points, or the harness body (`Gantry(robot, harness=...)`, the profile's `support.harness.body`) for points named by `attachment_bodies`. Controls' gantry puts named bodies on the base instead. A rope is one of two kinds.

Where the harness's ropes attach comes from the robot description (`resolve_harness` in `src/humanoid_sim/world/harness.py`, which training, the runtime and replay all use). If the description carries links named `gantry_attachment_link`, or several as `gantry_attachment_link_<n>`, one rope hangs on each, at the link, on the body that carries it (the nearest body the physics keeps; all links must ride on one body), and the load splits equally over them as it does over the shoulders. The numbered links are in numeric order (`_2` before `_10`); a bare `gantry_attachment_link` next to numbered ones comes first, and two names with the same number are refused. The links are found by that name pattern, in the USD or the URDF, with no list in this repo. Without such links the profile's `support.harness` (`body` and `shoulders`) applies as before. `Gantry(robot, harness=...)` takes the resolved `Harness`; its `attachment()` gives the `hang_*` keyword for it, and `harness_hook_w()` the hook. The runtime carries two straps in its ABI and refuses a description with more than two links; training and replay take any number.

A tension program (`hang_tension`) pulls straight up with a force that is piecewise linear in time between breakpoints `(s, N)` and held beyond both ends. The force is split evenly over up to `max_points` points (2 by default), given as `attachment_b` (base-frame coordinates, m, on the base), as `attachment_h` (points in the harness body's frame, the attachment links') or as `attachment_bodies`, whose positions at hang time are fixed on the harness body from then on (for example both shoulders, `shoulder_connector_l_1` and `shoulder_connector_r_1`, on the V1's torso).

A slack cable (`hang_cable`) runs from a world anchor (the hook) `overhead_m` above the harness points (base-frame `attachment_b`, or `attachment_bodies` or `attachment_h` on the harness body) as they were when the cable was hung, their midpoint. Its unstretched length is a program of breakpoints `(s, m)`, so lengthening it lowers the robot. The cable pulls along its line only when stretched: `T = max(0, k * extension + c * extension_rate)` with `k = stiffness_n_m` and `c = damping_n_s_m`; while slack it pulls nothing.

With two points (both shoulders) the hook carries a spreader bar and each point hangs from its own strap, whose top is the hook plus that point's horizontal offset from the midpoint at hang time, or along the same line `spreader_width_m / 2` from the hook when the bar's width is given. The bar keeps its heading in the world. Each strap has the cable's unstretched length and half its stiffness, damping and swing damping, so hung untwisted the straps pull as one rope from the hook would. Turned by θ about the vertical, a robot of weight `m g` on straps of length `L` from a bar `d` wide is turned back by `m g d² / (4 L) · sin θ`, and turning at ω the swing damping `c` resists with `c d² / 4 · ω`.

| Call | Arguments | Effect |
|---|---|---|
| `hang_tension(env_ids, t_ns, breakpoints_s_n, *, attachment_b=None, attachment_bodies=None, attachment_h=None)` | 1 to 8 breakpoints, tension ≥ 0 | Vertical tension program from `t_ns` |
| `hang_cable(env_ids, t_ns, *, overhead_m, length_breakpoints_s_m, stiffness_n_m, damping_n_s_m, attachment_b=None, attachment_bodies=None, attachment_h=None, swing_damping_n_s_m=0.0, spreader_width_m=None)` | 1 to 8 breakpoints, lengths > 0 | Slack cable from `t_ns`, a strap per point |
| `release(env_ids)` | `[n]` env ids | No rope for these envs |
| `hang_cables(env_ids, t_ns, *, point_b, anchor_w, times_ns, lengths_m, stiffness_n_m, damping_n_s_m, swing_damping_n_s_m, harness=False, top_offset_w=None)` | `point_b` `[3]` or `[n, 3]` (one strap) or `[n, P, 3]`, `[n, 3]` anchors (hooks), `[n, K]` programs (K ≤ 8), `[n]` gains, `top_offset_w` `[n, P, 3]` | One slack cable per env from `t_ns`, for resets: no host-side checks, and anchors and the straps' tops from the hook (the bar's ends, world frame; at the hook by default) given since body poses are stale right after a reset |
| `apply(t_ns)` | step start, plant time | Adds this step's rope forces |
| `tension_n`, `distance_m` | `[E]` | Total rope force on the last step, over the straps; strap length from its point to its top, mean over the straps |
| `rest_length_m(t_ns)` | `[E]` | The cables' unstretched length at `t_ns` (the hoist's for a hoist rope), NaN without a cable; for viewers |

Program times are relative to the hang time and must be non-negative and increasing. A hang checks everything before it changes anything, so a rejected rope leaves the previous one; `dry_run=True` only checks. The forces go through the articulation's instantaneous wrench composer, which Isaac Lab clears after every write to the simulation, so `apply` has to run before every physics step; it adds to any other forces on that body. `SimCore` calls it in every step, so the runtime and any script built on `SimCore` only hang and release ropes. The `replay` command never hangs one.

In the runtime, any session hangs a rope with the `SET_SUPPORT` mailbox command (`{"support": "gantry", ...}` with a tension program or a cable, or `{"support": "suspended"}` for the harness cable) and drops it with `{"support": "free"}`; the truth region reports the rope tension. The argument names are in [runtime.md](runtime.md).

In training the plant owns a `Gantry` (`plant.gantry`, on the harness body: the description's attachment links' body, else the profile's) and applies it in every `pre_physics()`, at the step start; until a task hangs a rope it does nothing. Resets keep the rope, so a task hangs (or releases) it from its reset events, which run before the plant's own reset:

```python
from isaaclab.managers import EventTermCfg


def hang_from_gantry(env, env_ids):
    plant = env.action_manager.get_term("drives").plant
    weight_n = plant.robot.data.body_mass.torch[0].sum().item() * 9.81  # once per reset: a host sync
    # Carry the full weight for 1 s, then lower the tension to zero over 3 s.
    plant.gantry.hang_tension(env_ids, plant.t_ns, [(0.0, weight_n), (1.0, weight_n), (4.0, 0.0)],
                              attachment_b=[0.0, 0.0, 0.3])


hang = EventTermCfg(func=hang_from_gantry, mode="reset")  # after the event that writes the reset state
```

Body poses are stale right after a reset writes the state, so a rope hung from a reset event should not take its geometry from them: `hang_cables` takes the anchors, computed from the reset state, for example from the hook's position at the start pose by host kinematics (`RobotKinematics`).

Recordings draw the rope, its anchor and its load: see [The gantry](visualization.md#the-gantry).

The tests exercise the gantry through `SimCore` (`tests/test_supports.py`): a tension equal to the robot's weight holds its centre of mass in place, and a cable settles at its unstretched length plus weight over stiffness.

### Gantry crane

A crane moves the rope's top: its bridge runs along the runway rails (the crane's x), its trolley along the bridge (y), and its hoist pays the rope out (z). `GantryRig` (`src/humanoid_sim/world/trolley.py`) describes one, and `Trolley` keeps its commanded and actual position per env. A position is `(x, y, z)`: x and y in the crane's axes from `center_m` (turned by `yaw_rad`), z the hook's height above the floor. The rope's top is the hoist, `anchor_z_m` above the floor over `(x, y)`, and its unstretched length is `anchor_z_m - z`. The actual position follows the command axis by axis, at most `max_speed_m_s` fast and `max_accel_m_s2` hard, braking to stop on it (within a millimetre), so it lags the command.

| `GantryRig` field | Meaning |
|---|---|
| `center_m`, `yaw_rad` | Origin of the crane's axes (scene file's frame, until `placed(spawn_m)` moves it like the boxes) and the runway's heading |
| `anchor_z_m` | Height of the rope's top |
| `travel_x_m`, `travel_y_m`, `hook_z_m` | `(low, high)` travel of the bridge, the trolley and the hook height |
| `max_speed_m_s`, `max_accel_m_s2` | Limits per axis (x, y, z) |
| `home_m` | Where the crane starts |
| `scan_m` | Where it stood when the room was scanned (optional), for moving its part of a splat |

`GantryRig.load(path)` reads one from a JSON object with these fields.

| Call | Effect |
|---|---|
| `gantry.mount(rig, origin_w=None)` | A crane over every env (moved by `origin_w` `[E, 3]` per env), at home; returns its `Trolley`. `gantry.apply` advances it before every physics step. |
| `trolley.set_command(env_ids, xyz)` | Command `[n, 3]` or `[3]`, clamped to the travel |
| `trolley.place(env_ids, xyz)` | Put it there at rest, with its command, for resets |
| `trolley.command`, `trolley.position`, `trolley.velocity` | `[E, 3]` |
| `gantry.hang_hoist(env_ids, *, stiffness_n_m, damping_n_s_m, swing_damping_n_s_m=0.0, attachment_b=None, attachment_bodies=None, point_b=None, harness=False, dry_run=False)` | A slack cable from the harness to the hook: base-frame `attachment_b` or `attachment_bodies` on the harness body, a strap per point from a spreader bar (as `hang_cable`, with `spreader_width_m`), or, at resets where body poses are stale, `point_b` in the harness body's frame (`harness=True`) or the base's and `top_offset_w` (as `hang_cables`). Gains are floats (checked) or `[n]` tensors |
| `gantry.top_w`, `gantry.harness_w` | `[E, 3]`: the cable's hook and the harness point (the midpoint of the straps' points) on the last step, NaN without a cable |
| `gantry.strap_top_w`, `gantry.strap_bottom_w` | `[E, P, 3]`: each strap's top (its end of the spreader bar) and bottom (its point) on the last step, NaN without a cable and for an unused point |

A hoist rope pulls like a slack cable with its top at the trolley and its length the hoist's. Its damping acts on the rope's stretch rate: the harness point's velocity along the rope relative to the moving top, less the hoist's pay-out rate. Swing damping acts on the harness point's velocity across the rope, relative to the top.

The crane is the lab's, under a runtime client's control in the hangar scene; it is not a training support. Training hangs its ropes from a fixed anchor (`hang_cable`, `hang_cables`, `hang_tension`).

In the runtime, `serve --gantry PATH` (placed with `--spawn`) mounts one, and a `suspended` session then hangs its harness cable from the crane's hook: the trolley is placed over the harness hook and the hoist set `support.full_weight_stretch_m` short, so the robot hangs where it is, and a robot whose hook is out of the crane's reach is refused (spawn it under the crane). Without a crane, or for a free session's `{"support": "suspended"}` out of its reach, the cable hangs from a fixed anchor as above. The crane: `MOVE_GANTRY` commands it, `SET_SUPPORT` with `hoist` hangs the robot from its hook, the truth reports `gantry_position_m` and `gantry_command_m`, and the descriptor's `gantry` its geometry ([runtime.md](runtime.md#move_gantry-10)). `view-runtime` draws its travel, bridge, trolley and rope; `render-runtime` moves the splat's `bridge`, `trolley` and `hook` parts when the rig has `scan_m`.

Controls' hangar has a gantry, and Controls spawns the robot under its center. Its geometry is not in the hangar's files: the boxes stop at 2 m (furniture) or are walls. `examples/hangar_gantry.json` is that gantry measured from the scan and the splat, to about 5 cm: the runway frame's posts and top (z ≈ 3.05 m), the bridge and the hook where it stood during the scan (`scan_m`), over a robot hanging in it that the hangar's files leave out (Controls drops its box and its faces in the scan mesh; the `drop` box of `examples/hangar_crane_parts.json` cuts its Gaussians). It starts (`home_m`) at the center, 0.85 m from the nearest box. Its limits are modeled, not measured: travel about 0.25 m inside the posts, the hook from 0.8 to 2.6 m, 0.3 m/s along the runway and the bridge and 0.1 m/s on the hoist (an electric chain hoist's speed). `examples/hangar_crane_parts.json` is the crop boxes `splat-usd --parts` cuts the crane's Gaussians out with.

To measure another gantry, crop the points above the furniture (z over 2.2 m) to find the runway frame, fit lines to its long edges for the yaw, take the posts from points between 1.3 and 2 m, and the bridge and hook from the splat (the scan mesh does not resolve the bridge).

### Prescribed pose (runtime)

The runtime's `PRESCRIBE_POSE` command holds a given joint pose, and the base pose in a free session, by writing the state before every step until released. It holds the robot kinematically while a test is set up and models no physical support; see [runtime.md](runtime.md).

## Disturbances

### Force pushes in training

`ForcePush` (`src/humanoid_sim/world/disturbances.py`) pushes one body horizontally in the world frame, in a random heading. Each push has a magnitude drawn uniformly from `magnitude_n` and lasts a duration drawn from `duration_s`; the next push starts `interval_s` (also uniform) after the previous one ends. `level` scales the magnitude, as a float or a per-env `[E]` tensor, for curricula. The force goes through the articulation's permanent wrench composer, so it stays applied between calls; everything runs on the device without host syncs.

| Call | Meaning |
|---|---|
| `ForcePush(robot, body, *, interval_s, duration_s, magnitude_n, level=1.0, seed=0)` | Ranges are `(low, high)` in s and N |
| `reset(env_ids, t_ns)` | No force for these envs; their first push starts `interval_s` after `t_ns` |
| `step(t_ns)` | Start and end pushes due by `t_ns` and write the forces; once per physics step or once per policy step |
| `force` | `[E, 3]` current push force (N, world frame) |

A training env steps it from its action term. Calling `step` in `apply_actions` times pushes to the 4 ms physics step; calling it in `process_actions` times them to the policy step.

```python
import torch

from humanoid_sim.world.disturbances import ForcePush


class PushedPoseOffsets(PoseOffsets):  # PoseOffsets from training.md, "A minimal environment"
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.push = ForcePush(self._asset, "Component171_1", interval_s=(2.0, 5.0), duration_s=(0.1, 0.2),
                              magnitude_n=(50.0, 150.0), seed=1)
        self.push.reset(torch.arange(self.num_envs, device=self.device), self.plant.t_ns)

    def apply_actions(self):
        self.push.step(self.plant.t_ns)
        super().apply_actions()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.push.reset(torch.as_tensor(env_ids, device=self.device, dtype=torch.long), self.plant.t_ns)
```

`hej90_hip_abduction_1` is the upper body's lower part, the body below the torso lateral bending joint. Body names are the merged URDF link names described in [robot-model.md](robot-model.md). They come from the CAD export and can mislead: the right foot is `bottom_universal_joint_l_1` (it hangs from `ankle_inversion_r`).

### Joint torque perturbations in training

`JointTorquePerturbation` (`src/humanoid_sim/world/disturbances.py`) holds a random torque on each selected revolute joint, as a robustness randomization. Per env and joint the torque is piecewise constant: uniform in `[-level * max_nm, +level * max_nm]`, held for a time uniform in `hold_s` (drawn in integer nanoseconds), then drawn again. Each draw is zero with probability `1 - active_share`. Every value is the caller's: the sim picks none.

The torque `+tau` is applied about the joint's axis in the world frame, on the joint's child link, and `-tau` on its parent link, so it is a pure joint torque and the net external wrench on the robot is zero. The axis comes from the running Newton model (the joint's axis and its frame in the child body, turned by the child link's pose). The drives do not see it, and the joint's own limits, friction and give act as usual. It reaches the solver through the articulation's permanent wrench composer, so it stays applied between calls and runs on the device without host syncs.

| Call | Meaning |
|---|---|
| `JointTorquePerturbation(robot, joints, *, max_nm, hold_s, active_share, level=1.0, seed=0)` | `joints`: a joint name or regex (full match), or a list of them, in the order given; revolute joints only. `max_nm`: one number, or one per selected joint in the order of `joint_names`. `hold_s`: `(low, high)` in s, `0 < low <= high`. `active_share`: the probability that a draw is not zero. `level`: a float or an `[E]` tensor, applied to draws made from then on |
| `reset(env_ids, t_ns)` | Zero torque for these envs; their next draw is due at `t_ns`, so the next `step` draws afresh |
| `step(t_ns)` | Draw for the joints whose hold has ended and write the torques; once per physics step or once per policy step |
| `torque_nm` | `[E, J]` the torque being applied, N m, for logging and critics |
| `joint_names` | The selected joints, the order of `torque_nm`'s columns |

`max_nm` is not derived here. A caller that wants a share of each drive's peak reads the peaks from the description and passes `share * peak`. Calling `step` in `apply_actions` times the draws to the 4 ms physics step, in `process_actions` to the policy step, as for `ForcePush`.

```python
from humanoid_sim.world.disturbances import JointTorquePerturbation

self.perturbation = JointTorquePerturbation(self._asset, ["knee_flexion_.*", "hip_flexion_.*"], max_nm=peaks * 0.2,
                                            hold_s=(0.2, 0.8), active_share=0.5, level=0.5, seed=2)
self.perturbation.reset(torch.arange(self.num_envs, device=self.device), self.plant.t_ns)
# every step: self.perturbation.step(self.plant.t_ns); on a reset: self.perturbation.reset(env_ids, self.plant.t_ns)
```

The composer's `set_forces_and_torques_index` zeroes every body of the envs it is given before it writes, so two disturbances that each set their own wrench would erase each other. `ForcePush` and `JointTorquePerturbation` therefore each keep their wrench in a slot of the articulation's `WrenchMixer` (`wrench_mixer(robot)`), and every step writes the sum over slots on every body any of them touches. A push on a body that is also a parent or child of a perturbed joint adds to the joint's torque, in either order of the two `step` calls, and two pushes add. Other bodies of the composer are left as they are. Something else that sets the permanent composer on these bodies still replaces the sum until the next `step`.

`plant.core.external_torque` (next section) is the other way to load a joint: it adds to the drive's torque inside the solver step, in joint space, with the caller writing every value. The perturbation is the randomized process, with its own holds, share and level, applied as link wrenches.

### Joint torques in training

`plant.core.external_torque` is an `[E, 22]` tensor of joint torques (Nm, description joint order) that the plant adds to the drives' joint torques in every step (`PlantCore.pre_physics` in `src/humanoid_sim/core.py`). It acts outside the drives: their feedback does not include it. Write it in place; `plant.reset` zeroes it for the envs it resets.

### Disturbances in the runtime

A Controls test applies disturbances to the running robot with the `APPLY_DISTURBANCE` mailbox command ([runtime.md](runtime.md) has the mailbox):

- A body wrench, `{"body": name, "force_n": [x, y, z], "torque_nm": [x, y, z], "duration_s": s}`, in the world frame, applied through the instantaneous wrench composer in every step until it expires. Several can overlap.
- A joint torque, `{"joint": name}` or `{"drive": name}` for the joint of a 1:1 drive, with `"torque_nm"`, an optional `"frequency_hz"` (0 for a constant torque, otherwise a sine) and `"duration_s"` (null: until cleared). It goes through the plant's external joint torque (`PlantCore.external_torque`), outside the drive's feedback. A `torque_nm` of 0 clears it.

A `RESET` command clears all active disturbances. Faults (`INJECT_FAULT`: encoder freeze, IMU bias or spike, power sag) act on the devices and are covered in [runtime.md](runtime.md).

## What is not modeled

- A room collides as boxes or as convex pieces fitted to its scan ([Collision from the scan](#collision-from-the-scan-convex-pieces)); its scan's triangles are drawn and traced by the lidar but never collided, and the Gaussian splat of the hangar is drawn only by the RTX cameras ([rtx-sensors.md](rtx-sensors.md)). A piece is about 5 cm proud of the scan, nothing under 15 cm collides, and pieces stand on the flat ground: the scan's floor is not collided.
- Objects are primitive shapes: no meshes, and a moving object's orientation is a yaw. A moving object is kinematic, so it never yields to the robot. Free objects have a constant mass and friction per scene (not per env), and replays of captures have no option for objects (a capture has none).
- Static boxes stand on the flat ground; they cannot be combined with a heightfield terrain, and every environment of a scene with boxes starts at the spawn point.
- Mesh terrain (stairs with vertical risers, edged ramps) collides on Kamino only; on MJWarp the V1 falls through it, so stairs there are static boxes on the flat ground.
- Replays and the runtime start one robot on the first tile of a terrain; there is no choice of tile, no terrain curriculum, and the sensor render scene (cameras, lidar) and `view-runtime` draw the flat ground only.
- The training scene has no fixed-base or base-joint option; supports in training are limited to a `Gantry` your task applies.
- A gantry crane is its rope's top only: the frame, bridge and hook do not collide, the rope has no mass and is drawn as a line, and the crane follows its command whatever the rope pulls.
