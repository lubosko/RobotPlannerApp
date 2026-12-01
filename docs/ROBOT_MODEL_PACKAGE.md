# Portable robot model `.rpprobot`

Robot Planner 0.4 introduced an immutable catalogue of robot models. A package is a ZIP file with the extension `.rpprobot`. After import it is stored in `ProgramData\RobotPlanner\robot-models\<model-id>\<version>`. The workstation refers to an exact ID and version pair.

## Package content

- `manifest.json` uses the schema `robot-planner.robot-model/v1`. It contains:
  - a stable ID, a semantic version and a status;
  - the serial topology;
  - references to the base, flange and tool links;
  - the joints in canonical order;
  - explicitly allowed contacts.
- `robot.urdf` is the source of the kinematic structure, in metres and radians.
- `meshes/visual` and `meshes/collision` hold the STL or OBJ assets that the URDF actually refers to.
- `bindings/<adapter>.json` maps every joint, in canonical order, to the controller's index, sign, unit and zero offset.
- `validation/reference_poses.json` holds reference configurations, the expected flange pose, and explicit position and angle tolerances.
- `provenance.json` records the origin, licence and conversion.
- `SHA256SUMS` covers every other file in the package.

The import rejects a package that contains any of the following:
- absolute paths, `..` or backslashes;
- symlinks or encrypted entries;
- names that differ only in letter case;
- compression bombs or incomplete checksums;
- missing meshes;
- branches, cycles or disconnected links;
- mismatched joints;
- values outside the limits.

It then compiles the URDF in MuJoCo 3.13.0 and compares the reference forward-kinematics poses. A package marked `validated` fails if a reference pose fails or an unexpected contact appears.

## Data flow

The common message `JointState.v1` carries:
- the model and version;
- the source: `controller`, `simulation` or `replay`;
- a sequence number, the source time and the receive time;
- the full ordered list of joints, their positions and optional velocities.

Rotations are in radians and translations in metres.

The development graph [dataflow-robot-state.yml](../dataflow-robot-state.yml) contains the nodes `joint_state_source`, `mujoco_simulator`, `foxglove_bridge` and `mcap_recorder`. The Foxglove bridge listens on port 8765 by default and publishes native `foxglove.JointStates`. The built-in React panel loads the same URDF and assets through Robot Planner's authenticated API.

Neither the MuJoCo result nor a planned trajectory has safety authority. The API labels them as such and never presents them as the robot controller's interpolation.

## API

- `GET /api/v1/robot-models`
- `POST /api/v1/robot-models/import`
- `GET /api/v1/robot-models/{id}/{version}`
- `POST /api/v1/robot-models/{id}/{version}/validate`
- `GET /api/v1/robot-models/{id}/{version}/export`
- `GET /api/v1/robot-models/{id}/{version}/files/{path}`
- `POST /api/v1/robot-models/{id}/{version}/kinematics`
- `POST /api/v1/robot-models/{id}/{version}/plan`

Import and validation require a technician who has taken control while the workstation is idle. An imported revision is never overwritten; a change is exported under a new version.
