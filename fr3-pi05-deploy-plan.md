# π0.5 integration with Oopsie on one Jetson Orin

## Status

Working integration plan, intentionally kept short until the existing Oopsie hardware baseline and Jetson CUDA/PyTorch runtime are verified. Do not create an integration branch or command the robot yet.

Goal: use RLinf as the policy and future fine-tuning framework while preserving `oopsie_dataset` as the validated FR3 control, teleoperation, camera and data-collection layer. Everything runs on one Jetson Orin. No second PC and no distributed Ray cluster.

The earlier two-node plan is obsolete. In particular, the proposed new Franky-backed single-arm environment is unnecessary: the colleagues' Oopsie repository already solves ROS Noetic, aarch64 libfranka and FR3 Cartesian impedance control on the Jetson.

## Verified starting point

### Jetson

Reported from the target Jetson:

- Ubuntu 24.04.4 host, aarch64.
- L4T R39.2.0.
- CUDA 13.2 (`nvcc 13.2.78`).
- Python 3.12.3 on the host.
- PREEMPT_RT kernel `6.8.12-1021-rt-tegra`.
- Realtime priority limit 99 and unlimited locked memory.
- 61 GiB unified memory, approximately 57 GiB available during inspection.
- MAXN power mode.
- Docker 29.7.2; user belongs to `docker` and `realtime` groups.
- Wired interface `end0` is administratively up but has `NO-CARRIER`.
- `172.16.0.2` was unreachable because the control-box Ethernet link was not present.
- No cameras were attached during inspection: no `/dev/video*` devices.
- No host ROS installation. This is expected because Oopsie supplies ROS through Docker.
- `torch` is not installed. PyPI resolves a 91.8 MB aarch64 `torch==2.5.1` wheel, but CUDA support has not been established.

### Oopsie repository

Target branch and commit reported on the Jetson and fetched on this workstation:

```text
origin/feat/mocap-teleop @ 634bee7  feat: joystick teleop
```

The branch keeps RLinf as a submodule pinned at `9ad44393`.

The current Oopsie implementation already provides:

- ROS 1 Noetic inside an arm64-capable `ros:noetic-ros-base` container.
- libfranka `0.18.2` built from source for aarch64.
- `franka_ros 0.10.2` built against that libfranka.
- `serl_franka_controllers` and a custom `fr3_control` Cartesian impedance controller.
- FR3-specific URDF and joint-limit checks.
- PREEMPT_RT container permissions through host networking, `SYS_NICE`, `rtprio=99`, and direct device access.
- Cartesian teleoperation from OptiTrack or joystick.
- IK feasibility checking, stale-input holds, slew limits, engage/disengage, clutching and gripper control.
- Oopsie-format recording, annotation, validation and upload.
- A browser/MuJoCo state emulator exposing the same `franka_ros` state topics.
- `rosbridge_server`, already launched by `ui/api.py`, for communication from a non-ROS Python environment.

`docker/Dockerfile` states that the image targets the FR3 onboard Jetson and builds the RLinf-compatible control stack against libfranka 0.18.2. Live firmware compatibility still needs to be confirmed from Franka Desk before commanding motion.

## Decision: single Jetson, two local environments

```text
Jetson Orin
|
+-- Oopsie ROS container (Python 3.8)
|   +-- libfranka / franka_ros / fr3_control
|   +-- cameras and gripper
|   +-- teleoperation and collection
|   +-- realtime safety and IK gate
|   `-- rosbridge_server on localhost
|
`-- RLinf/OpenPI runtime (Python >=3.10)
    +-- pi0.5 policy inference
    +-- local Ray runtime started internally by RLinf
    `-- Oopsie-backed RLinf environment adapter
```

This is one physical host and one RLinf node. Keeping two environments avoids forcing CUDA/OpenPI into the Python 3.8 Focal container or ROS Noetic into the Python 3.12 policy runtime.

### Ray

Ray remains an internal RLinf dependency because RLinf workers are Ray actors. It is not manually administered here. `Cluster` tries `ray.init(address="auto")` and falls back to a local Ray instance when no external cluster exists (`rlinf/scheduler/cluster/cluster.py:335-360`).

Use only:

```yaml
cluster:
  num_nodes: 1
  component_placement:
    env: all
    rollout: all
```

Do not use:

- `ray start`
- head/worker nodes
- `RLINF_NODE_RANK`
- `RLINF_COMM_NET_DEVICES`
- node groups or cross-machine placement
- `ray_utils/start_ray.sh`

## Existing Oopsie contract to preserve

### Observations

`src/fr3_collection/scripts/collect.py` already extracts:

| Observation | ROS source | Shape |
|---|---|---:|
| Joint position | `FrankaState.q` | 7 |
| Joint velocity | `FrankaState.dq` | 7 |
| Joint torque | `FrankaState.tau_J` | 7 |
| End-effector pose | `FrankaState.O_T_EE` | 7: xyz + xyzw |
| Gripper width | `/franka_gripper/joint_states` | 1 |
| RGB images | configured ROS image topics | H x W x 3 |

The Oopsie-backed RLinf environment should transform these sources into the observation dictionary expected by the selected policy. It should not create a competing robot-state implementation.

### Actions

The Oopsie teleoperation path records the actual Cartesian and gripper commands:

```text
cartesian_position: xyz + xyzw quaternion
 gripper_position: width in metres
```

The low-level controller consumes:

```text
/fr3_cartesian_impedance_controller/equilibrium_pose
```

and publishes:

```text
/fr3_cartesian_impedance_controller/franka_jacobian
/fr3_cartesian_impedance_controller/commanded_pose
/fr3_cartesian_impedance_controller/pose_error
```

`commanded_pose` is the filtered setpoint actually tracked by the controller. It is the correct source for recording executed actions and diagnosing the difference between model output and hardware command.

### Safety

`src/fr3_teleop/scripts/fr3_teleop.py` already owns:

- explicit engage and disengage;
- command and robot-state freshness checks;
- tracking-loss hold;
- translational and rotational rate limits;
- bounded follower lag;
- IK and joint-limit feasibility checks;
- hold-last-valid-command behavior;
- clutch/re-anchor behavior;
- gripper command limiting.

Policy integration must reuse this layer or factor it into a shared Oopsie command gateway. Do not duplicate a second, subtly different safety implementation inside RLinf.

## Proposed RLinf integration boundary

Add an Oopsie-backed environment adapter rather than another robot controller.

The first implementation should use `roslibpy` through the existing local `rosbridge_server`, allowing the Python >=3.10 RLinf runtime to communicate with the Python 3.8 ROS container without installing ROS into the policy environment.

Conceptual behavior:

```python
class OopsieFrankaEnv:
    def reset(self):
        # Hold or reset through the Oopsie interface.
        # Wait for fresh robot state and both policy camera views.
        # Return the policy-specific RLinf observation dictionary.

    def step(self, action):
        # Convert the policy action to an Oopsie Cartesian/gripper target.
        # Submit it through the existing Oopsie safety and IK path.
        # Wait for the next 10 Hz observation.
        # Return observation, reward, termination, truncation and info.
```

For the current π0.5 real-world adapter, model output is a 7-D delta action:

```text
[delta x, delta y, delta z, delta rx, delta ry, delta rz, gripper]
```

The integration adapter must:

1. Maintain the last accepted absolute Cartesian target.
2. Integrate translational and rotational deltas in the FR3 base frame.
3. Convert the rotational update to the quaternion expected by Oopsie.
4. Map the model gripper command to the Franka Hand width command.
5. Submit the target through Oopsie's freshness, rate and IK gates.
6. Record `commanded_pose` and commanded gripper width as the executed action.

The adapter should be policy-neutral above the action-conversion function so future OpenPI, OpenVLA or fine-tuned policies can share the same environment.

## Cameras and dataset contract

Expected π0.5 mapping:

```text
base_0_rgb       <- front ZED 2i left RGB
left_wrist_0_rgb <- wrist RealSense D435i RGB
```

Depth is not required for this π0.5 path.

The current branch contains a configuration inconsistency that must be resolved before SFT data collection:

- `robot_profile.yaml` lists `front_1`, `front_2`, and `wrist`.
- `collect.launch` passes only one camera named `front`.
- The current README says the front ZED left RGB is recorded and the wrist D435i is not currently cabled or recorded.

The final profile and launch file must name exactly the streams that are actually available. Collection already rejects missing configured cameras, which is desirable; do not replace that check with zero-filled data.

## Work sequence

### Gate 1: validate the colleagues' Oopsie baseline remotely

No robot or cameras are needed:

```bash
cd ~/oopsie_dataset
git status --short --branch
git fetch origin
git switch feat/mocap-teleop
git pull --ff-only
make build
make run
make franka
make check-impedance-offline
make status
```

Acceptance:

- The arm64 image builds.
- Catkin builds every Oopsie package.
- `check-impedance-offline` passes.
- The container remains healthy.

Do not create `feat/franka-pi05` until this baseline passes or the colleagues confirm the exact passing commit and command outputs.

### Gate 2: establish CUDA-enabled PyTorch on L4T R39.2

The resolved PyPI wheel alone is not proof of CUDA support. Test it in an isolated environment:

```bash
python3 -m venv ~/venvs/torch-check
source ~/venvs/torch-check/bin/activate
pip install /tmp/tw/torch-2.5.1-*.whl
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA build:", torch.version.cuda)
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("bf16 matmul:", (x @ x).shape)
PY
```

If CUDA is unavailable, install the NVIDIA PyTorch wheel or container specifically matched to L4T R39.2 / CUDA 13.2. Do not continue with a CPU-only wheel: loading may work, but π0.5 inference latency would not represent the deployment path.

Acceptance:

- `torch.cuda.is_available()` is true.
- A BF16 CUDA matrix multiplication completes.
- The selected runtime can allocate enough unified memory for the π0.5 checkpoint.

### Gate 3: create branches after both baselines pass

Parent repository:

```bash
git switch -c feat/franka-pi05 origin/feat/mocap-teleop
```

If RLinf itself requires changes, create a corresponding branch inside the submodule and commit the updated submodule revision in the parent:

```text
oopsie_dataset: feat/franka-pi05
RLinf:           feat/oopsie-franka-env
```

### Gate 4: build the environment bridge remotely

1. Add an observation-only rosbridge client first.
2. Verify robot-state parsing from recorded or simulated messages.
3. Verify front and wrist RGB conversion independently.
4. Add a dry-run action converter that never publishes commands.
5. Add the policy-command gateway through the Oopsie safety layer.
6. Exercise stale state, stale camera, lost tracking, infeasible pose and disengaged states.
7. Load π0.5 and run policy inference against frozen observations.
8. Run the single-node RLinf config with action publication disabled.

Only after these checks pass should action publication be enabled on hardware.

## Remote versus on-site work

### Remote-access work

- Build and validate the Oopsie arm64 image.
- Build the catkin workspace.
- Run `check-impedance-offline`.
- Run the MuJoCo/browser state emulator.
- Resolve the camera-profile mismatch.
- Establish the CUDA-enabled PyTorch/OpenPI environment.
- Download and load the π0.5 checkpoint.
- Implement the rosbridge observation reader.
- Implement the Oopsie-backed RLinf environment.
- Test the action transform with publication disabled.
- Compose and load the single-node config.
- Run frozen-observation and simulated-state inference.
- Validate Oopsie episodes with `oopsie-data validate`.

### On-site-only work

- Connect `end0` to the Franka control box and establish link carrier.
- Configure the control-box subnet and confirm Desk/FCI connectivity on ports 443 and 1337.
- Confirm the live FR3 system/firmware version in Franka Desk against libfranka 0.18.2.
- Enable FCI, unlock the arm and supervise with the E-stop.
- Connect, identify and mount the front ZED and wrist D435i.
- Confirm camera-to-policy view mapping.
- Run the live joint-limit check.
- Run the live impedance-controller check.
- Test one small Cartesian displacement with reduced limits.
- Calibrate OptiTrack axes and yaw against the current physical installation.
- Establish safe workspace bounds, reset pose and task pose.
- Run the first π0.5 action chunk at reduced scale.
- Collect and inspect the first teleoperated and policy-driven episodes.

## Questions for the colleagues

Ask for concrete command output where possible:

1. Has commit `634bee7` completed `make build`, `make franka`, and `make check-impedance-offline` on this exact Jetson/L4T R39.2 image?
2. Which live FR3 system image/firmware version is installed? The Dockerfile assumes system image 5.10.0 and libfranka 0.18.2.
3. Which low-level paths have moved the physical arm successfully: trajectory test, custom impedance controller, OptiTrack teleop, joystick teleop?
4. Which commands and commit produced the last successful physical motion?
5. Is `/fr3_cartesian_impedance_controller/commanded_pose` verified on hardware at the expected rate?
6. Is the wrist D435i intended to be restored, and what ROS topic will carry its RGB image?
7. Which ZED topic is the canonical front RGB stream?
8. Is `ui/api.py` and its rosbridge server part of the intended runtime or only a development UI?
9. Is the camera-profile mismatch already being fixed on another branch?
10. Which NVIDIA PyTorch build is intended for L4T R39.2 / CUDA 13.2?

## Acceptance target for the eventual first hardware run

Success rate is not yet an acceptance criterion. The first inference-only run is successful when:

- RLinf starts a local single-node runtime without manual Ray commands.
- π0.5 loads with CUDA enabled.
- Both RGB views and fresh FR3 state reach the policy.
- The environment rejects stale or incomplete observations.
- The arm remains held until an explicit operator enable.
- One reduced-scale action chunk passes through Oopsie's safety/IK gate.
- The controller publishes its filtered `commanded_pose`.
- The arm stays inside the established workspace and no libfranka communication error occurs.
- The run records enough observation, raw policy action and executed command data to diagnose any mismatch.
