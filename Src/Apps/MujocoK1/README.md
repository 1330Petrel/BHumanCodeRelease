# Headless K1 controller for MuJoCo

Run one `MujocoK1` process per simulated player. The simulator owns the clock,
physics and camera. This executable runs the default K1 Motion, Color and
Cognition graph in simulated-robot mode. The RGB interface below uses the
native ball and robot detector.

## Linux build

Use a Linux checkout with intact symlinks and the B-Human build tools
(Clang with C++20, CMake, Ninja, ccache and mold). From the repository root,
prepare the submodules and ONNX Runtime, then build the headless target.
The standard runtime helper also fetches the Booster archive. Only the host
runtime is used here.

```sh
git submodule update --init --recursive
Make/Common/pullONNXRuntime
cmake -S Make/Linux -B Build/Linux/CMake/Develop -G Ninja \
  -DCMAKE_BUILD_TYPE=Develop -DMINIMAL_PROJECT=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON
cmake --build Build/Linux/CMake/Develop --target MujocoK1 --parallel 4
python3 -B -m unittest -v scripts.tests.test_mujoco_k1
```

Use a separate CMake cache directory if this checkout also builds the GUI.
The tests run the actual Develop binary with synthetic frames in private
Linux network namespaces. They need Python 3, `unshare -Urn`, `ip` and
`/proc`. The thread-budget test counts live workers at `READY`. A skipped
test means the executable is missing.

## Launch and roster

This example starts player 2 in a 5v0 lineup. With empty stdin it prints
`READY` and exits. Replace `/dev/null` with a simulator-owned binary pipe
for a live session.

```sh
unshare -Urn sh -ec 'ip link set lo up; exec "$@"' sh \
  Build/Linux/MujocoK1/Develop/MujocoK1 --root "$PWD" --vision rgb \
  --camera-hz 20 --ball-profile touchline --team 31 --opponent-team 32 --side blue \
  --players 5 --player 2 --active-players 1,2,3,4,5 \
  --opponent-active-players '' --seed 123 --location MField </dev/null
```

For a match, start the simulator and its players **inside the same private
network namespace**. Bring up `lo` once there. The desktop team channel uses
local multicast on UDP port `10000 + team`. If the private namespace lacks a
multicast route, run `ip route add 239.0.0.0/8 dev lo` inside that namespace
before starting the players. Separate namespaces isolate players from each
other.

- `--root` points at the checkout containing `Config`. `--location` selects a
  directory name under `Config/Locations` and defaults to `LField`. The
  GameController reports the middle competition for `MField`, small for
  `SField` and large for other locations.
- `--ball-profile touchline` selects the
  [110 mm radius, 410 g ball](../../../Config/Scenarios/MujocoK1Touchline/K1/ballSpecification.cfg)
  for this simulator process only. The estimator keeps the K1 friction prior.
  Touchline uses a different, speed-dependent drag model. Omit this flag or
  use `--ball-profile default` to keep the location defaults. Injected
  observations in `geometry` and `external` modes use the same loaded radius
  as the native graph.
- Use distinct team IDs. For the other side, swap team IDs and rosters and
  pass `--side red`. The side sets the jersey color.
- `--players` is the maximum jersey number for either team (default 5).
  Active lists are comma-separated unique numbers. The own roster must
  include `--player` and defaults to that player alone when omitted. An
  explicit empty own roster is invalid. Omitting the opponent list or
  passing `--opponent-active-players ''` gives zero active opponents.
  Repeating either roster option replaces its previous list. Unlisted
  slots are substitutes. An active number 1 is the goalkeeper.
- `--seed` seeds each graph thread from a common unsigned integer with a
  thread-specific offset. The executable defaults to `BH_ONNX_THREADS=1` per
  process. An explicit positive integer environment setting takes precedence.
- `--diagnostics on` writes per-step `K1 Motion`, `K1 Color` and
  `K1 Cognition` records to stderr as each thread processes a sample. These
  expose native frame time (ms), IMU angles and odometry (rad), fall state,
  preview yaw offset (rad), nominal camera rate (Hz), ball radius (mm) and
  mass (kg), percept radius (mm), pose (mm, rad) and competition type.
  Diagnostics default to off. Drain stderr separately when enabled.

## RGB stream

The Touchline runner requests `--protocol touchline-v1` and waits for
`READY touchline-v1\n`. This confirms the executable supports the matching
heading, MField and perception contracts. Existing clients that omit this
option still receive `READY\n`. Write one ASCII header terminated by LF and
the optional image payload to stdin, flush, then read one `JOINTS` line.
Keep stderr separate for diagnostics. Close stdin at a frame boundary and
wait for exit code 0. An invalid request terminates the controller with an
error on stderr.

Advance the step by one and source time by **10 ms** per request. Starting
at `0 0` is supported. `--camera-hz` sets the nominal rate in `CameraInfo`
(integer 1–100, default 30). The simulator schedules images. At 20 Hz send
frames on steps 0, 5, 10 and so on. At 30 Hz a valid schedule starts at
0, 4, 7, 10. Motion runs every step. On an image step Color and Cognition
run after Motion, so a new motion request first affects a later step.
Cognition fields retain their previous values between images.

### STEP header and payload

The header has 105 whitespace-separated tokens. Indices are zero-based and
ranges include both ends. All vector entries must be finite.

| Tokens | Value |
| --- | --- |
| 0–2 | `STEP`, step, source time in ms |
| 3–6 | Game state (0 initial, 1 ready, 2 set, 3 playing, 4 finished), kicking team ID (0 for none), seconds remaining, own GameController penalty code (0 for none) |
| 7–8 | Width and height, either `544 448` or `0 0` |
| 9–12 | `fx fy cx cy` in pixels |
| 13–15 | Camera center in robot-relative ground coordinates, in mm |
| 16–24 | Row-major 3×3 rotation from camera to robot-relative ground coordinates |
| 25–27 | `0 0 -1` in RGB mode. No ball observation is injected. |
| 28–29 | Left and right nonnegative foot forces, reserved and unused by this provider |
| 30–38 | Acceleration in m/s², gyro in rad/s, roll/pitch/yaw in rad (three values each) |
| 39–60 | Joint angles in rad |
| 61–82 | Joint velocities in rad/s |
| 83–104 | Joint torques in N·m |

Send torso angles in ZYX order of composition, `Rz(yaw) Ry(pitch) Rx(roll)`,
with **roll, pitch, yaw** in the header. Prefer local yaw starting at zero.
The executable subtracts the first accepted STEP yaw modulo 2π before
passing data to Motion. This also accepts world headings with a constant
initial offset. The reference is the first motion sample even when the
first image arrives later. Startup uses a synthetic zero-yaw sample
before `READY` and keeps its timestamp earlier than the first STEP.

Use a continuous Euler branch through vertical pitch. At ±π/2 hold the
previous yaw (zero on the first sample) and encode the remaining rotation
in roll. When the torso returns within 45° of vertical, use the projected
forward axis to resolve equivalent ZYX representations. This preserves the
full IMU orientation, including a recovery facing the opposite direction.

For planar odometry, coupled roll and yaw near vertical pitch can look like
a large turn even when the torso barely rotates. At 45° of torso tilt or
more, the simulator tracks the twist of each relative rotation around the
ground Z axis. It applies this heading via the Motion preview offset.
It resumes the projected forward heading once the tilt is below 45° and
the preceding Motion frame has reported upright. Briefly crossing the
angle threshold while picked up does not end tilt tracking. The native
preview still defers turns while falling or fallen.

The ground frame uses the soles’ midpoint in XY projected onto the rendered
pitch plane, with +X forward, +Y left and +Z up. Remove the torso's twist
about the vertical for the camera transform. A pixel `(u,v)` defines the camera ray
`(1, (cx-u)/fx, (cy-v)/fy)`. Rotate that vector into the ground frame.
On image steps use positive focal lengths and append **487,424 raw bytes**
of packed YUYV (`Y0 U Y1 V` per adjacent pixel pair) in top-to-bottom row
order immediately after LF. There is no trailing delimiter. On other
steps retain the numeric placeholders and send no image bytes.

### JOINTS reply

| Tokens | Value |
| --- | --- |
| 0–2 | `JOINTS`, echoed step and source time |
| 3–6 | Requested motion, executed phase, last seen ms, last kick ms |
| 7–10 | Ball percept (0 unseen, 1 seen, 2 guessed), relative X and Y in metres, cognition time in ms |
| 11–32 | Target angles in rad |
| 33–54 | Normalized stiffness in [0, 1] |
| 55–76 | Proportional gains, already scaled by stiffness |
| 77–98 | Derivative gains, already scaled by stiffness |
| 99–120 | Torque limits in N·m |

Timestamps use the source clock and `-1` for unavailable values. All joint
arrays share the [B-Human joint order](../../Libs/RobotParts/Joints.h) with
the T1 waist omitted. Begin with head yaw and pitch. For the left arm then
right arm use shoulder pitch, shoulder roll, elbow pitch, elbow yaw. For
the left leg then right leg use hip pitch, hip roll, hip yaw, knee pitch,
ankle pitch, ankle roll.
