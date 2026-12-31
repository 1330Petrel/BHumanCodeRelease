# Native K1 simulation bridge

`MujocoK1` drives the native Motion, Color and Cognition graph on a 10 ms simulator clock. One process owns one robot and reset epoch. The executable accepts pipe and shared-memory images. Only the camera transport changes. For an isolated detection or tracking comparison use [camera replay](MujocoReplay.md).

## Run and verify

Configure the headless project as described in [the build instructions](MujocoReplay.md#build-and-check). On macOS, run these commands from the checkout root. Use a fresh external directory for each test.

~~~sh
cmake --build Build/macOS/CMake/Develop --target MujocoK1 -j 6
k1="$PWD/Build/macOS/MujocoK1/Develop/MujocoK1"
python3 Util/MujocoTests/transport.py --binary "$k1" --config "$PWD/Config" \
  --output "$(mktemp -d)/transport"
~~~

For a host session pass `--root PATH` pointing at a directory containing Config. Keep model caches private to the run. Select `--team`, `--opponent-team`, `--side blue|red`, `--player`, `--players` and optionally comma-separated `--active-players` and `--opponent-active-players`. The active home list must include the current shirt number. Keep the same roster, seed (`--seed`), model files and configuration across transport comparisons.

The default location is LField. Select `--location BeijingSim` for the 22 × 14 m simulation with 80 mm markings. The near penalty-area corners are at (±6, ±4) m. The goal front axes lie at x = ±11 m, y = ±1.55 m. A 50 mm tube radius gives 3 m clear width and 1.5 m clear height. Replace starting priors with the actual lineup. Check both line and post coordinates before interpreting localization differences.

## Protocol

Messages start with a space-separated ASCII line terminated by LF. Send any pixel data immediately after the line. Read only protocol records on stdout. Diagnostics go to stderr.

|Header before the common fields|Effect|
|---|---|
|`STEP step source_ms`|Advance Motion, optionally process a synchronous observation at this tick.|
|`STEP_ASYNC step source_ms capture_ms`|Advance Motion with a delayed observation and wait for Cognition.|
|`STEP_PIPE step source_ms capture_ms`|Advance Motion with an observation, allowing a previous completed result in the reply.|
|`OBS step source_ms capture_ms`|Submit a YUYV image against the latest committed Motion tick.|
|`OBS_RGB step source_ms capture_ms chroma420`|Submit RGB8 against that tick using a pipe or the inherited slot.|

Start at step 0 and source time 0. Each Motion tick adds one step and 10 ms. Capture times must increase strictly and never exceed the source time. Internally, timestamps start at 100001 ms. The standalone line `DRAIN` waits for pending Cognition and replies on the latest Motion key. It has no common fields and advances no clock.

Append the following fields in order.

1. Game state, kicking team, seconds remaining and penalty.
2. Width, height, fx, fy, cx and cy in pixels. The next three numbers give camera position in robot coordinates in mm. Nine row-major numbers rotate camera axes into robot axes (forward, left, up).
3. Ball x and y in metres and a marker (−1 absent, 0 missed, 1 seen). Use `--vision rgb` with marker −1 for native perception. `external` replaces the ball observation. `geometry` also bypasses native robot perception. Reserve geometry for diagnostic controls. Do not send reference truth to a policy. A 0 × 0 observation has no payload and marks camera geometry invalid.
4. Left and right foot loads, three accelerations in m/s², three angular velocities in rad/s, then roll, pitch and yaw in radians for Rz Ry Rx. Finish with three arrays of 22 joint positions, velocities and torques in joint enum order omitting waistYaw.

YUYV is 544 × 448 × 2 bytes, RGB is 544 × 448 × 3 bytes. Both are tightly packed top row first. Chroma flag 0 averages adjacent horizontal pixels. Flag 1 averages each 2 × 2 block and reuses its chroma on the second row. Preserve the integer coefficients, clipping and rounding in [the converter](Src/Apps/MujocoK1/RgbToYuyv.h).

|Environment and arguments|Handshake|
|---|---|
|Default|`READY`|
|`BH_K1_CAMERA_EVENT_READY=1`|`READY OBS`|
|`BH_K1_CAMERA_EVENT_READY=rgb`|`READY OBS RGB`|
|Same plus `--obs-rgb-fd N`|`READY OBS RGB SHM`|

The inherited regular file must have exactly 731136 bytes. Write one RGB frame at offset zero before sending the header. There is no slot header and no pipe image for shared RGB. The reader owns its packed copy before emitting `ACCEPTED step source_ms capture_ms`. Only then may the writer overwrite the slot. Keep at most one outstanding observation until a matching cognition time is visible in a reply.

`JOINTS step source_ms requested_motion executed_phase last_seen_ms last_kick_ms ball_status x_m y_m cognition_ms` is followed by five 22-element arrays of angles, stiffness, kp, kd and maximum torque. Unknown times are −1. Validate all 121 fields. End with DRAIN to read the final result.

## Timing diagnostics

Enable `BH_K1_TIMING=1` for stage timings and the actual motion samples consumed by Color and Cognition. Simulated exposures select the latest available tick at or before capture. Outside the history window they clamp to the endpoint. Exclude both `motion_in_window=false` and `cognition_motion_in_window=false` from exact alignment analyses. Compare receipt time, cognition completion and the first Motion read separately. `BH_K1_SHM_HASH=1` adds diagnostic hashes for packed pixels. Neither a hash nor an acceptance receipt measures a detection.
