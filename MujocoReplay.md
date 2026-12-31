# Headless camera replay

`MujocoReplay` reads a calibrated frame manifest and runs native modules. Use the one-thread graph to compare pixels, detector tensors, candidate ordering and final percepts. Use the two-thread graph to follow perception through localization, ball filtering and tracking. The latter includes posture and odometry assumptions. Neither graph runs Motion or establishes an interception success rate.

## Build and check

Build from a writable checkout with the submodules, ONNX Runtime for the host and the requested model installed. The example uses Apple silicon and an isolated checkout. CMake writes products under the source tree and may rebuild the model cache. Give parallel runs separate writable configurations and caches.

~~~sh
build=Build/macOS/CMake/Develop
cmake -S Make/CMake -B "$build" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Develop -DMINIMAL_PROJECT=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON
cmake --build "$build" --target CheckThreads Tests MujocoReplay -j 6
export DYLD_LIBRARY_PATH="$PWD/Util/onnxruntime/lib/macOS"
tools="$PWD/Build/macOS"
replay="$tools/MujocoReplay/Develop/MujocoReplay"
graphs="$PWD/Config/Scenarios/MujocoReplay"
for graph in threads modeling; do
  "$tools/CheckThreads/Develop/CheckThreads" "$graphs/$graph.cfg"
done
"$tools/Tests/Develop/Tests"
python3 Util/MujocoTests/replay.py --binary "$replay" --config "$PWD/Config"
~~~

Use a fresh result directory. Preserve the original exposure identity, time origin, manifest and input byte digests separately. Record the binary, effective configuration, backend, actual model and thread budget. From the root containing the intended `Config`, with `MANIFEST` set to a full manifest including odometry, run

~~~sh
out=$(mktemp -d)
export BH_ONNX_THREADS=2 BHUMAN_REPLAY_SEED=1729
BHUMAN_REPLAY_CANDIDATES="$out/raw.jsonl" "$replay" \
  --threads "$graphs/threads.cfg" --manifest "$MANIFEST" \
  --frame-delay-ms 0 --output "$out/color.jsonl"
BHUMAN_REPLAY_CANDIDATES="$out/tracked-raw.jsonl" "$replay" \
  --threads "$graphs/modeling.cfg" --manifest "$MANIFEST" \
  --frame-delay-ms 0 --output "$out/percepts.jsonl" --modeling-output "$out/estimates.jsonl"
~~~

## Frames and time

Each non-comment row is whitespace delimited. Blank lines and lines starting with `#` are ignored.

~~~text
timestamp_ms width_pairs height fx fy cx cy r00 r01 r02 r10 r11 r12 r20 r21 r22 tx ty tz radius image [odom_x odom_y odom_yaw yaw_rate [received_ns]]
~~~

- The first column is a **positive**, strictly increasing unsigned millisecond stamp. Keep one reset epoch per process. Reject collisions when converting from nanoseconds. The modeling graph needs a first stamp above 10 ms for its EC image. The optional receive time does not drive replay.
- Use 272 pairs × 448 rows or 320 pairs × 480 rows throughout a run. Rows start at the top. Each pair occupies four bytes `Y0 U Y1 V`. Write a complete, tightly packed file before publishing its row. Paths resolve beside the manifest and must contain no whitespace.
- Focal lengths and the principal point are in pixels. Supply the row-major camera-to-robot rotation in B-Human axes (forward, left, up), translation and physical radius in mm. Modeling also requires cumulative odometry in mm and radians plus torso yaw rate in rad/s. Keep any simulated reference information out of policy inputs.
- The graph directory precedes normal configuration search paths. The program prints the effective order. Rotations must be proper, orthonormal matrices. Reflections and scaled camera axes are rejected. The detector loads `Config/NeuralNets/RobotBallPerceptor/ball_robot_<width>.onnx` under the effective B-Human root. A separate thread file alone cannot select that model.
- `--frame-delay-ms` sets offline pacing without rewriting configuration. The provider default is 33 ms. `--live` uses a growing manifest with newline-committed rows and accepts an empty pre-opened output. SIGINT or SIGTERM requests a drain. Finish writing first. Partial final rows are errors. Live operation supports only one thread. Do not reuse file names between input, percepts, summary, estimates or diagnostics.

## Evidence and limits

The single-thread graph supplies an empty body contour, simplified measurements and a placeholder field boundary. Modeling runs field perception and measurement covariance, feeds Cognition one frame at a time and waits for its reply. It still uses an empty contour and a simulated standing robot. `--simulated` selects simulated-robot mode with the current player active. Log replay alone accepts an experimental nonnegative `BHUMAN_REPLAY_BALL_RADIUS_FACTOR`. The optional decimal seed applies once to Cognition. It does not fix every source of platform variation.

Read the ordered JSON lines and verify every expected key. Percepts carry frame index, `timestamp`, pixel dimensions, status, center and radius in image pixels and on the field in mm. Optional candidate diagnostics use `timestamp_ms`, FNV-1a over native float bytes of the input and raw output before decoding, and class, confidence and xyxy boxes after class-wise suppression but before geometry gates. Compare execution times separately. The summary beside the output (`.summary.json`) describes the final offline frame or the first live frame. Estimates add accepted measurement count, last-seen time, position, velocity (mm/s), stop point, field feature counts, pose, quality and odometry. Reject partial files on any nonzero exit.

For native instrumentation configure `MUJOCO_REPLAY_OBSERVER` with a source implementing the two callbacks in [MicroObserver.h](Src/Apps/MujocoReplay/MicroObserver.h). Build `MujocoReplayObserver` with a graph providing the listed representations. The recorder receives the Color blackboard. The reporter writes an opening JSON object and its fields with a trailing comma before the standard estimate. Optional `MUJOCO_CACHE_AUDIT` and `MUJOCO_BALL_PHYSICS` source files supply their own entry points for `cache_audit` and `ball_physics`. All three targets use the configured toolchain.

### Separating perception and estimation

Record the exact revision, model digest, camera keys, thread graph and seed. Use `7bc63dc2` as the pre-estimator reference on this branch. Starting at `3b75f45c`, buffered measurement covariances rotate with odometry, travel ends at rest and rolling uncertainty uses the friction Jacobian. This changes the Kalman gain even on trajectories that never stop. Later revisions also reject missing or stale prior measurements and retain collision history at rest.

For a visual comparison, match the input tensor and raw network output first. Compare candidate order, then percepts, then accepted measurements. Equal class scores retain model grid order. Compare estimated position, velocity and stopping point only between explicitly named estimator revisions with the same observations. A difference between estimates alone does not establish accuracy.
