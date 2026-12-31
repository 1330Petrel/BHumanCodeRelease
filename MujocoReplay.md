# MuJoCo 图像上的 B-Human 视觉回放

该入口通过 TSV/YUYV provider 驱动 `RobotBallPerceptor`、544 ONNX 模型与原生 NMS/尺寸门控，支持离线球感知和实时球感知。

## 构建与静态检查

本机使用 Apple Clang、CMake Unix Makefiles、ONNX Runtime 1.22.0；沿用已经初始化的 SimRobot/Eigen 等子模块和 `Util/onnxruntime/lib/macOS`。已有环境配置见父目录 `.setup/README.md`。从 BHumanCodeRelease 根目录运行：

```sh
cmake -S Make/CMake -B Build/macOS/CMake/Develop -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Develop
cmake --build Build/macOS/CMake/Develop --target MujocoReplay CheckThreads -j 6
DYLD_LIBRARY_PATH="$PWD/Util/onnxruntime/lib/macOS" Build/macOS/CheckThreads/Develop/CheckThreads "$PWD/Config/Scenarios/MujocoReplay/threads.cfg"
```

本次已在 macOS ARM64 构建与实跑。Linux 可使用仓库原 `Make/Linux/generate`，然后在对应 Linux CMake 目录构建 `MujocoReplay`；Linux 本轮未验收。Python 运行器可通过 `--binary` 指定其他平台的二进制路径。

## 一条命令导出并回放

从同级 robocup_mujoco 根目录执行（输出目录应为新的目录）：

```sh
/opt/miniconda3/envs/robocup_mujoco/bin/python -m mujoco_runtime.bhuman_replay --capture ../.setup/logs/week10-detector-dataset/capture --output ../.setup/logs/my-bhuman-replay --bhuman-root ../BHumanCodeRelease
```

输入是 native capture 的 `manifest.json`、`frames.jsonl` 和 RGB PNG。运行器用 B-Human 的整数全范围 RGB→YUV 系数，成对平均 U/V，输出 `{Y0,U,Y1,V}`。`CameraImage.width` 为像素对数272，`CameraInfo.width` 为真实像素数544。TSV 每行包含时间、宽高、fx/fy/cx/cy、3×3旋转、平移和球半径（mm）、YUYV相对路径。光学右/下/前转换为 B-Human 前/左/上；矩阵原点是机器人地面投影，保留真实相机高度。

跨 world reset 保留原采集间隔并映射为单调非零 FrameInfo；原始 `frame_id/reset_id/capture_time_ns` 保存在 `frame_keys.jsonl`。不依赖重新渲染或隐藏球真值来生成检测。

输出 `results.jsonl` 每输入帧一行：帧键、`available`、最终球观测 `detections`、post-NMS门控前 `candidates`、原生 BallPercept。框为 `xyxy`，最终球框由中心和半径构造；最终置信度为空，因为 BallPercept 不提供该字段。`latency_ms` 包含预处理、推理、解码/NMS与可选张量指纹，排除初始化、文件传输及最终尺寸门控。

每帧记录 YUYV SHA-256、输入 float 张量和原始 ONNX 输出 FNV-1a64；`run_info.json` 固定模型、二进制、源码、配置哈希。相同入口重复运行只验证确定性，不能称为与原 SimRobot 图的迁移等价。

## 实时输入

给同一原生入口追加 `--live`。每台机器人使用独立进程、manifest 和结果文件。生产者先写完一张 YUYV，再追加以换行结束的 TSV 行。程序在启动后等待最多 10 秒，以首行相机分辨率选择模型。后续行的时间戳使用递增的无符号毫秒值，生产者以时间戳匹配原始 RGB 和相机位姿。`SIGINT` 或 `SIGTERM` 结束进程。

结果文件在启动时清空，此后为每个处理完的输入帧追加一行 JSON，包括 `notSeen`。`timestamp` 是同帧 TSV 时间戳，`frame` 是从零开始的行编号（跳过注释），`width` 和 `height` 以像素为单位，`latency_ms` 记录模块执行时间。消费端只读取完整行，并以原始采集时间判断帧龄。

`BH_ONNX_THREADS` 控制 ONNX 进程池。默认使用 2 个 intra-op 线程和 1 个 inter-op 线程，关闭自旋等待。实验开关 `BHUMAN_REPLAY_BALL_RADIUS_FACTOR` 控制球框半径与同帧相机投影半径的允许偏差，基线为 `0.5`，额外允许 2 像素。可将其用于同一输入上的尺寸门控消融。

## RGB 与里程计的离线建模

给 Python 回放入口加 `--modeling`，使用 `Config/Scenarios/MujocoReplay/modeling.cfg` 运行 B-Human 的 Color 和 Cognition 线程。Color 从 RGB 提取球和场地特征，Cognition 使用原生 `BallPerceptFilter`、`BallStateEstimator`、`SelfLocator` 和 `FieldBallProvider`。每帧的 Cognition 完成后再推进回放，使下一帧的场线处理拿到上一帧估计的位姿。评估用的世界位置记录在独立数据里。

相机架回放需要同一机器人、同一次重置周期，且时间戳严格递增。建模 TSV 在 `yuyv_file` 后追加 `odometry_x_mm odometry_y_mm odometry_yaw_rad body_yaw_rate_rad_s`。里程计是采图时刻的累积运动，初始位置和方向在自己的坐标原点。优先提供逐帧的 `odometry_xy_mm_yaw_rad` 和 `body_yaw_rate_rad_s`。Python 在缺少对应传感器记录时计算理想里程计及角速度，并在帧记录标注来源。场线采用与 B-Human 地图一致的 HSL 2026 M 场。B-Human 使用 K1 的球阻力先验，球半径以输入为准；仿真球的实测减速度作为独立对照。

输出 `native_modeling.jsonl` 与原始 `native_ball_percepts.jsonl` 用时间戳一一对齐，记录滤波采纳次数、相对球位、速度、预测落点、可用场地特征数、估计位姿、位姿质量和输入里程计。推荐同时检查球跟踪和世界位姿误差，场地特征不足时定位会留在初始假设。此入口用于无足部触球的相机架记录，结果用于检查感知和估计。

```sh
DYLD_LIBRARY_PATH="$PWD/Util/onnxruntime/lib/macOS" Build/macOS/CheckThreads/Develop/CheckThreads "$PWD/Config/Scenarios/MujocoReplay/modeling.cfg"
DYLD_LIBRARY_PATH="$PWD/Util/onnxruntime/lib/macOS" Build/macOS/MujocoReplay/Develop/MujocoReplay --threads "$PWD/Config/Scenarios/MujocoReplay/modeling.cfg" --manifest /path/to/manifest.tsv --output /path/to/percepts.jsonl --modeling-output /path/to/estimates.jsonl
```

## SimRobot 的 K1 控制参考

`RobotVision.ros3` 运行带 RGB 的原生 K1 模块图。它用标准 K1 场景和运控，在模拟物理中独立检查 `robot5` 触球及随后球进入指定区域。`simulation:visionTrace` 打印第一视角帧、场地特征、球跟踪、姿态估计、步行请求和关节反馈。该场景的相机和物理均由 SimRobot 提供。

```sh
cmake --build Build/macOS/CMake/Develop --target SimulatedRobot -j 6
DYLD_LIBRARY_PATH="$PWD/Util/onnxruntime/lib/macOS" Build/macOS/SimRobot/Develop/SimRobot.app/Contents/MacOS/SimRobot -noWindow "$PWD/Config/Scenes/K1/RobotVision.ros3"
```

## 近似与失败处理

球检测 `threads.cfg` 使用空自身轮廓、无效 FieldBoundary、默认球衣分类和 1 mm² 几何协方差。建模 `modeling.cfg` 使用原生场地边界、颜色扫描和协方差模块，同时保留空自身轮廓。两种回放按输入采用实际相机及球半径，球尺寸门控与原模型阈值均执行。

缺输入、少输出或部分失败返回非零；正常结束必须输入数、提供帧数、输出数完全一致。缺第96帧的负例已验证返回1，保留前95帧且不重复旧观测。Headless Debug 有有效控制台接收端，错误不会访问 SimRobot 的空 GUI 接收端。
