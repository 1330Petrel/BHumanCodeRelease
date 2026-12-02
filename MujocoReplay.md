# MuJoCo 原生球检测回放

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

## 近似与失败处理

当前 replay 明确使用空 T2 自身轮廓、无效 FieldBoundary（关闭该门控）、不分类球衣、1 mm²几何协方差；Settings 使用 K1，实际相机和100 mm球半径来自 T2 编译场景。这些近似不代表完整原生模块图已等价；球尺寸门控与原模型阈值实际执行。

缺输入、少输出或部分失败返回非零；正常结束必须输入数、提供帧数、输出数完全一致。缺第96帧的负例已验证返回1，保留前95帧且不重复旧观测。Headless Debug 有有效控制台接收端，错误不会访问 SimRobot 的空 GUI 接收端。
