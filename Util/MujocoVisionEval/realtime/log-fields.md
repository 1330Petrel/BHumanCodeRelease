# 实时复验日志字段约定（供队友按此采集）

所有日志为 JSON Lines（每行一个 JSON 对象）。字段统一命名，单位固定，所有时间使用
纳秒单调时钟（`*_ns`），与 `capture_time_ns` 对齐。机器人用 `robot_id` 标识。

## 1. 相机/采集日志（每帧 RGB 一行）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `robot_id` | string | 机器人 ID |
| `kind` | "camera" | 固定值 |
| `frame_key` | string | 全局唯一帧键，如 `reset=0/frame=00001234` |
| `seq` | int | 该机器人采集序号（连续，用于找缺帧） |
| `capture_time_ns` | int | 曝光/采集完成时刻（单调纳秒） |
| `publish_time_ns` | int | RGB 发布到 ROS 时刻 |
| `image_width` / `image_height` | int | 实际输入图像尺寸（反缩放核对用） |

## 2. 模型推理日志（每次 ONNX 推理一行）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `robot_id` | string | 机器人 ID |
| `kind` | "model" | 固定值 |
| `frame_key` | string | 对应输入帧键 |
| `submit_time_ns` | int | 推理提交时刻 |
| `complete_time_ns` | int | 推理完成时刻 |
| `latency_ms` | float | `complete - submit`，毫秒 |
| `decode_scale_sx` / `decode_scale_sy` | float | 网络坐标回原始图的缩放（config-input-rescale 核对） |
| `detections` | array | `[{label, confidence, bbox:[x1,y1,x2,y2]}]`，NMS 后输出 |

## 3. ROS 检测发布日志（每次发布一行）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `robot_id` | string | 机器人 ID |
| `kind` | "detection" | 固定值 |
| `frame_key` | string | 产生该检测的帧键 |
| `detect_time_ns` | int | 检测完成时刻 |
| `publish_time_ns` | int | 检测结果发布时刻 |
| `objects` | array | `[{label, confidence, position:[x,y,z], bbox}]`（机器人坐标系） |

## 4. Brain 决策日志（每次球源决策一行）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `robot_id` | string | 机器人 ID |
| `kind` | "brain" | 固定值 |
| `time_ns` | int | 决策时刻 |
| `ball_source` | string | 实际使用的球源：`camera`/`teammate`/`memory`/`none` |
| `ball_xy_m` | array | 决策使用的球 XY（机器人坐标系，米） |
| `used_obs_time_ns` | int | 被该决策使用的观测的采集时刻（无则空） |
| `used_obs_epoch` | int | 被使用观测所属 epoch（reset 计数） |

## 5. 系统/时间轴

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `kind` | "system" | 固定值 |
| `robot_id` | string | 机器人 ID |
| `epoch` | int | 新 session/reset 时递增（用于清空历史与旧 epoch 判定） |
| `time_ns` | int | 事件时刻 |
| `event` | string | `reset`/`shutdown`/`field_switch` |

## 指标定义（分析脚本按此计算）

- **RGB FPS**：`(最后一个 capture 序号 - 第一个 + 1) / 墙钟时长`，按 `robot_id` 分桶。
- **模型输出率**：`complete_time_ns` 落在测量窗内的 `kind=model` 行数 / 墙钟秒。
- **ROS 检测率**：`publish_time_ns` 落在测量窗内的 `kind=detection` 行数 / 墙钟秒。
- **观测帧龄（age）**：对 `kind=brain` 且 `ball_source=camera` 的行，`age = time_ns - used_obs_time_ns`。
- **缺帧**：`kind=camera` 行按 `seq` 的间隙；或 `capture_time_ns` 间隔超过 2×中位帧周期。
- **过期**：`age > 配置的最大观测龄`（默认 100 ms）仍被 Brain 使用，计数为过期复用。
- **丢球后重新发现**：连续 `ball_source=none/memory`（或 camera 无球）的帧数，到再次 `camera` 有球。
- **Brain 实际球源**：`ball_source` 计数分布（逐机器人）。
