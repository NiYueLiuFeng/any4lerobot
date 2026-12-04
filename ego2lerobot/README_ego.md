# Ego 数据读取实现指南

本文说明在 `ego2lerobot` 中接入一种**新的 ego 数据格式**需要做什么，重点回答两个问题：

1. 数据字段映射（`features` / `source` / `transforms`）怎么配置；
2. 现有 reader 无法覆盖的数据格式（尤其是**一个 episode 由多个零散文件组成**）如何接入。

先给结论：

| 数据情况 | 只改 YAML | 新写 Reader | 改 discovery / worker |
|---|---|---|---|
| 容器还是 h5，只是 dataset 路径不同 | ✅ | ❌ | ❌ |
| 容器还是 mcap，只是 topic / field 不同 | ✅ | ❌ | ❌ |
| 尚无 reader 的格式或布局：csv、parquet、目录散文件、私有二进制等 | 部分 | ✅ 必须 | 通常要改文件发现粒度 |
| 一个文件里含多个 episode | 部分 | ✅ | ✅ 需要自定义 worker（当前 worker 每题只 `save_episode()` 一次） |

核心分工是固定的：

```text
原始文件/目录
   │
   ▼
Reader（唯一懂格式的层）          readers/*.py
   │  iter_frames() -> 每帧一个 dict
   ▼
Mapping（只懂字段名，不懂格式）   mapping/config.py + YAML
   │  features / task / transforms
   ▼
LeRobotDataset.add_frame()       convert/worker.py
   │
   ▼
每个 task 一个 LeRobot 数据集 + _SUCCESS
```

**Mapping 层完全不知道文件格式**，所以“怎么把 csv 某一列读成向量”无法只靠 YAML 表达；现有后端无法覆盖时，需要新增 `EpisodeReader` 子类。

## 安装依赖

建议使用独立 Python 3.12 环境，在仓库根目录执行：

```bash
python -m pip install -r ego2lerobot/requirements.txt
# 按输入格式选装：
python -m pip install h5py==3.16.0                  # HDF5
python -m pip install mcap-ros2-support==0.6.0      # MCAP ROS 2
python -m pip install mcap==1.2.2 mcap-protobuf-support==0.5.3 av zstandard  # Gen-HumanEgo
```

核心清单包含 LeRobot 0.6.0 的 dataset 扩展、Ray 和 Zarr；间接依赖由 pip 安装。MCAP 使用替代解码器时可选装 `rosbags`。视频拼接需系统提供 `ffmpeg` / `ffprobe`；CPU 环境可在安装命令后加 `--extra-index-url https://download.pytorch.org/whl/cpu`。

---

## 1. 字段映射配置

映射配置就是 pipeline YAML 里的 `features` / `task`（以及 `fps`、`robot_type`）。加载入口是 `mapping/config.py:132` 的 `MappingConfig`，实际解析 `features` 的是 `_parse_feature()`（`mapping/config.py:214`）。

### 1.1 完整骨架

```yaml
version: 1
repo_id: ego/my_dataset              # 输出数据集的 repo_id
output_root: /data/lerobot/my_ego    # 每个 task 的输出根目录
fps: 30                              # LeRobot 时间轴按此常量生成
robot_type: ego

# task 是 LeRobot 的 metadata 字段，不是 feature
task:
  source: attrs.instruction          # 每帧记录里的路径
  default: ego manipulation          # 找不到时用这个常量

features:
  observation.state:
    dtype: float32
    shape: [7]
    source: proprio.qpos             # reader 输出的 key
    # 每个维度的含义，写入 LeRobot 的 names 元信息
    key_name: [x, y, z, qx, qy, qz, qw]

  action:
    dtype: float32
    shape: [7]
    source: [proprio.cmd, action]    # 候选列表：第一个存在的胜出
    required: false

  observation.images.head:
    dtype: image
    shape: [480, 640, 3]
    source: cameras.head
    transforms:
      - op: as_image
        dtype: uint8
        channel_order: HWC

  observation.images.wrist:
    dtype: image
    shape: [480, 640, 3]
    source: cameras.wrist
    transforms:
      - op: as_image
        dtype: uint8
        channel_order: CHW           # 源数据是 CHW 时

reader:
  # 见第 2 节；不同格式的 reader 配置项不同
  type: h5
  arrays:
    proprio.qpos: /observations/qpos
    proprio.cmd: /action
    cameras.head: /observations/images/head

writer:
  use_videos: false
  image_writer_threads: 2

# 每个 episode 一行的普通元数据，写进 meta/episodes/*.parquet（见 1.7）
# 相机内外参不写在这里，统一使用下方的 calibration（见 1.9）
episode_metadata:
  operator_id:
    source: attrs.operator_id        # 缺失时跳过这一列
```

`PipelineConfig` 允许的顶层键是固定的（`config.py:48`）：
`version`、`fps`、`robot_type`、`task`、`features`、`reader`、`repo_id`、`output_root`、`writer`、`aggregate`、`calibration`、`episode_metadata`。
多写一个未知键会直接报错，这是有意的严格校验。

### 1.2 `features` 的每个字段

`features` 的 key 就是**最终写进 LeRobot 的列名**。常用命名：

| key | 含义 |
|---|---|
| `observation.state` | 本体状态 |
| `action` | 动作（ego 数据没有 action 时需要构造，见 1.6） |
| `observation.images.<camera>` | 图像/视频特征，LeRobot 依赖这个前缀识别相机 |
| 其它自定义列 | 会作为普通列写入 |

每个 feature 支持：

| 键 | 必填 | 说明 |
|---|---|---|
| `dtype` | ✅ | NumPy dtype（`float32`、`int64`、`uint8`…）或特殊值 `image` / `video` / `string` |
| `shape` | 建议 | 单帧形状（**不含时间维**），如 `[7]`、`[480, 640, 3]`；LeRobot 会逐帧校验 |
| `source` | 二选一 | 在 reader 产出的 record 里查找的路径：字符串、候选列表，或 `{source, transforms}` 条目列表 |
| `sources` | 二选一 | `source` 的别名，等价写法 |
| `default` | 可选 | 所有 `source` 都找不到时使用的常量 |
| `required` | 可选 | 默认 `true`；设为 `false` 时缺失会得到 `None` 而不是报错 |
| `transforms` | 可选 | 按顺序应用的变换列表；作用于 `combine` 之后的结果（per-source 变换写在 `sources` 条目里） |
| `names` | 可选 | 维度名元信息，原样写入 LeRobot feature（不做校验） |
| `key_name` | 可选 | 每个维度的含义，如 `[left_x, left_y, left_z]`；按 `shape` 校验并展开后写入 LeRobot 的 `names` |
| `combine` | 可选 | `first`（默认，候选里第一个存在的胜出）或 `concat`（按声明顺序拼接所有 `sources`） |
| `lookahead` | 可选 | 非负整数，默认 `0`；`1` 表示源值取自下一帧（`action[t] = state[t+1]`），到结尾钳制到最后一帧 |

转换会在 `meta/info.json` 的对应 feature 中保留 `source` / `sources` 声明的字段名：单来源写字符串，多来源写列表，保留顺序和重复项；聚合沿用输入的来源定义。这里记录 reader 输出字段的声明来源，不包含变换或逐帧命中结果；无来源的常量及自动生成字段不补造 `source`。仅对新产物生效，已有完成输出不会自动回填。

约束（加载期就会校验）：

- `dtype` 必须在允许集合内；`shape` 必须是正整数列表；
- 既没有 `source` 也没有 `default` 且 `required: true` 的 feature 会被拒绝；
- `source` 和 `sources` 不要同时写；
- `key_name` 必须与 `shape` 匹配：数值特征每个元素一个名字（`[21, 3]` 需要 63 个），
  图像/视频特征每个轴一个名字（如 `[height, width, channels]`）；嵌套列表按行优先展开；
- `key_name` 与 `names` 不要同时写（前者会校验并展平，后者原样透传）；
- `sources` 的每一项必须是字符串或 `{source, transforms}`；映射条目只允许这两个键；
- per-source `transforms` 不能使用 `state_to_action`，时序指令只能写在 feature 级 `transforms`；
- `combine: concat` 必须至少有一个 `source`，且不能同时使用 `default`；
- `lookahead` 必须是非负整数（`true`/`"1"` 都不接受）；
- feature 名不能为空。

#### concat 时对每个 source 单独变换

`combine: concat` 时，`sources` 的每一项可以带自己的 `transforms`，在拼接前执行：

```yaml
action:
  dtype: float32
  shape: [14]
  combine: concat
  sources:
    - source: obs.ee_pose_left
      transforms:
        - {op: astype, dtype: float32}
    - source: obs.ee_pose_right
      transforms:
        - {op: reshape, shape: [7]}
        - {op: astype, dtype: float32}
  # 仍然作用于 concat 之后的结果
  transforms:
    - op: state_to_action
    - {op: astype, dtype: float32}
```

执行顺序：

```text
每个 source 查值 → per-source transforms → atleast_1d → concat(axis=0) → feature.transforms
```

- 每个 source 可以写不同的变换；
- 同一个 source 可以在 `sources` 里出现多次，并分别做不同的 `slice`/`reshape`；
- 纯字符串写法 `sources: [a, b]` 完全兼容；
- `combine: first` 时只执行最终选中那个 source 的 transforms；
- 拼接固定按 `axis=0`，per-source 的 `reshape` 要产生能拼接的形状（两个 `[21, 3]` → `[42, 3]`，两个 `[7]` → `[14]`）。

### 1.3 `source` 的解析规则

实现见 `_lookup()`（`mapping/config.py:324`），按以下顺序解析：

1. **字面 key 优先**：如果 record 直接有 `{"proprio.qpos": ...}`，直接命中。
   因此 reader 推荐输出扁平的点号 key，映射无需嵌套结构。
2. 否则按 `.` 逐层下钻：dict 用 key，list/tuple 用整数下标。
3. 最后回退到对象属性（适配轻量对象/h5 attrs 命名空间）。

示例：

```yaml
source: attrs.instruction        # record["attrs"]["instruction"]
source: cameras.head.data        # record["cameras"]["head"]["data"]
source: [proprio.cmd, action]    # 候选：先试 proprio.cmd，再试 action
```

注意：

- **`None` 是合法值**，不会被当成“没找到”；只有完全不存在的路径才返回缺失哨兵。
- `required: false` 缺失时返回 `None`，但 LeRobot 的数值/图像列通常不接受 `None`。它主要用于诊断或确实允许空值的元数据列，不要给 `observation.state` / `action` 用。

### 1.4 `transforms` 变换清单

注册表在 `mapping/config.py:460`，解析在 `_parse_transform()`（`mapping/config.py:304`）。每一项写成字符串或 `{op: ..., 参数...}`。

| op | 参数 | 用途 |
|---|---|---|
| `identity` | — | 原样返回 |
| `astype` | `dtype` | 类型转换，最常用于把 reader 的 float64/int 转成声明的 dtype |
| `reshape` | `shape` | 重排形状 |
| `scale` | `factor`, `offset` | 线性变换：`x * factor + offset`，如毫米→米 |
| `clip` | `min`, `max` | 截断 |
| `slice` | `start`, `stop`, `step` | 取子向量，如只保留前 7 维 |
| `index` | `index` | 取单个元素或某一维 |
| `transpose` | `axes` | 轴置换 |
| `squeeze` | `axis` | 去长度为 1 的维 |
| `expand_dims` | `axis` | 加长度为 1 的维 |
| `to_bool` | — | 字符串/数值转 bool |
| `zeros_like` | `dtype`（默认 float32） | 生成与源值同形状的全零占位，如无真实动作时的 action |
| `to_string` | `default`（可选） | 转字符串；配置 default 时替换 None 或空白字符串 |
| `to_json` | — | 将结构化标注序列化为 JSON 字符串 |
| `as_image` | `dtype`, `channel_order` | 图像规范化：float 0~1 自动乘 255、裁剪、CHW→HWC、转 uint8 |
| `state_to_action` | `lookahead`（默认 1） | 时间型指令：源值取自下一帧（`action[t] = state[t+1]`），结尾钳制到最后一帧；由映射层解析，不能单独作用于单个值 |

典型写法：

```yaml
# 毫米转米
transforms:
  - op: scale
    factor: 0.001

# 只取第 0、1、2 维
transforms:
  - op: slice
    start: 0
    stop: 3

# 源图像是 CHW float32 [0,1]
transforms:
  - op: as_image
    dtype: uint8
    channel_order: CHW
```

变换按列表顺序执行；某个变换抛错时，报错会带上 feature 名和命中的 source，便于定位。

### 1.5 `task` 的写法

三种形式：

```yaml
task: ego manipulation                  # 常量
task:
  source: attrs.instruction             # 每 episode 的指令
  default: ego manipulation
task:
  source: [attrs.instruction, env.task_name]
  default: convert
```

`task` 会作为 `frame["task"]` 写入。`convert/worker.py:107-109` 会拒绝空字符串，所以 reader 要么每帧给出 `attrs.instruction`，要么配置里必须有非空 `default`。

### 1.6 关于 `action`

LeRobot 数据集要求有 `action`。ego 数据如果本身没有动作，需要在 reader 或映射阶段构造，常见策略：

- 下一帧状态（`state[t+1]`）；
- 未来轨迹的某一段；
- 相邻状态差分；
- 显式空 action（固定维度全零），并在数据卡里说明。

全零占位可对同形状的状态使用 `transforms: [{op: zeros_like}]`，它不代表真实动作。跨帧构造由 `state_to_action` 完成，不需要改 reader：

```yaml
action:
  dtype: float32
  shape: [7]
  source: obs.ee_pose_right   # 与 observation.state 同源
  transforms:
    - op: state_to_action     # action[t] = state[t+1]；最后一帧复用自身
    - op: astype
      dtype: float32
```

`state_to_action` 是时间型指令，由映射层在选帧时处理，和低层写法 `lookahead: 1` 等价。`convert/worker.py` 会按 `MappingConfig.max_lookahead` 缓存后视窗口，结尾没有未来帧时钳制到最后一帧。

多个字段拼接用 `combine: concat`（按声明顺序、`axis=0`）：

```yaml
action:
  dtype: float32
  shape: [14]
  sources: [obs.ee_pose_left, obs.ee_pose_right]
  combine: concat
```

两种写法可以叠加：`combine: concat` + `state_to_action` 表示拼接**下一帧**的多个字段；拼接后的数组仍可继续走其它 `transforms`（`reshape`、`astype` 等）。

需要先分别处理每个字段再拼接时，把 `sources` 写成 `{source, transforms}` 条目（语法见 1.2 末尾）：

```yaml
observation.state.hand_world:
  dtype: float32
  shape: [42, 3]
  combine: concat
  sources:
    - source: obs.obs_keypoints_left
      transforms: [{op: reshape, shape: [21, 3]}]
    - source: obs.obs_keypoints_right
      transforms: [{op: reshape, shape: [21, 3]}]
  transforms:
    - {op: astype, dtype: float32}
```

### 1.7 每个 episode 的普通元数据

逐帧 feature 写的是 `data/*.parquet`；而每个 episode 一份的普通元数据（例如
`operator_id`、站点、质量标记）可以写进
`meta/episodes/chunk-000/file-000.parquet`（每个 episode 一行）：

```yaml
episode_metadata:
  operator_id:
    source: attrs.operator_id    # 缺失时跳过这一列
  site:
    value: lab-a                 # 字面兜底
```

- `source` 在第一帧的 reader attrs 上解析；`value` 在 source 缺失或为空时使用。
  只给 `source` 不给 `value` 时，缺失的 episode 直接跳过这一列。
- 值按原样写入：字符串写字符串列，数值序列写变长 `list` 列。
- 写入发生在 `LeRobotDataset.finalize()` 之后、staging 目录 commit 之前，
  用 pyarrow 重写 episodes 文件。
- **相机内参/外参不要写在这里。** `camera_intrinsics/*` 和
  `camera_extrinsics/*` 键会被配置校验拒绝；统一使用 1.9 的 `calibration`
  字段，避免同一份标定出现两套列。

当前 worker 每个 dataset 只写一个 episode，因此 episodes parquet 只有一行。

### 1.8 EgoVerse 示例配置一览

一个 EgoVerse 目录里可能混着多种本体和分辨率。feature 集合不同的 episode
不能写进同一个 LeRobot 数据集，因此按 `(embodiment, 前端分辨率)` 分组，每组一份配置。
下表中除 `ego_egoverse.yaml`（样本配置，位于 `configs/`）外，都在
`ego2lerobot/configs/data_egoverse/` 下：

| 配置 | 本体 | 相机 | state / action | calibration |
|---|---|---|---|---|
| `ego_egoverse.yaml` | aria（样本） | 1 | — | 内参 front |
| `ego_egoverse_yam.yaml` | `yam_bimanual` 480x640 | front + 双 wrist | 16 维（双 ee+gripper）+ joints_left/right[6] | 内参 front/双 wrist、外参 front |
| `ego_egoverse_yam_848.yaml` | `yam_bimanual` 480x848 | 同上 | 同上 | 同上 |
| `ego_egoverse_eva.yaml` | `eva_bimanual` 480x640 | front + 双 wrist | 16 维 + joints_left/right[6] | 内参 front/双 wrist、外参 front（left/right base） |
| `ego_egoverse_eva_right_arm.yaml` | `eva_right_arm` 480x640 | front + 双 wrist | 8 维（右 ee+gripper）+ joints_right[6] | 同上 |
| `ego_egoverse_human_bimanual.yaml` | `human_bimanual` 480x640 | front | 14 维（左右 ee，`state_to_action`） | 内参 front |
| `ego_egoverse_human_bimanual_360x640.yaml` | 同上，360x640 | front | 同上 | 同上 |
| `ego_egoverse_human_bimanual_720x1280.yaml` | 同上，720x1280 | front | 同上 | 同上 |
| `ego_egoverse_human_left_arm.yaml` | `human_left_arm` 480x640 | front | 7 维（左 ee） | 同上 |
| `ego_egoverse_human_right_arm.yaml` | `human_right_arm` 480x640 | front | 7 维（右 ee） | 同上 |

几点约定：

- **按分辨率拆配置而不是 resize**：内参的 `cx` 随原生宽度变化，缩放会让
  `calibration` 中的内参失效。
- **人类 episode 没有 `cmd_*`**：`action` 用 `state_to_action` 取下一帧 ee pose，
  末帧钳制为自身（见 1.6）。
- **单臂本体只取活跃那只手的字段**：人类单臂 episode 里另一只手的位姿是近零填充，
  机器人单臂本体则根本没有对侧数组。
- 不同 lab 的 ee pose 量纲/坐标约定不同（例如 `human_left_arm` 样本的绝对幅值约
  110，而 `human_right_arm` 约 4），转换只做 dtype 对齐，不做归一化；训练前按
  episode 检查数值范围。

`episode_metadata`（见 1.7）只写普通每集元数据；相机内外参统一由 `calibration`
（见 1.9）写入标准化的 `calibration` / `calibration_version` 列，不再生成
`camera_intrinsics/*` 或 `camera_extrinsics/*` 列。

<a id="episode-相机标定"></a>

### 1.9 Episode 相机标定

标定独立于逐帧映射，按 episode 解析一次。通用 `mapped` 适配器从 `reader.read_episode_metadata(path)` 或独立 JSON/YAML 文件取值，将不同来源统一为标准内外参。例如，HDF5 根属性包含 `K` 和 `base_T_camera`，可为 1.1 中的图像字段配置：

```yaml
calibration:
  type: mapped
  source: {type: reader_metadata}
  cameras:
    observation.images.head:
      intrinsics:
        source: K
        representation: k33
        required: true
      extrinsics:
        - source: base_T_camera
          representation: matrix44
          reference_frame: robot_base
          direction: camera_to_reference
          translation_unit: m
```

`cameras` 的键必须对应 `features` 中的图像/视频字段。独立文件将 source 改为 `{type: json, path: calibration.json}` 或 `{type: yaml, path: calibration.yaml}`；相对路径以 episode 目录为基准，输入为文件时以其父目录为基准。文件默认必需，参数规则默认允许缺失/null；各自可用 `required` 调整。

内参支持 `k33`、`k34_zero_column`、`parameters`；外参支持 `matrix44`、`rotation_translation`、`quaternion_translation`（须声明 `quaternion_order: xyzw/wxyz`）。外参必须声明参考系、方向和单位（m/cm/mm），统一输出为 `camera_to_reference` 和米。可选畸变 `distortion: {source: D, model: brown_conrady}`；`model` 支持 `brown_conrady`（旧写法 `brown_corady`、`opencv_brown_conrady` 读取时归一化）和 `double_sphere`。缺失畸变时写零畸变（Brown-Conrady 的 5 项全 0）。

标准结果按 episode 写入 `meta/episodes/chunk-*/file-*.parquet` 的 `calibration`（JSON 字符串）和 `calibration_version`（int32，当前为 2）列，与同一行的 `episode_index` 关联；无参数时为 `"{}"`。内参固定 4 值，畸变单独成字段；每台相机的对象形如：

```json
{"camera_intrinsics": [fx, fy, cx, cy],
 "camera_intrinsics_name": ["fx", "fy", "cx", "cy"],
 "camera_distortion": [-0.1, 0.6],
 "camera_distortion_name": ["xi", "alpha"],
 "camera_distortion_type": "double_sphere",
 "image_width": 640, "image_height": 480,
 "camera_extrinsics": [...]}
```

`camera_distortion_type` 为 `brown_conrady` 时系数名是 `["k1","k2","p1","p2","k3"]`（5 值），为 `double_sphere` 时是 `["xi","alpha"]`（2 值）。`calibration_version` 只写 2、只读 2；旧 v1 数据集需要重新转换。

> `lerobot_transform/` 仍按旧的 9 值布局写 `calibration_version=1`，与当前 v2 标准不兼容；它服务历史 EgoDemo 数据，升级前不要与新流水线产物混用。

转换、恢复和聚合均校验标定。当前仅支持集内固定标定；不支持改变图像几何的变换或时间偏移。

复杂来源可实现 `CalibrationAdapter.from_config()` 和 `resolve(EpisodeContext) -> EpisodeCalibration`，通过 `register_calibration()` 注册；Ray worker 推荐使用 `type: my_package.calibration:MyAdapter`，确保各节点可导入。内置 `ego_egoverse` 是带源字段检查的适配器，同样需要显式配置相机字段和坐标约定。

### 1.10 Gen-HumanEgo（`ego_humanego`）

`ego2lerobot/configs/ego_humanego/ego_humanego_all6.yaml` 处理
`Gen-HumanEgo` 的 mcap：一个文件一集，6 路 H.264 相机（camera0…camera5 按
左外→左内→右内→右外 → `observation.images.head_left_3`、`head_left_2`、
`head_left`、`head_right`、`head_right_2`、`head_right_3`），参考相机 camera2
（`head_left`）定义输出时间轴。相机顺序由外参平移核实：camera0…camera5 的 x
依次为 +0.100、+0.067、+0.031、−0.029、−0.063、−0.098 m。

- **state / action**：左右手腕位姿 14 维（xyz + xyzw quaternion），
  `observation.state.hand_{left,right}_world` 为 21×3 手部关键点，
  `observation.state.device_pose` 来自 `/robot0/vio/eef_pose`；
  `action = state[t+1]`（`state_to_action`）。
- **task**：整集 `bold_mark`（`attrs.task_description`），完整标注以 JSON 字符串
  写入 `annotations` feature；`episode_metadata` 记录 `video_id` / `task_name` /
  `task_path`。
- **无效区间**：取 `time_range_validity` 中最长的有效区间，默认跳过
  `frame_validity=false` 和手部 `is_valid=false` 的帧；`trim_invalid: false`
  时保留全部帧，只把有效性写进 `valid`。
- **标定**：`camera_info.K` → 4 值内参；`D[4:6]` = `[xi, alpha]` →
  `double_sphere`；`T_b_c`（`[t, q_xyzw]`）→ `camera_to_reference`、米、
  参考系 `base`。
- **writer**：6 路 1600×1300 视频不能整集缓存，配置启用
  `streaming_encoding: true`（`encoder_queue_maxsize: 30`、
  `encoder_threads: 4`），逐帧编码并给每路保留有界队列。峰值 RSS 随集长
  增长：600 帧约 1.9 GiB，5,400 帧（约 180 s）约 5 GiB。注意当前安装的
  LeRobot 版本在队列满时**丢帧并告警**（`feed_frame` 只等 0.1 s），
  提高并发前应检查日志中是否出现 `Encoder queue full ... dropped`。
- **编码器调优**：`writer.crf` / `writer.preset` / `writer.gop` 会作用到
  streaming encoder（创建数据集之后、提交第一帧之前设置）。LeRobot 把
  关键帧间隔硬编码为 `g=2`（每两帧一个 I 帧），在 1600×1300 帧上这是体积和
  编码耗时的主要来源；`gop` 直接映射到 encoder 的 `g`。真实中段帧实测
  （150 帧、4 线程、PSNR 对原帧）：

  | 设置 | KiB/帧 | ms/帧 | PSNR |
  |---|---|---|---|
  | `g=2, medium, crf 30`（库默认） | 62.0 | 31.8 | 32.5 dB |
  | `gop=30, veryfast, crf 30` | 10.3 | 20.5 | 31.0 dB |
  | `gop=30, veryfast, crf 35` | 4.8 | 18.6 | 27.7 dB |

  HumanEgo 配置采用第二行：体积约为默认的 1/6、编码快约 20%，画质只降
  ~1.5 dB。`gop` 越大文件越小，但随机访问时需从最近关键帧起解码（30 fps 下
  30 = 每秒一个关键帧）。同一集在 pilot（g=2/medium/crf30）中 6 路平均
  57.9 KiB/帧，用新设置重转 120 帧平均 14.3 KiB/帧（约 1/4）；整集产物
  约 2.37 GiB → 约 1.1 GiB，其中深度（原始 PredZ，131 KiB/帧）约占六成。当前安装的 LeRobot 只把 `preset` 传给 libsvtav1；
  转换器会在需要时包装 `_get_codec_options` 使其对 libx264/libx265 生效
  （不影响已原生支持的版本）。恢复库默认写 `crf: 30` 并删掉 `preset`、
  `gop`。
- **辅助数据**：深度（PredZ + zstd，float16 米）与 200 Hz IMU 不能表示为
  LeRobot feature，写到数据集根目录的 `depth/` 与 `imu/`
  （`depth/depth.parquet`、`imu/imu.parquet` + `_meta.json`），聚合时由
  `aggregate_auxiliary()` 合并并补 `episode_index`。可用
  `ego2lerobot.auxiliary.read_depth_frames(root)` / `read_imu(root)` 读取。
  `depth/data` 直接保存原始 PredZ+zstd 载荷（`_meta.json` 的
  `"storage": "predz_i_frame_zstd"`），读取时再解码；更早的数据集没有
  `storage` 字段，存的是 zstd 压缩的 float16 数组，`read_depth_frames`
  两种都支持，但聚合时会拒绝混合两种格式的数据集。原始载荷每帧约
  131 KiB，比解码后重压缩（约 209 KiB）小 37%。
  深度图有效视场为圆形（double-sphere），圆外像素是 NaN，使用方需自行
  `nan` 过滤。
- 依赖：`mcap`、`mcap-protobuf-support`、`av`、`zstandard`（见
  `requirements.txt`）。`.mcap_<start>_<end>` 分片文件会被 discovery 拒绝。

### 1.11 转换耗时统计

每个成功提交的数据集根目录会写 `_timing.json`，记录 validate / metadata /
标定解析 / 首次导入 LeRobot / `LeRobotDataset.create` / `read_frames`（reader
解码） / mapping / `add_frame` / `save_episode` / `finalize` / 辅助数据 /
episode metadata / 标定写入 / commit 各阶段的墙钟耗时，以及
`frames_per_s` 和未归因的 `unaccounted_s`。用以下命令汇总多个数据集：

```bash
python -m ego2lerobot.demo.timing_report <output_root> [<root> ...] \
  [--json /tmp/timings.json]
```

输出逐集表格与 mean/median/占比。阶段耗时是 CPU 密集的，**不同并发度之间
不可直接比较**；按固定 worker 数（或与 Ray 无关的进程数）对比才有意义。

---

## 2. 是否需要重写 Reader

### 2.1 结论

**先检查现有 reader 能否覆盖容器和数据布局；无法覆盖时再新增 `EpisodeReader` 子类。** 字段映射只描述“从 record 的哪个 key 取值”，无法描述“如何打开 parquet / 如何拼接散文件 / 如何解码私有二进制”。

以下情况**不需要**新 reader，只改 YAML：

- HDF5 里 dataset 路径不同 → 改 `reader.arrays`；
- HDF5 的时间轴不在第 0 维 → 改 `reader.time_axis` 或每个 stream 的 `axis`；
- mcap 的 topic、消息字段、同步方式不同 → 改 `reader.topics` / `fields` / `sync`。

以下情况**需要**新 reader：

- 尚无后端支持的 csv / parquet / jsonl / 私有二进制等；
- 一个 episode 是**目录**，由现有 reader 无法组合的图像、状态、元数据等零散文件组成；
- 需要现有配置无法表达的时间对齐、跨帧处理或图像解码逻辑。

已有 `ego_egoverse` reader 支持其约定的 Zarr 布局；其它 Zarr 数据是否可复用，仍取决于成员结构和编码方式。

### 2.2 Reader 契约

接口在 `readers/base.py:26`：

```python
class EpisodeReader(ABC):
    kind: str = "base"

    @abstractmethod
    def iter_frames(self, path) -> Iterator[dict[str, Any]]: ...

    @abstractmethod
    def describe(self) -> dict[str, Any]: ...

    def validate(self, path) -> None: ...
```

约定：

- `path` 是**一个 ConversionTask 的输入路径**。它可以是文件，也可以是目录（由你的 reader 和 discovery 决定）。
- `iter_frames()` 必须**逐帧流式**产出 record；每个 record 是一次 `add_frame` 的输入。
- 同一 episode 的所有帧应具有相同的 key 集合。
- record 的 key 就是 YAML 里 `source` 使用的名字。推荐扁平点号风格（`"proprio.qpos"`），映射层支持字面 key 优先。
- 需要每帧携带元数据时，放一个 `record["attrs"] = {...}`，YAML 里用 `source: attrs.instruction` 取。
- 图像直接返回 `(H, W, 3)` 的 `uint8` NumPy 数组即可；源数据是 CHW 或浮点时交给 `as_image` 转换。
- `describe()` 的返回值会写进 `_conversion.json` 和 `_run_summary.json`，**必须可 JSON 序列化**（Path 要转 `str`）。
- 需要标定时，实现 `read_episode_metadata(path)` 返回集级元数据（默认 `{}`）；可重写 `physical_camera(source)` 返回物理相机标识（默认 source），或在标定配置中指定 `physical_camera`。逐帧 `attrs` 不会自动成为标定输入。
- `validate()` 做便宜的预检即可：后缀/目录存在、关键文件存在、各流帧数一致。真正解码放在 `iter_frames()`。
- `accepts_input()`（`readers/base.py`）默认接受所有候选文件。若容器内部也有同名元数据文件（Zarr v3 的每个 array 目录都含 `zarr.json`），重写它只接受真正的 episode 根，否则 discovery 会把数组节点也当成 episode。
- 失败时抛带路径的异常；`convert/worker.py` 会写 `<output>.failed.json` 并继续其它任务。

#### EgoVerse 帧数如何确定（`ego_egoverse`）

各流的数组长度可能大于真实帧数（预分配），以 `attrs.total_frames` 为准的判定顺序：

1. 数组长度一致时取该长度；`total_frames` 缺省或等于数组长度则直接采用。
2. `total_frames` 更短且尾部"可验证为 padding"（数值全零/NaN、图像为空或重复最后
   一帧）→ 截断到 `total_frames`。
3. `total_frames` 更短、尾部数值有数据，但**图像槽位是解不出来的裸字节**
   （部分导出会留下 8 字节指针样垃圾）→ 仍取 `total_frames`，因为多出来的帧
   根本无法转换。
4. 其余情况（尾部确实是有效数据）→ 采用数组长度并给出 warning。

每种判定都会打印一条 `UserWarning`，转换日志里能直接看到该 episode 实际用了多少帧。

### 2.3 注册新 reader

工厂表在 `readers/__init__.py:17`：

```python
# readers/__init__.py
from .ego_dir import EgoDirReader

_READERS = {
    "h5": H5Reader,
    "hdf5": H5Reader,
    "mcap": McapReader,
    "ego_dir": EgoDirReader,   # 新增
}
```

`make_reader()` 会调用类的 `from_config(config)`，所以新类要实现这个 classmethod，并像 `H5Reader` / `McapReader` 一样校验未知键。

### 2.4 配套但容易漏的改动

| 位置 | 为什么 |
|---|---|
| `convert/run.py:32` `reader_includes()` | 未知 `kind` 会退化成 `("**/*",)`，把目录里**每个文件**都变成一个 task。必须为新 kind 返回每 episode 唯一的锚点 glob，或运行时显式传 `--include`。 |
| `readers/base.py` `accepts_input()` | 锚点文件名可能在容器内部重复出现（Zarr v3 的 array 目录也有 `zarr.json`）。重写它过滤掉非 episode 根；`plan_conversion()` 会把它作为 `DiscoveryConfig.file_filter`。 |
| `convert/run.py:176-178` `make_executor_config()` | 按 reader 声明运行依赖。新增后端时同步补充 `preflight_imports`，需要版本检查的包加入 `preflight_distributions`。 |
| 新 YAML | 见第 4 节。 |
| `tests/test_core.py` | 至少覆盖 `validate`、帧数、`start/stop/stride`、映射一次。 |

`reader_includes()` 示例：

```python
def reader_includes(pipeline: PipelineConfig) -> tuple[str, ...]:
    if pipeline.reader.kind == "h5":
        return ("**/*.h5", "**/*.hdf5", "**/*.hdf")
    if pipeline.reader.kind == "mcap":
        return ("**/*.mcap",)
    if pipeline.reader.kind == "ego_dir":
        return ("**/episode.json",)      # 每个 episode 唯一的锚点文件
    return ("**/*",)
```

### 2.5 Episode 筛选与结构校验

`reader.filter` 用 JSON 元数据在发现阶段筛选 episode，转换前会再次核对。当前 `ego_egoverse` 已接入；其它 reader 可复用 `readers/metadata_filter.py` 的 `MetadataFilter`，在 `accepts_input()` 和转换预检中调用，并通过 `discovery_stats()` 返回统计。例如：

```yaml
reader:
  type: ego_egoverse
  filter:
    metadata_file: zarr.json
    conditions:
      attributes.embodiment: aria_bimanual
      attributes.fps: [20, 30]
```

`metadata_file` 是 episode 内的相对路径；字段支持点号路径和带点字面键。`conditions` 中各项取 AND，列表值取 OR；可用 `any_of` 表达多组条件择一匹配，用 `{exists: true/false}` 检查字段存在性。普通条件缺字段不匹配，显式 null 与缺失不同；发现阶段的元数据读取错误会跳过并计入统计。

筛选源 fps 只选择 episode，顶层 `fps` 定义输出时间轴，二者均不会自动重采样。`ego_egoverse` 还可通过 `feature_schemas` 严格核对声明字段、dtype 和 shape，通过 `cache_rows` 设置有界读取缓存；这些选项由具体 reader 提供，并非所有后端通用配置。

---

## 3. 多个零散文件组成的 Episode

### 3.1 问题在哪

当前执行链是**一个文件 = 一个 task = 一个 episode**：

```text
discover_files()            common/discovery.py:237   # 只产出文件
  -> build_tasks()          convert/run.py:93          # 每个文件一个 ConversionTask
  -> process_batch()        convert/worker.py:58       # 每个 task 独立处理
  -> iter_frames(input_path)
  -> dataset.save_episode() convert/worker.py:116      # 每题只调用一次
```

如果直接把 `--root` 指向散文件目录并匹配 `**/*`，那么 `head/000001.jpg`、`proprio.csv`、`meta.json` 会各自变成一个 task，全部失败。

所以关键不是“reader 能不能读多文件”，而是**先让 discovery 以 episode 为单位产生 task**。有三种做法。

### 3.2 方案 A（推荐）：每个 episode 放一个唯一锚点文件

让每个 episode 目录里有一个唯一文件（`episode.json` / `meta.json` / `index.jsonl`），discovery 只匹配它：

```text
/data/ego/
  episode_0001/
    episode.json      <-- 锚点，也是元数据
    proprio.csv
    action.npy
    images/head/000000.jpg ...
  episode_0002/
    episode.json
    ...
```

```bash
python -m ego2lerobot convert -c ego2lerobot/configs/ego_dir.yaml \
  --root /data/ego \
  --include '**/episode.json' \
  --ray-address auto --workers 16 --aggregate
```

`reader.iter_frames(anchor_path)` 拿到的就是 `episode.json` 的路径；reader 用 `Path(anchor_path).parent` 找到整个 episode 目录，自行拼接兄弟文件。**discovery、task_id、输出路径、断点续跑全部不用改**：输出目录和 task_id 由锚点的相对路径决定，天然每个 episode 一个。

这是改动最小、与现有 Ray/断点续跑/聚合完全兼容的方案。只要原始数据能接受“加一个锚点文件”，就选它。

### 3.3 方案 B：自定义 discovery，直接产出 episode 目录

如果数据不能加锚点文件（例如上游严格只给 `episode_xxx/` 目录），就在**驱动端**把目录包装成 `DiscoveredFile`：

```python
from pathlib import Path

from ego2lerobot.common.discovery import DiscoveredFile
from ego2lerobot.common.types import ConversionTask
from ego2lerobot.convert.run import ConversionPlan, build_tasks, run_conversion

root = Path("/data/ego").resolve()

files = []
for episode_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    stat = episode_dir.stat()
    files.append(
        DiscoveredFile(
            path=episode_dir.resolve(),
            root=root,
            relative_path=episode_dir.name,
            size=stat.st_size,
            mtime=stat.st_mtime,
            metadata={"kind": "episode_dir"},
        )
    )

plan = ConversionPlan(
    files=files,
    tasks=build_tasks(files, output_root=Path("/data/lerobot/my_ego")),
    roots=[root],
)

results, executor = run_conversion(
    pipeline, config_path, plan, output_root=..., ray_address="auto", workers=16
)
```

相应地，`EgoDirReader.iter_frames()` / `validate()` 的第一句要同时接受文件或目录：

```python
base = Path(path)
base = base if base.is_dir() else base.parent
```

注意：

- `DiscoveredFile.path` 是目录时，`suffix` 为空；`build_output_path()` 会用目录名生成输出路径，仍然唯一。
- CLI 的 `discover/convert` 子命令仍走 `discover_files()`，方案 B 需要你在脚本/notebook 里调用上面的 API，或者给 `discovery.py` 增加 `discover_episode_dirs()` 并接到 `plan_conversion`。
- preflight 的 `sample_input` 会变成目录，`os.access(dir, os.R_OK)` 仍然可用。

### 3.4 方案 C：manifest 索引

适用于 episode 定义在外部清单里的场景：先生成 `episodes.jsonl`，每行一个 episode 及成员文件路径、元数据；再写一个 reader 读取该清单并按 episode 产出。

- 若“一个 manifest 文件 = 一个 episode”：把 manifest 当锚点，方案 A 直接可用；
- 若“一个 manifest 覆盖全部 episode”：reader 需要从指定 episode 切片，建议仍按方案 B 在驱动端拆成多个 task，避免一个 task 里写多个 episode。

### 3.5 多路数据对齐

散文件通常长度或采样率不一致。reader 必须自己决定对齐策略：

| 场景 | 做法 |
|---|---|
| 所有流都是等长数组 | 直接按帧下标 join（最简单，推荐） |
| 各流有 `timestamp_ns`，频率不同 | 选一个 reference 流，其它流用最近邻/保持/精确匹配；可参考 `readers/mcap.py` 的 `_pick()` |
| 变帧率 | **在 reader 里重采样到固定的 `fps`**，再逐帧输出 |
| 某流缺失尾部 | 明确策略：截断到最短（严格）、补齐（hold last）、或报错 |

必须注意：**LeRobot 时间轴由 YAML 的 `fps` 常量生成**，reader 输出里的 `timestamp_ns` 不会自动变成 LeRobot 时间戳。变帧率数据若不重采样，训练侧会看到错误的速度。

---

## 4. 完整示例：`ego_dir` reader

下面实现“一个 episode 一个目录、多路零散文件”的最小可用 reader。把它保存为 `ego2lerobot/readers/ego_dir.py`。

### 4.1 数据布局

```text
episode_0001/
  episode.json          # {"instruction": "...", "fps": 30}
  proprio.csv           # 表头 qpos_0..qpos_6，一行一帧
  action.npy            # (T, 7) float32
  images/
    head/
      000000.jpg
      000001.jpg
      ...
```

### 4.2 reader 实现

```python
"""ego_dir: one episode = a directory of scattered files.

Config::

    reader:
      type: ego_dir
      meta: episode.json
      streams:
        proprio.qpos:
          file: proprio.csv
          columns: [qpos_0, qpos_1, qpos_2, qpos_3, qpos_4, qpos_5, qpos_6]
        proprio.cmd:
          file: action.npy
        cameras.head:
          dir: images/head
          pattern: "*.jpg"
      start: 0
      stop: null
      stride: 1
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from .base import EpisodeReader

_CSV = "csv"
_NPY = "npy"
_IMAGES = "images"


@dataclass(frozen=True)
class _Stream:
    source: str
    kind: str
    path: str                     # 相对 episode 目录
    columns: tuple[str, ...] = ()
    pattern: str = "*.jpg"


class EgoDirReader(EpisodeReader):
    kind = "ego_dir"

    def __init__(
        self,
        streams: Mapping[str, Any],
        *,
        meta: str | None = "episode.json",
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
    ):
        if not streams:
            raise ValueError("reader.streams must not be empty for an ego_dir reader")
        if stride < 1:
            raise ValueError("reader.stride must be >= 1")
        if start < 0:
            raise ValueError("reader.start must be >= 0")
        if stop is not None and stop <= start:
            raise ValueError("reader.stop must be greater than reader.start")

        self.streams: list[_Stream] = []
        for source, raw in streams.items():
            if not isinstance(raw, dict):
                raise ValueError(f"reader.streams[{source!r}] must be a mapping")

            if "file" in raw:
                path = str(raw["file"])
                suffix = Path(path).suffix.lower()
                if suffix in {".csv", ".tsv"}:
                    columns = raw.get("columns")
                    if not isinstance(columns, list) or not columns or not all(
                        isinstance(item, str) and item for item in columns
                    ):
                        raise ValueError(
                            f"reader.streams[{source!r}] csv needs a non-empty 'columns' list"
                        )
                    self.streams.append(
                        _Stream(source, _CSV, path, tuple(columns))
                    )
                elif suffix == ".npy":
                    self.streams.append(_Stream(source, _NPY, path))
                else:
                    raise ValueError(
                        f"reader.streams[{source!r}] unsupported file suffix {suffix!r}"
                    )
            elif "dir" in raw:
                self.streams.append(
                    _Stream(
                        source,
                        _IMAGES,
                        str(raw["dir"]),
                        pattern=str(raw.get("pattern", "*.jpg")),
                    )
                )
            else:
                raise ValueError(
                    f"reader.streams[{source!r}] needs 'file' or 'dir'"
                )

        self.meta = meta
        self.start = int(start)
        self.stop = stop if stop is None else int(stop)
        self.stride = int(stride)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EgoDirReader":
        allowed = {"type", "streams", "meta", "start", "stop", "stride"}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown ego_dir reader keys: {sorted(unknown)}")
        return cls(
            config.get("streams") or {},
            meta=config.get("meta", "episode.json"),
            start=int(config.get("start", 0)),
            stop=None if config.get("stop") is None else int(config["stop"]),
            stride=int(config.get("stride", 1)),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "meta": self.meta,
            "start": self.start,
            "stop": self.stop,
            "stride": self.stride,
            "streams": {
                item.source: {
                    "kind": item.kind,
                    "path": item.path,
                    "columns": list(item.columns),
                    "pattern": item.pattern,
                }
                for item in self.streams
            },
        }

    def validate(self, path: str | Path) -> None:
        base = self._base(path)
        if not base.is_dir():
            raise FileNotFoundError(f"episode directory not found: {base}")
        if self.meta and not (base / self.meta).is_file():
            raise FileNotFoundError(f"episode metadata not found: {base / self.meta}")

        lengths = [self._length(item, base) for item in self.streams]
        if len(set(lengths)) > 1:
            detail = ", ".join(
                f"{item.source}:{length}"
                for item, length in zip(self.streams, lengths)
            )
            raise ValueError(f"streams disagree on frame count ({detail})")
        if not lengths or lengths[0] == 0:
            raise ValueError(f"empty episode: {base}")

    def read_episode_metadata(self, path: str | Path) -> dict[str, Any]:
        if not self.meta:
            return {}
        return json.loads((self._base(path) / self.meta).read_text(encoding="utf-8"))

    def iter_frames(self, path: str | Path) -> Iterator[dict[str, Any]]:
        base = self._base(path)
        meta = self.read_episode_metadata(path)

        handles = [(item, self._open(item, base)) for item in self.streams]
        lengths = [self._length(item, base) for item in self.streams]
        if len(set(lengths)) > 1:
            detail = ", ".join(
                f"{item.source}:{length}"
                for item, length in zip(self.streams, lengths)
            )
            raise ValueError(f"streams disagree on frame count ({detail})")

        total = lengths[0]
        stop = total if self.stop is None else min(self.stop, total)
        if self.start >= stop:
            raise ValueError(
                f"empty frame range: start={self.start} stop={stop} total={total}"
            )

        for index in range(self.start, stop, self.stride):
            record: dict[str, Any] = {
                item.source: self._take(item, handle, index)
                for item, handle in handles
            }
            record["attrs"] = meta      # 供 task: source: attrs.instruction 使用
            yield record

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _base(path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_dir() else path.parent

    @staticmethod
    def _length(item: _Stream, base: Path) -> int:
        if item.kind == _CSV:
            with (base / item.path).open(newline="", encoding="utf-8") as handle:
                return max(0, sum(1 for _ in handle) - 1)   # 减表头
        if item.kind == _NPY:
            array = np.load(base / item.path, mmap_mode="r")
            return int(array.shape[0])
        return len(sorted((base / item.path).glob(item.pattern)))

    @staticmethod
    def _open(item: _Stream, base: Path) -> Any:
        path = base / item.path
        if item.kind == _CSV:
            with path.open(newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))
        if item.kind == _NPY:
            return np.load(path, mmap_mode="r")
        return sorted(path.glob(item.pattern))

    def _take(self, item: _Stream, handle: Any, index: int) -> Any:
        if item.kind == _CSV:
            row = handle[index]
            return np.asarray(
                [float(row[column]) for column in item.columns], dtype=np.float32
            )
        if item.kind == _NPY:
            # copy=True: 返回的帧不能依赖 mmap 句柄的生命周期
            return np.array(handle[index], dtype=np.float32, copy=True)

        from PIL import Image

        image = Image.open(handle[index])
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
```

### 4.3 注册

```python
# readers/__init__.py
from .ego_dir import EgoDirReader

_READERS = {
    "h5": H5Reader,
    "hdf5": H5Reader,
    "mcap": McapReader,
    "ego_dir": EgoDirReader,
}
```

### 4.4 YAML

```yaml
version: 1
repo_id: ego/ego_dir_demo
output_root: /data/lerobot/ego_dir_demo
fps: 30
robot_type: ego

task:
  source: attrs.instruction
  default: ego manipulation

features:
  observation.state:
    dtype: float32
    shape: [7]
    source: proprio.qpos

  action:
    dtype: float32
    shape: [7]
    source: proprio.cmd

  observation.images.head:
    dtype: image
    shape: [480, 640, 3]
    source: cameras.head
    transforms:
      - op: as_image
        dtype: uint8
        channel_order: HWC

reader:
  type: ego_dir
  meta: episode.json
  streams:
    proprio.qpos:
      file: proprio.csv
      columns: [qpos_0, qpos_1, qpos_2, qpos_3, qpos_4, qpos_5, qpos_6]
    proprio.cmd:
      file: action.npy
    cameras.head:
      dir: images/head
      pattern: "*.jpg"
  start: 0
  stop: null
  stride: 1

writer:
  use_videos: false
  image_writer_threads: 2
```

### 4.5 运行

```bash
# 先确认发现粒度：每个 episode 只应出现一次
python -m ego2lerobot discover \
  -c ego2lerobot/configs/ego_dir.yaml \
  --root /data/ego \
  --include '**/episode.json'

# 转换 + 聚合
python -m ego2lerobot convert \
  -c ego2lerobot/configs/ego_dir.yaml \
  --root /data/ego \
  --include '**/episode.json' \
  --ray-address auto --workers 16 --aggregate
```

如果已按 2.4 更新 `reader_includes()`，`--include` 可以省略。但**首次接入时建议显式传**，避免未知 reader kind 回退到 `**/*` 把散文件逐个当 task。

---

## 5. 自测清单

新增 reader 后，建议按下面顺序验证：

1. **配置能加载**
   ```python
   from ego2lerobot.config import PipelineConfig
   PipelineConfig.load("ego2lerobot/configs/ego_dir.yaml")
   ```
2. **`validate()` 正确**
   - 正常 episode 通过；
   - 缺 `episode.json`、csv 缺列、各流帧数不一致时报错且信息包含路径。
3. **帧数与切片**
   - `list(reader.iter_frames(anchor))` 长度等于总帧数；
   - `start/stop/stride` 生效；
   - 第一帧数值与原始 csv/npy 对得上。
4. **映射一次**
   ```python
   record = next(reader.iter_frames(anchor))
   frame = pipeline.mapping.resolve(record)
   assert frame["observation.state"].shape == (7,)
   assert frame["observation.images.head"].dtype.name == "uint8"
   assert isinstance(frame["task"], str) and frame["task"]
   ```
5. **端到端**
   ```python
   from ego2lerobot.convert.worker import process_batch
   from ego2lerobot.common.types import ConversionTask

   task = ConversionTask(
       task_id="episode_0001",
       input_path=anchor,
       output_path=output_root / "episode_0001",
   )
   result = process_batch([task], {"config_path": "ego2lerobot/configs/ego_dir.yaml"})
   assert result[0].status == "ok", result[0].error
   ```
6. **断点续跑**：重复执行同一 task 应返回 `skipped`。
7. **单元测试**：把上面的最小用例加到 `ego2lerobot/tests/test_core.py`，然后
   ```bash
   python -m unittest discover -s ego2lerobot/tests -v
   ```

---

## 6. 常见陷阱

- **`--include` 没设对**：未知 reader kind 默认 `("**/*",)`，目录里每个文件都会变成 task。务必用锚点 glob 或更新 `reader_includes()`。
- **一个 task 写多个 episode**：`convert/worker.py:116` 每个 task 只调用一次 `save_episode()`。多 episode 文件必须先在 reader/上游拆分，或自定义 worker。
- **把整段 episode 读进内存**：`iter_frames()` 必须是生成器。图像逐帧解码，npy 用 `mmap_mode="r"`，不要一次性 `np.load()` 全部数组再 `tolist()`。
- **返回的数组是 mmap 视图**：worker 可能在句柄失效后使用它；数值帧用 `copy=True` 或 `astype(..., copy=True)`。
- **reader 返回的 dtype/shape 与 YAML 声明不一致**：LeRobot 逐帧校验会报错。用 `astype`/`reshape`/`as_image` 在映射层修正，或在 reader 里直接返回目标格式。
- **图像通道顺序**：ROS/部分相机是 CHW，LeRobot 要 HWC；用 `as_image.channel_order: CHW`。
- **文件名自然序**：`000001.jpg` 这种零填充文件名可以用 `sorted(glob)`；若文件名不零填充（`1.jpg`、`10.jpg`、`2.jpg`），必须自己做自然排序。
- **变帧率**：在 reader 内重采样到 YAML 的 `fps`；不要指望 `timestamp_ns` 自动影响 LeRobot 时间轴。
- **`describe()` 不可序列化**：不要返回 `Path`、NumPy 标量、自定义对象；统一转换成 `str`/`int`/`float`/`list`/`dict`。
- **依赖预检**：新 reader 用了 PIL/pandas/pyarrow，记得更新 `make_executor_config()` 的 `preflight_imports`，否则多机环境可能在跑到一半才报 ImportError。
- **路径共享**：原始数据、输出、`probe_dir`、日志必须位于所有 Ray 节点可见的共享文件系统（与 h5/mcap 一致）。

---

## 7. 参考实现

- Reader 契约：`readers/base.py:26`
- HDF5 后端（时间轴、attrs、局部读取）：`readers/h5.py`
- MCAP 后端（topic 解码、nearest/hold/exact 同步）：`readers/mcap.py`
- EgoVerse Zarr v3 后端（多零散成员、图像惰性解码、`accepts_input` 过滤）：`readers/ego_egoverse.py`
- Reader 工厂与注册：`readers/__init__.py:17`
- 映射解析与 transform：`mapping/config.py:132`、`mapping/config.py:214`、`mapping/config.py:324`、`mapping/config.py:460`
- worker（读取 → 映射 → 写入 → 提交）：`convert/worker.py:66`
- 文件发现与 task 构建：`common/discovery.py:237`、`convert/run.py:56`
- 可直接参考的非 h5/mcap 读取示例（Zarr）：`demo/egoverse_demo.py`
- 示例配置：`configs/ego_h5.yaml`、`configs/ego_mcap.yaml`、`configs/ego_egoverse.yaml`
- EgoVerse 各本体/分辨率成品配置：`configs/data_egoverse/`（见 1.8）


## 转换结果验证

按实际转换配置验证单集或聚合结果：

```bash
python -m ego2lerobot.demo.verify_dataset --config <pipeline.yaml> --dataset-root <单集输出>
python -m ego2lerobot.demo.verify_dataset --config <pipeline.yaml> --summary <_run_summary.json>
```

默认检查元数据、数值、图像/视频和已配置的标定；可用 `--checks metadata,values` 选择检查项，`--report <结果.json>` 保存报告。验证使用产物记录的 reader 窗口；数值报告区分独立源值检查与复杂变换的 `mapping_replay`，后者不独立证明变换语义。图像抽查首/中/尾，视频另检查全部帧的数量和时间，有损阈值由 `--max-image-mae` / `--min-image-psnr` 调整。聚合验证复用单集检查并核对集边界和重编号；混合恢复任务需使用含 `committed_order` 的新运行摘要，旧摘要不会猜测顺序。

## demo 代码测试

使用本地混合样本验证正式 CLI 的单集、批量、限量转换及 Ray/聚合流程，见 [EgoVerse 验证指南](EGOVERSE_TEST_GUIDE.md)。

以 EgoVerse 为例，按实际路径和 episode 名替换参数：

```bash
# 只读取检查：打印统计信息 + 解码第 0 帧
python -m ego2lerobot.demo.egoverse_demo --root /data/egoverse --sub-dataset episode_001 --max-frames 5 --show-frame 0

# 真正转换成 LeRobot 数据集（产物可直接用 LeRobotDataset 加载）
python -m ego2lerobot.demo.egoverse_demo --root /data/egoverse --sub-dataset episode_001 --to-lerobot --max-frames 5 --overwrite
```

转换模式复用生产链路：`PipelineConfig` + `convert/worker.py` 的
`process_task()`（读取 → 映射 → `LeRobotDataset` → 原子提交并写 `_SUCCESS`），
不是另写一套写盘逻辑。产物位置由配置里的 `output_root` 决定（示例为
`/tmp/ego_egoverse_demo/output/<sub-dataset>-<hash>`），转换完成后脚本会
用 `LeRobotDataset(repo_id, root=...)` 读回并打印
fps / episodes / frames / features。

- `--max-frames N`：只转换前 N 帧（reader 内部换算成 `stop`）；
- `--stride N`：每 N 帧取一帧；
- `--overwrite`：删除已提交的产物重转；不加时重复运行返回 `skipped`；
- `--output-root` / `--repo-id` / `--config`：覆盖输出位置、repo_id、pipeline 配置。

输出目录被指定为 `--output-root` 本身时，数据集仍会落在它下面的
`<sub-dataset>-<hash>/`。提交阶段默认用 `os.replace` 把 `.partial` 原子
改名成最终目录；如果目标文件系统拒绝 `rename(2)`（例如华为 SFS Turbo 的
部分导出会返回 `EPERM`，即使文件是当前用户刚创建的），`staging_path()`
会改为直接写最终目录，`_SUCCESS` 作为唯一的完成标记，避免再复制一份
GB 级数据。
