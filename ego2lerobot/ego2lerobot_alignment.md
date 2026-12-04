# ego数据转lerobot标准字段

## 字段对齐

### （1）Features 下的字段

| 字段类型 | 标准字段 | 字段中文 | 数据集原始字段名称<br>（根据原始数据 查找标准对应关系） | 含义 |
| --- | --- | --- | --- | --- |
| **image** | `observation.images.front` |  | `images.front_1` | 主视角相机（单相机） |
|  | `observation.images.head_left` |  |  | 双相机-左，头部左侧相机 |
|  | `observation.images.head_right` |  |  | 双相机-右，头部右侧相机 |
|  | `observation.images.wrist_left` |  | `images.left_wrist` | 左腕相机 |
|  | `observation.images.wrist_right` |  | `images.right_wrist` | 右腕相机 |
|  | `observation.images.head_left_2` |  |  | 四相机-左2<br>六相机-左2 |
|  | `observation.images.head_right_2` |  |  | 四相机-右2<br>六相机-右2 |
|  | `observation.images.head_left_3` |  |  | 六相机-左3 |
|  | `observation.images.head_right_3` |  |  | 六相机-右3 |
|  | `observation.images.cam_03` |  |  | 未知语义的额外相机，<br>使用稳定的源相机 ID 映射 |
| **state** | `observation.states.hand_world_pose_right` |  | `right.obs_keypoints` | 右手的世界坐标系关键点位置，转换为 21×3 |
|  | `observation.states.hand_world_pose_left` |  | `left.obs_keypoints` | 左手的世界坐标系关键点位置，转换为 21×3 |
|  | `observation.states.head_world_pose` |  | `obs_head_pose` | 头部/设备位姿 |
|  | `observation.states.ee_pose_left` |  | `left.obs_ee_pose`<br>（需要判断数据源的值是否为腕部的坐标，如果是，则需要作为`observation.states.wrist_world_pose_left`） | 机器人末端执行器位姿-左 |
|  | `observation.states.ee_pose_right` |  | `right.obs_ee_pose`<br>（需要判断数据源的值是否为腕部的坐标，如果是，则需要作为`observation.states.wrist_world_pose_right`） | 机器人末端执行器位姿-右 |
|  | `observation.states.wrist_world_pose_left` |  | `left.obs_wrist_pose` | 人体腕部位姿-左手 |
|  | `observation.states.wrist_world_pose_right` |  | `right.obs_wrist_pose` | 人体腕部位姿-右手 |
|  | `observation.states.camera_pose` |  |  | 相机的运动轨迹 |
|  | `observation.states.*` |  |  | 其他观测的状态信息，例如 眼睛的视野朝向 （eye_gaze） |
| **action** | `action` |  | 控制字段只有action，或无控制字段 | 无控制字段时，默认全零占位（`zeros_like`）；也可显式选择下一帧状态（`state_to_action`） |
|  | `actions.gripper_left` |  | `left.cmd_gripper` |  |
|  | `actions.gripper_right` |  | `right.cmd_gripper` |  |
|  | `actions.joint_left` |  | `left.cmd_joints` |  |
|  | `actions.joint_right` |  | `right.cmd_joints` |  |
|  | `actions.position_orientation_left` |  | `left.cmd_ee_pose` |  |
|  | `actions.position_orientation_right` |  | `right.cmd_ee_pose` |  |
| **other** | `annotations` |  | `annotations` | 一些其他的标注信息，有则保留 |

### （2）episode Parquet 相机标定列

相机标定保存在 `meta/episodes/chunk-*/file-*.parquet`，每行沿用 LeRobot 的 `episode_index`，与该集的 tasks、length、数据范围等元数据同行。通用 `calibration` 模块通过 `mapped` 或注册适配器读取集级元数据、JSON/YAML 文件，并将来源字段标准化；完整配置见 [标定配置说明](README_ego.md#episode-相机标定)。EgoVerse 也使用显式 cameras 规则，不再依赖本地矩阵指纹选择外参约定。

| Parquet 列 | Arrow 类型 | 含义 |
|---|---|---|
| `episode_index` | 沿用 LeRobot 的整数类型 | 该数据集中的 episode 编号，聚合时重编号 |
| `calibration` | string | 标准相机标定对象的 JSON 字符串；缺少全部标定时为字符串 `"{}"` |
| `calibration_version` | int32 | 当前标定结构版本，值为 2 |

内参固定为 4 个值 `[fx, fy, cx, cy]`（`camera_intrinsics_name` 为 `["fx","fy","cx","cy"]`），畸变单独存放：`camera_distortion` + `camera_distortion_name` + `camera_distortion_type`。`camera_distortion_type` 支持 `brown_conrady`（系数 `["k1","k2","p1","p2","k3"]`，5 项）和 `double_sphere`（系数 `["xi","alpha"]`，2 项）；读取时接受 `brown_corady`、`opencv_brown_conrady` 别名。缺失畸变时写 5 项零畸变、`camera_distortion_type="brown_conrady"`。K/R/t 数值有限，R 必须为合法旋转，外参统一为相机→明确参考系、平移单位米。当前仅支持集内固定标定；图像几何变换未同步支持时直接报错。

下面是 `json.loads(row["calibration"])` 后的内容示例，并不是独立 JSON 文件。数值仅示意，实际来自每集。

```json
{
  "observation.images.front": {
    "camera_intrinsics": [
      615.0,
      615.0,
      320.0,
      240.0
    ],
    "camera_intrinsics_name": [
      "fx",
      "fy",
      "cx",
      "cy"
    ],
    "camera_distortion": [
      -0.1,
      0.05,
      0.001,
      -0.002,
      0.0
    ],
    "camera_distortion_name": [
      "k1",
      "k2",
      "p1",
      "p2",
      "k3"
    ],
    "camera_distortion_type": "brown_conrady",
    "image_width": 640,
    "image_height": 480,
    "camera_extrinsics": [
      {
        "reference_frame": "left_base",
        "transform_direction": "camera_to_reference",
        "translation_unit": "m",
        "rotation_matrix": [
          [
            1.0,
            0.0,
            0.0
          ],
          [
            0.0,
            1.0,
            0.0
          ],
          [
            0.0,
            0.0,
            1.0
          ]
        ],
        "translation_vector": [
          0.1,
          0.2,
          0.3
        ]
      }
    ]
  }
}
```

| JSON 内部字段 | 含义 |
|---|---|
| `observation.images.<相机名>` | 与图像 feature 对应的标准相机名称 |
| `camera_intrinsics` | 4 个值 `[fx, fy, cx, cy]`；由源 `[K｜0]` 校验后取左侧 3×3 的 fx/fy/cx/cy |
| `camera_intrinsics_name` | 固定为 `["fx", "fy", "cx", "cy"]` |
| `camera_distortion` / `camera_distortion_name` | 畸变系数及其名称；`brown_conrady` 为 5 项 `k1,k2,p1,p2,k3`，`double_sphere` 为 2 项 `xi,alpha` |
| `camera_distortion_type` | `brown_conrady` 或 `double_sphere` |
| `image_width` / `image_height` | 源图像尺寸，与相机 feature 的 H/W 一致 |
| `camera_extrinsics` | 外参列表 |
| `camera_extrinsics[].reference_frame` | 外参使用的参考坐标系 |
| `camera_extrinsics[].transform_direction` | 变换方向，如 camera_to_reference 即 `p_reference = R @ p_camera + t` |
| `camera_extrinsics[].translation_unit` | m |
| `camera_extrinsics[].rotation_matrix` / `translation_vector` | 源矩阵直接拆分的旋转矩阵 R、平移向量 t |

缺少某相机的内参或外参时，在 JSON 对象中省略对应项，不补零、不填单位矩阵、不复制其他相机标定。人体动态 obs_head_pose 继续保留为逐帧 feature，不作为静态标定。未知外参约定报错，不生成原始矩阵备份。

通过 LeRobot 0.6.0 官方元数据接口读取：

```python
import json
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

meta = LeRobotDatasetMetadata(
    repo_id="your_org/your_dataset",  # 替换为配置中的 repo_id
    root="/path/to/lerobot_dataset",  # 包含 meta/ 的数据集根目录
)
for row in meta.episodes:
    calibration = json.loads(row["calibration"])
    version = row["calibration_version"]
    front = calibration.get("observation.images.front", {})
    intrinsics = front.get("camera_intrinsics")
    extrinsics = front.get("camera_extrinsics")
    print(row["episode_index"], version, intrinsics, extrinsics)
```

若已加载 `LeRobotDataset`，可直接通过 `dataset.meta.episodes[episode_index]` 获取对应行。`calibration` 和 `calibration_version` 是项目扩展列，官方元数据接口会保留并提供这些列。

配置启用后，writer 在 `dataset.finalize()` 关闭句柄后、_SUCCESS 提交前，通过 PyArrow 将 JSON 字符串和版本列写入 episode Parquet，保留原有列、schema 元数据和 row group 边界。

同一批输出的每个 episode 都写两列，无标定的行使用 `calibration="{}"`、`calibration_version=2`，避免空值类型推断差异。

聚合沿用原有 episode 行合并及重编号：顺序和 Ray Data 后端均保留标定列。项目额外逐行比较聚合结果与输入，检查版本、总集数、episode_index 和标定内容；支持已聚合的多集数据再次聚合。

## 示例教程

```Bash
python -m ego2lerobot.demo.egoverse_demo  \
--root=/mnt/cloudrobo/sfs_turbo_wam/h00672373/data/ego-data-example  \
--sub-dataset=2025-09-20-17-42-51-000000  \
--to-lerobot  \
--output-root=/mnt/cloudrobo/sfs_turbo_wam/h00672373/data/ego-data-example
```
