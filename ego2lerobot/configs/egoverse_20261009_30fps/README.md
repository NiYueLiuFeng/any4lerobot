# EgoVerse 20261009：保留全部 feature，统一目标 30 fps

16 份配置覆盖本地 450,360 集、47 种源 schema。按本体、完整 feature 集合和所有字段维度（包括全部相机分辨率）分组，仅合并源 fps。每集已有的眼动、Aria 关键点、对侧手臂观测和原始纳秒时间戳均保留；不同字段集合分开转换和聚合，不取字段交集，不为缺失观测补零。

浮点按现有约定转 float32；原始纳秒时间戳保留 int64；63 维手部关键点 reshape 为 [21,3]，图像不缩放。annotations 完整 JSON 序列化。这里的全部 feature 指源 `attributes.features` 声明的逐帧数据；相机标定已通过episode Parquet 的 `calibration` JSON 字符串列按集写入及聚合，详见[标准字段](../../ego2lerobot标准字段.md)和官方语义核实（本地分析记录，不随代码提供）。

## 帧率与筛选

顶层 `fps: 30` 定义输出帧率。`reader.filter.conditions.attributes.fps` 可省略（默认不限源帧率），也可设为 `30` 或 `[21,30]`；它只筛选源数据，与目标 fps 独立。

所有配置使用 `start: 0`、`stop: null`、`stride: 1`，保留全部有效源帧及其顺序，不抽帧、不复制、不插值。输出每集 `frame_index` 从 0 开始，`timestamp=frame_index/30`。例如 600 帧源 20 fps，输出仍是 600 帧，名义时长由 30 秒变为 20 秒；原始纳秒时间戳数值及 annotations 内部时间不变。

filter 保留本体和区分当前已统计结构所需的少量条件：有差异的图像尺寸或字段存在性；同一本体只有一种结构时只筛选本体。生成器省略共同条件和可由其他条件替代的重复检查，并验证全部已观察 schema 唯一匹配。`exists` 是筛选规则，不会写出存在标记；显式 null 算键存在。这些配置不再声明 `feature_schemas`：路由后、创建转换数据集前不做整份 schema 的精确比对，reader 按 episode 的 `zarr.json` 与 group 成员自动探测数值流与图像流，dtype 由 mapping 的 `astype` 归一。选片完全由 `filter` 决定，因此同一条件下出现未登记的 dtype 不会再提前报错；映射所需的 source 缺失仍会在解析该帧时报 `MappingError`（`value not found; tried ...`），数组损坏按转换错误处理。annotations 条数可变，源 fps 仍由可选 filter 独立控制。未知结构需要重新统计并生成配置。

本次精简将 16 份配置的条件总数由 458 项降为 35 项，每份 1–3 项；筛选验证报告（本地分析记录，不随代码提供）确认 47 种已观察 schema（450,360 集）唯一匹配，并保留全部源 feature。此项验证不重跑视频转换。

## 配置清单

| 配置 | 源 fps | episode 数 |
|---|---|---:|
| [eva_bimanual_480x640_30fps.yaml](eva_bimanual_480x640_30fps.yaml) | 30 | 2,627 |
| [eva_right_arm_480x640_30fps.yaml](eva_right_arm_480x640_30fps.yaml) | 30 | 88 |
| [human_bimanual_360x640_30fps_with_rgb_timestamp.yaml](human_bimanual_360x640_30fps_with_rgb_timestamp.yaml) | 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 | 355,926 |
| [human_bimanual_360x640_30fps_without_rgb_timestamp.yaml](human_bimanual_360x640_30fps_without_rgb_timestamp.yaml) | 30 | 41,612 |
| [human_bimanual_480x640_30fps_with_rgb_timestamp_with_aria_keypoints.yaml](human_bimanual_480x640_30fps_with_rgb_timestamp_with_aria_keypoints.yaml) | 30 | 1,884 |
| [human_bimanual_480x640_30fps_with_rgb_timestamp_without_aria_keypoints.yaml](human_bimanual_480x640_30fps_with_rgb_timestamp_without_aria_keypoints.yaml) | 30 | 36 |
| [human_bimanual_480x640_30fps_without_rgb_timestamp.yaml](human_bimanual_480x640_30fps_without_rgb_timestamp.yaml) | 30 | 15,078 |
| [human_bimanual_720x1280_30fps.yaml](human_bimanual_720x1280_30fps.yaml) | 30 | 7,700 |
| [human_left_arm_480x640_30fps_with_rgb_timestamp.yaml](human_left_arm_480x640_30fps_with_rgb_timestamp.yaml) | 30 | 333 |
| [human_left_arm_480x640_30fps_without_rgb_timestamp.yaml](human_left_arm_480x640_30fps_without_rgb_timestamp.yaml) | 30 | 278 |
| [human_right_arm_480x640_30fps_without_rgb_timestamp.yaml](human_right_arm_480x640_30fps_without_rgb_timestamp.yaml) | 30 | 1,734 |
| [human_right_arm_480x640_30fps_with_rgb_timestamp.yaml](human_right_arm_480x640_30fps_with_rgb_timestamp.yaml) | 30 | 318 |
| [yam_bimanual_480x640_30fps_with_rgb_timestamp.yaml](yam_bimanual_480x640_30fps_with_rgb_timestamp.yaml) | 19, 20, 21, 23, 24, 25, 28, 29, 30, 34, 42, 43, 44, 50, 54, 55, 56, 57, 58, 59, 60 | 2,766 |
| [yam_bimanual_480x640_30fps_without_rgb_timestamp.yaml](yam_bimanual_480x640_30fps_without_rgb_timestamp.yaml) | 30 | 13,043 |
| [yam_bimanual_480x848_30fps.yaml](yam_bimanual_480x848_30fps.yaml) | 30 | 6,695 |
| [yam_bimanual_720x1280_30fps.yaml](yam_bimanual_720x1280_30fps.yaml) | 30 | 242 |

各配置的完整原始字段列表、源 schema ID 及计数见 [index.json](index.json)。human_bimanual 480×640 带时间戳的数据分为有 Aria 关键点（1,884 集）和无 Aria 关键点（36 集）两份；两组均保留眼动数据。

## 手部关键点名称

按源字段名约定添加 `key_name`，每个字段为 21 行、每行 x/y/z 三个名称，映射层按行展开为 63 个 LeRobot feature 名称：

| 源字段 | 标准字段 | 名称使用的点序 |
|---|---|---|
| `<side>.obs_keypoints` | `observation.states.hand_world_pose_<side>` | EgoVerse 重排后的 canonical MANO：手腕、拇指、食指、中指、无名指、小指，各指从根部到指尖 |
| `<side>.obs_aria_keypoints` | `observation.states.hand_aria_keypoints_<side>` | Aria 原始点序：五个指尖、手腕、各指关节、掌心 |

名称添加 left/right 和 x/y/z 后缀，例如 `left_wrist_x`。本次仅增加名称，原数组不重排、不拟合、不变换坐标。点序依据为 [EgoVerse 官方实现](https://github.com/GaTech-RL2/EgoVerse/blob/9a4194b179836aab8653a1d922cdb24707e51cc5/egomimic/scripts/aria_process/aria_utils.py#L25-L80)。**这是按字段名采用的命名约定，不代表仅有 `obs_keypoints` 的全部历史数据已经确认使用 MANO 点序**；历史原始 Aria 数据可能使用同一字段名。

两组字段共存的数据及对应关系验证见关键点分析报告（本地分析记录，不随代码提供）。Aria 掌心和 MANO 拇指 CMC 没有一一对应点，其余 20 点按官方映射比较；拟合前后不要求坐标完全相等。

## action 和时间追溯

人体 `action` 使用已约定的全零占位：每个活动手臂 7 维，双臂 14 维；若要下一帧状态代理，可显式配置 `state_to_action`，它不是实际控制指令。机器人 `action` 为每个活动手臂当前帧 `cmd_joints[6]+cmd_gripper[1]`，同时独立保留所有 cmd 字段。

源 fps、目标 fps、源声明帧数、reader 窗口与时间轴方式保存在各集 `_conversion.json`。不创建 `observation.states.source_fps` 或 `observation.states.source_frame_index`。`info.json` 保留 LeRobot 的目标 fps 和实际 feature 定义。聚合不合并各集 `_conversion.json`，需要追溯时保留单集输出。

## 输出与运行

默认输出：`/data/lerobot/egoverse_20261009_30fps_video/<配置名>/{episodes,aggregated}/`。视频模式使用新的输出根目录，避免复用以前图像模式的已完成产物。

相机 feature 使用 `dtype: video`，配合 `writer.use_videos: true` 输出 `videos/<相机字段>/chunk-*/file-*.mp4`。目标 30 fps、原始分辨率和全部有效帧保持原有规则；默认采用安装的 LeRobot 0.6.0 编码器设置（AV1 / yuv420p / CRF 30），视频为有损压缩，不保证解码像素与源 JPEG 完全相等。数值、标注及 episode 标定的写入方式保持原有规则。仅将 `use_videos` 改为 true 而仍使用 `dtype: image`，不会把显式的 image 字段变为 video 字段。

视频聚合使用 LeRobot 后端（默认），同一配置内的视频按集拼接并更新视频时间偏移。当前 Ray Data 聚合后端不支持视频，不应显式选择 `--engine ray-data` 来聚合这些配置。旧的 image 产物不转换为 MP4，也不覆盖；新配置需要新输出路径。

当前依赖组合中，非图像聚合路径不能直接将 pandas Array2D 扩展列写回 Arrow，且扩展数组的默认拼接不支持不同集长。`convert/aggregate_compat.py` 仅在源 schema 含多维 Array 特征时启用：聚合拼接前临时转为普通列表行，写回时保留源 Arrow/HF schema。兼容处理只替换 LeRobot 聚合模块内的 pandas 和 writer 入口，退出后恢复；不修改 pandas/datasets 类或已安装依赖。这样保留 `[21,3]` 关键点，不需要展平为 63 维。

```bash
python -m ego2lerobot convert \
  -c ego2lerobot/configs/egoverse_20261009_30fps/human_bimanual_360x640_30fps_with_rgb_timestamp.yaml \
  --root /data/egoverse/episodes \
  --max-depth 1 --ray-address local --workers 2 --aggregate
```

不指定 `--aggregate` 时，每集输出一个独立的 LeRobot 数据集；指定时在同份配置内聚合，不同配置的 feature/图像维度可能不同，不合并。

## 配置来源与测试

这些 YAML 已包含转换所需的映射、筛选条件、允许的 feature schema 和标定约定，可以直接运行。专用生成器依赖 EgoVerse 的字段命名、相机名称和发布清单格式，属于本地分析工具，不随代码提供；正常转换不需要原始统计清单或生成器。

可提交的测试使用小型合成样例或本目录的配置，验证映射、目标帧率、元数据筛选、schema 校验及标定存储。全量发布清单审计和实数验证入口仅在本地维护。

## 相机标定

当前配置使用 `calibration.type: ego_egoverse`，并明确列出 source、各输出相机的 physical_camera、内参路径和外参的参考系/方向/单位。其适配器复用通用 mapped 标准化，仅增加 EgoVerse 源字段完整性检查；运行时不再使用本体名或矩阵指纹白名单。EVA 的 left/right 明确配置为前相机到左右基座，YAM 配置为前相机到 left_base，指纹检查仅保留在发布审计工具。标准 K、R、t 等按 episode 写入 Parquet 的 calibration 字符串列和 calibration_version 整数列，字段格式为版本 2（4 值内参 + 独立畸变字段）。聚合逐集检查重编号与标定；恢复检查内容及相机尺寸。缺失项省略、不补造矩阵；旧产物无有效标定列时需重建。通用配置与扩展接口见 [标定说明](../../README_ego.md#episode-相机标定)。

## 验证

公共回归不依赖本地发布清单：

```bash
python -m unittest discover -s ego2lerobot/tests -v
python -m ego2lerobot.demo.verify_dataset --config <配置.yaml> --dataset-root <单集输出>
python -m ego2lerobot.demo.verify_dataset --config <配置.yaml> --summary <_run_summary.json>
```

验证器默认检查 metadata、values、images、calibration，可用 `--checks metadata,values` 选择；无标定配置时记录为不适用。常见数值映射独立构造期望值，复杂映射会标记为 `mapping_replay`。视频检查全帧解码和帧时间，源图像只抽首/中/尾比较，有损误差阈值可配置；不等价于逐像素无损一致。

全量 inventory 审计、真实样本运行记录及历史迁移证据仅保留在本地分析目录，不计为本次公共回归或全部配置的视频实转证据。
