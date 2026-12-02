# lerobot_transform_feature

在已有的 LeRobot v3 数据集上，把若干字段 concat / stack 起来，再经过与转换链路
相同的 transform（`astype`、`reshape`、`scale`、`clip`、`slice`、`transpose` …，
以及时间维度的 `state_to_action`），生成一个新的 feature，并同步更新：

- `data/**/*.parquet`：新增 / 覆盖的列；
- `meta/info.json`：`dtype` / `shape` / `names`；
- `meta/stats.json`：该 feature 的数据集级统计；
- `meta/episodes/**/*.parquet`：`stats/<feature>/{min,max,mean,std,count,q01…}` 列。

## 用法

在仓库根目录执行：

```bash
# 只校验配置、打印解析结果和首批数据，不写任何文件
python lerobot_transform/lerobot_transform_feature.py \
    lerobot_transform/config.yaml --dry-run

# 复制源数据集到 <paths.curated_root>/<dataset.name>，在副本上加 feature
python lerobot_transform/lerobot_transform_feature.py \
    lerobot_transform/config.yaml

# 直接改源数据集
python lerobot_transform/lerobot_transform_feature.py \
    lerobot_transform/config.yaml --in-place

# 输出目录已存在时覆盖它
python lerobot_transform/lerobot_transform_feature.py \
    lerobot_transform/config.yaml --force
```

其他参数：`--output-root PATH`（显式指定输出目录）、`--log-level DEBUG`。

## 配置

```yaml
paths:
  source_root: /path/to/data          # 源数据根目录
  curated_root: /tmp/ego_curated      # 输出写到 curated_root/<dataset.name>

dataset:
  name: ego
  repo_id: lerobot_2025-09-20-17-42-51-000000-e541b2f603
  subdir: ego-data-example            # 源数据集在 source_root/subdir/<dir>
  adapter: lerobot_v3                 # 目前只支持 lerobot_v3
  robot_type: ego_egoverse

transforms:
  - input: [obs.ee_pose_left, obs.ee_pose_right]   # 输入字段，可写一个或多个
    output: action                                 # 生成 / 覆盖的 feature
    combine: concat                                # concat | stack | first
    axis: 0                                        # concat/stack 的轴，默认 0；-1 为最后一维
    key_name: [left_x, ..., right_qw]              # 每一维的名字 -> info.json 的 names
    transforms:
      - op: state_to_action                        # action[t] = state[t+1]，episode 末尾复用最后一帧
      - op: astype
        dtype: float32
      - op: reshape
        shape: [14]
```

`axis` 让不同宽度的同形数组直接拼接，例如把 `[21, 3]` 的位置和 `[21, 4]`
的旋转按关键点配起来，不需要先转置：

```yaml
transforms:
  - input: [observation.state.hand_left_world, observation.state.hand_left_world_rotation]
    output: observation.state.hand_left_world   # [21, 7]
    combine: concat
    axis: -1
```

## episode_metadata（calibration 字段）

可选的 `episode_metadata` 把每个 episode 一条的相机外参写进
`meta/episodes/*/*.parquet` 的 `calibration`（JSON 字符串）和
`calibration_version`（int32）列。目前支持把逐帧位姿 feature
（`[x, y, z, qw, qx, qy, qz]`，camera_to_world `T_wc`）转成 4x4 外参：

```yaml
episode_metadata:
  camera_extrinsics/head_left:
    input: observation.state.head_left_camera  # 可以是本次 transforms 的输出
    format: extrinsics                         # 4x4 T_wc
    frame: first                               # 取 episode 首帧
    reference_frame: world                     # T_wc 所在的参考系
```

- `T_wc` 以 `camera_to_reference`、米为单位写入 `calibration`，不再生成
  `camera_extrinsics/<camera>` 列。
- `input` 可以引用源数据集已有的 feature，也可以引用同一个配置文件里
  `transforms` 刚生成的 feature。
- 源数据集已有的 `camera_intrinsics/<camera>` 列（8 值
  `[fx, fy, cx, cy, k1, k2, p1, p2]`）会自动迁移到同一 `calibration` 对象：
  内参变为 `[fx, fy, cx, cy, k1, k2, p1, p2, 0]`，并补 `name` 与
  `image_width` / `image_height`。迁移后这些列从 episodes parquet 中删除。
- `calibration` 的相机键使用 `observation.images.<camera>`，由列名后缀与
  `info.json` 的图像 feature 匹配；匹配不到会报错。
- 除这里声明的列和 `stats/<输出>/*` 外，`meta/episodes` 的其它列
  （`quality/*`、视频区间、uuid…）原样保留，写回后会逐列校验。

字段名解析规则：先精确匹配数据集里的 feature 名；再尝试
`obs.X → observation.state.X` / `observation.X`，`state.X → observation.state.X`；
最后做唯一后缀匹配（`ee_pose_left → observation.state.ee_pose_left`）。匹配不到或
匹配到多个都会直接报错并列出候选。也可以在 `dataset.aliases` 里显式映射：

```yaml
dataset:
  aliases:
    obs.ee_pose_left: observation.state.ee_pose_left
```

单个输入也可以带自己的 transform（在 combine 之前应用，不允许时间维度 op）：

```yaml
transforms:
  - input:
      - field: observation.state.hand_left_world
        transforms: [{op: reshape, shape: [63]}]
      - field: observation.state.hand_right_world
        transforms: [{op: reshape, shape: [63]}]
    output: observation.state.hand_keypoints
    combine: concat
    dtype: float32
```

## 注意

- 一次运行里所有 transform 都读取运行开始时的数据，互相看不到对方的新列；
  覆盖已有 feature 也是先算后替换。
- `state_to_action` 只在 feature 级 `transforms` 里允许，按 `episode_index` 分段、
  在 episode 末尾裁剪（与 `ego_egoverse.yaml` 的转换语义一致）。
- 同一个 episode 不会跨 data 文件（LeRobot v3 的写入方式）；脚本会检查，遇到
  跨文件的情况直接报错，不做猜测。
- 写 parquet 用临时文件 + rename，中途失败不会留下半个文件；复制数据集优先用
  hard link，跨文件系统时退化为拷贝。
