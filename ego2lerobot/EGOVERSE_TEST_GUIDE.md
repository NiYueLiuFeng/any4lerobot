# EgoVerse → LeRobot 验证

全部命令在仓库根目录执行。“1 条”指一个完整 episode，不是 1 帧。

## 1. 环境与路径

测试数据位于 `/mnt/cloudrobo/sfs_turbo_wam/cloudrobo-wam/raw/EgoVerse/egoverse_test_data/`，仅包含 **160 个原始 episode 目录，16 种配置各 10 条，约 11.20 GiB**。保留完整源数据，未裁帧。

直接使用项目正式配置，**无需复制或修改 YAML**。命令行路径优先于配置：

| 参数 | 用途 |
| --- | --- |
| `--root` | 输入目录或单个 episode 的 `zarr.json`；可重复传入 |
| `--output-root` | convert 的单集输出根目录；aggregate 时为已有单集的查找目录 |
| `--aggregate-output` | 聚合数据集输出目录 |

```bash
cd /mnt/cloudrobo/sfs_turbo_wam/f00852080/project/any4lerobot
conda activate /opt/miniconda3/envs/ego2lerobot

# 全新环境才执行以下三行：
# conda create -n ego2lerobot python=3.12 -y
# conda activate ego2lerobot
# python -m pip install -r ego2lerobot/requirements.txt

ffmpeg -version
ffprobe -version
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

DATA="/mnt/cloudrobo/sfs_turbo_wam/cloudrobo-wam/raw/EgoVerse/egoverse_test_data"
CONFIGS="$PWD/ego2lerobot/configs/egoverse_20261009_30fps"
PROFILE=human_bimanual_360x640_30fps_without_rgb_timestamp
CFG="$CONFIGS/$PROFILE.yaml"
OUTBASE="/tmp/egoverse_lerobot_test"  # 可改为自己的输出位置
OUT="$OUTBASE/$PROFILE"
ONE=692e98937641010d04354577
```

每份配置通过 filter 从混合目录筛选自己的 10 条。不同配置分别转换、聚合，不能将不同 feature schema 的 160 集直接合成一个数据集。目标统一为名义 30 fps，不自动重采样。

## 2. 检查发现数量

```bash
# 应发现 10 条，不启动 Ray，不写转换产物。
python -m ego2lerobot discover -c "$CFG" --root "$DATA" --max-depth 1

# 预览 5 条的转换计划。--max-files 在 reader 筛选后限量。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 --max-files 5 \
  --output-root "$OUT/first5" --dry-run
```

## 3. 本机 Ray：单集、批量、限量和聚合

`--ray-address local` 自动启动独立的本机 Ray，不连接远端集群，无需手动启动节点。

```bash
# 单个 episode，不聚合。Zarr 以根 zarr.json 作为单文件入口。
python -m ego2lerobot convert -c "$CFG" --root "$DATA/$ONE/zarr.json" \
  --output-root "$OUT/single" --ray-address local --workers 1

# 此配置的全部 10 条，不聚合。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 \
  --output-root "$OUT/episodes" --ray-address local --workers 2

# 固定 5 条完整 episode，不聚合。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 --max-files 5 \
  --output-root "$OUT/first5" --ray-address local --workers 2

# 全部 10 条，转换后聚合。已完成的单集会跳过并参与聚合。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 \
  --output-root "$OUT/episodes" --aggregate-output "$OUT/aggregated" \
  --ray-address local --workers 2 --aggregate

# 已有单集时独立聚合，默认 LeRobot 后端，此步骤不启动 Ray。
python -m ego2lerobot aggregate -c "$CFG" --output-root "$OUT/episodes" \
  --aggregate-output "$OUT/aggregated" --engine lerobot
```

需要跑完全部 160 条时，逐配置调用正式入口：

```bash
for C in "$CONFIGS"/*.yaml; do
  NAME=$(basename "$C" .yaml)
  python -m ego2lerobot convert -c "$C" --root "$DATA" --max-depth 1 \
    --output-root "$OUTBASE/$NAME/episodes" --aggregate-output "$OUTBASE/$NAME/aggregated" \
    --ray-address local --workers 2 --aggregate || break
done
```

不需要聚合时去掉 `--aggregate`。每次运行的摘要位于指定 `--output-root` 下的 `_run_summary.json`，每个成功单集位于其下的 `<task_id>/`。

## 4. 使用已有 Ray 集群／远端节点

所有节点需具备相同环境，并能按同一绝对路径访问项目、配置、输入和输出。**多节点不要使用上面的 `/tmp` 输出路径**，先改为共享路径，例如：

```bash
OUT="/mnt/cloudrobo/sfs_turbo_wam/f00852080/project/lerobot_validation/$PROFILE"

# 在已有集群的 head 上提交 5 条，不聚合。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 --max-files 5 \
  --output-root "$OUT/cluster5" --ray-address auto --workers 2
```

新建集群时，分别在 head 和远端 worker 上执行：

```bash
# head：启动一次。
ray start --head --port=6379 --num-cpus=8

# 远端 worker：替换为实际 head IP。
ray start --address=10.0.0.10:6379 --num-cpus=8

# driver：同样替换 head IP；单集、限量等参数与本机方式一致。
python -m ego2lerobot convert -c "$CFG" --root "$DATA" --max-depth 1 \
  --output-root "$OUT/episodes" --aggregate-output "$OUT/aggregated" \
  --ray-address 10.0.0.10:6379 --workers 2 --aggregate
```

这些配置输出 video，聚合使用默认 `lerobot` 后端；`--engine ray-data` 暂不支持视频聚合。

## 5. 验证结果

检查 `_run_summary.json`：应为 `failed=0`；首次转换通常是 `ok=1/5/10`，重复执行可能为 `skipped`。成功数据集带 `_SUCCESS`。按上面的全部 10 条命令聚合后，集数应为 10。

```bash
# 单集：从摘要取得实际产物路径。
SINGLE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["committed_order"][0]["output_path"])' "$OUT/single/_run_summary.json")
python -m ego2lerobot.demo.verify_dataset --config "$CFG" --dataset-root "$SINGLE"

# 聚合：显式指定实际聚合目录，不依赖 YAML 默认输出位置。
python -m ego2lerobot.demo.verify_dataset --config "$CFG" \
  --summary "$OUT/episodes/_run_summary.json" --aggregate-output "$OUT/aggregated" \
  --report "$OUT/verification.json"
```

检查通过时输出 `status: passed`。默认检查元数据、数值、图像/视频和标定；复杂变换标记为 `mapping_replay`。视频完整解码核对数量和时间，首/中/尾画面按有损误差检查。

已实测：16 份配置各发现 10 条；本机 Ray 转换、聚合及回读 5 条、288 帧通过，独立非 Ray 聚合通过。历史测试产物已清理；未实转全部 160 条，未连接真实远端集群。
