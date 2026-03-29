# Time-Bucketed Top-k Server Test Guide

本文档面向“代码在本地、实际运行在服务器”的场景，说明如何在服务器上逐步测试新加的时间分桶 Top-k 逻辑。

目标不是一上来就跑全量，而是按下面 4 个层级逐步验证：

1. 环境和命令入口可用
2. 小样本冒烟测试可跑通
3. 新逻辑与旧逻辑相比，确实改变了阶段标签分布
4. 再做中等规模和全量运行

## 0. 最重要的注意事项

`lerobot-value-infer` 会把 `value / advantage / indicator` 直接写回数据集 parquet 文件。

所以第一次测试时，不要直接对唯一的一份生产数据集动手。建议二选一：

1. 使用数据集副本进行测试
2. 至少使用全新的字段名，避免覆盖已有字段

建议 smoke test 时使用类似下面这样的字段名：

```text
complementary_info.value_global_smoke
complementary_info.advantage_global_smoke
complementary_info.acp_indicator_global_smoke

complementary_info.value_tb_smoke
complementary_info.advantage_tb_smoke
complementary_info.acp_indicator_tb_smoke
```

## 1. 服务器准备

假设你已经把仓库同步到服务器，例如：

```bash
/workspace/Evo-RL
```

下面所有命令都在仓库根目录执行：

```bash
cd /workspace/Evo-RL
```

### 1.1 创建环境

你可以用 `conda`、`venv` 或你自己的环境管理方式。下面只给一个通用示例：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 1.2 安装项目

最稳妥的方式是 editable install：

```bash
pip install -e .
```

`pistar06` 的 value 推理会依赖 `transformers`。如果服务器环境里没有，建议补上：

```bash
pip install -e ".[transformers-dep]"
```

如果你已经有自己的环境并确认依赖齐全，这一步可以跳过。

### 1.3 验证命令入口

项目里 `lerobot-value-infer` 已经注册成 console script。

先执行：

```bash
which lerobot-value-infer
```

如果能找到，就说明 console script 可用。

如果找不到，也没关系，可以直接用模块方式：

```bash
python -m lerobot.scripts.lerobot_value_infer --help
```

以后文档里提到的 `lerobot-value-infer`，你都可以替换成：

```bash
python -m lerobot.scripts.lerobot_value_infer
```

### 1.4 验证 Python 侧导入

先确认最关键的模块能导入：

```bash
python - <<'PY'
from lerobot.configs.value import ValueInferenceACPConfig
from lerobot.scripts.lerobot_value_infer import run_value_inference_pipeline
print("import ok")
print("default threshold_mode =", ValueInferenceACPConfig().threshold_mode)
PY
```

期望输出里至少要有：

```text
import ok
default threshold_mode = task_global
```

### 1.5 验证 GPU 和 torch

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device count:", torch.cuda.device_count())
    print("device 0:", torch.cuda.get_device_name(0))
PY
```

如果这里 `cuda available: False`，也不是不能测试，但 value inference 会慢很多。第一次功能冒烟可以用 CPU，正式测试建议 GPU。

## 2. 准备测试对象

### 2.1 选一个可写的数据集副本

如果你已经在服务器上有一份本地数据集目录，建议先复制一份：

```bash
cp -r /path/to/original_dataset /path/to/test_dataset_tb
```

如果数据集很大，不方便复制整份，那最少要保证：

1. 你知道这次会往里面写新字段
2. 你使用的是新的 `value_field / advantage_field / indicator_field`

### 2.2 选一个现成的 value checkpoint

你需要一份已经训练好的 value checkpoint，例如：

```text
outputs/value_train/<RUN_NAME>
```

或者它的 checkpoint 目录。

### 2.3 先只测少量 episode

第一次别跑全量。建议先取 3 到 10 个 episode 做 smoke test。

因为 `dataset.episodes` 是列表，最稳妥的做法是使用 JSON 配置文件，而不是手写复杂命令行参数。

## 3. 准备第一组测试配置

建议你先做两组配置：

1. `task_global` 旧逻辑基线
2. `time_bucketed` 新逻辑测试

二者只改阈值模式，其余尽量保持一致，这样方便比较。

### 3.1 创建旧逻辑 smoke config

新建：

```text
configs/value_infer_global_smoke.json
```

内容示例：

```json
{
  "dataset": {
    "repo_id": "local/my_dataset",
    "root": "/path/to/test_dataset_tb",
    "episodes": [0, 1, 2, 3, 4],
    "download_videos": false,
    "success_field": "episode_success",
    "default_success": "failure"
  },
  "inference": {
    "checkpoint_path": "outputs/value_train/my_value_run",
    "checkpoint_ref": "last"
  },
  "runtime": {
    "device": "cuda",
    "batch_size": 8,
    "num_workers": 2
  },
  "acp": {
    "enable": true,
    "n_step": 50,
    "positive_ratio": 0.3,
    "threshold_mode": "task_global",
    "force_intervention_positive": true,
    "value_field": "complementary_info.value_global_smoke",
    "advantage_field": "complementary_info.advantage_global_smoke",
    "indicator_field": "complementary_info.acp_indicator_global_smoke",
    "c_fail_coef": 1.0
  },
  "viz": {
    "enable": false,
    "episodes": "all",
    "overwrite": false,
    "vcodec": "libsvtav1",
    "frame_storage_mode": "memory",
    "smooth_window": 1
  },
  "output_dir": "outputs/value_infer/global_smoke",
  "job_name": "value_infer_global_smoke",
  "seed": 1000,
  "rename_map": {}
}
```

### 3.2 创建时间分桶 smoke config

新建：

```text
configs/value_infer_tb_smoke.json
```

内容示例：

```json
{
  "dataset": {
    "repo_id": "local/my_dataset",
    "root": "/path/to/test_dataset_tb",
    "episodes": [0, 1, 2, 3, 4],
    "download_videos": false,
    "success_field": "episode_success",
    "default_success": "failure"
  },
  "inference": {
    "checkpoint_path": "outputs/value_train/my_value_run",
    "checkpoint_ref": "last"
  },
  "runtime": {
    "device": "cuda",
    "batch_size": 8,
    "num_workers": 2
  },
  "acp": {
    "enable": true,
    "n_step": 50,
    "positive_ratio": 0.3,
    "threshold_mode": "time_bucketed",
    "num_buckets": 4,
    "min_bucket_samples": 16,
    "bucket_anneal_eta": 0.0,
    "fallback_to_global_threshold": true,
    "force_intervention_positive": true,
    "value_field": "complementary_info.value_tb_smoke",
    "advantage_field": "complementary_info.advantage_tb_smoke",
    "indicator_field": "complementary_info.acp_indicator_tb_smoke",
    "c_fail_coef": 1.0
  },
  "viz": {
    "enable": false,
    "episodes": "all",
    "overwrite": false,
    "vcodec": "libsvtav1",
    "frame_storage_mode": "memory",
    "smooth_window": 1
  },
  "output_dir": "outputs/value_infer/tb_smoke",
  "job_name": "value_infer_tb_smoke",
  "seed": 1000,
  "rename_map": {}
}
```

## 4. 第一次冒烟测试

### 4.1 先跑旧逻辑基线

```bash
lerobot-value-infer --config_path=configs/value_infer_global_smoke.json
```

如果你用模块方式：

```bash
python -m lerobot.scripts.lerobot_value_infer --config_path=configs/value_infer_global_smoke.json
```

### 4.2 你应该关注什么

正常情况下，日志里应该能看到这些信号：

1. 配置被正确打印
2. dataset 正常加载
3. checkpoint 正常解析
4. 开始 value inference
5. 输出 `Predicted value stats`
6. 输出 `ACP stats`
7. 输出 `Wrote value annotations to dataset root`

如果这一步都没跑通，先不要往下做时间分桶测试。

### 4.3 再跑时间分桶版本

```bash
lerobot-value-infer --config_path=configs/value_infer_tb_smoke.json
```

你需要额外确认日志里出现这一类信息：

```text
ACP thresholding | mode=time_bucketed default_num_buckets=...
```

这说明你真的进入了新的时间分桶逻辑，而不是还在走旧路径。

## 5. 冒烟测试完成后的第一轮检查

### 5.1 检查字段是否被写回

运行：

```bash
python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "local/my_dataset"
root = "/path/to/test_dataset_tb"

ds = LeRobotDataset(repo_id=repo_id, root=root, download_videos=False)
cols = ds.hf_dataset.column_names

targets = [
    "complementary_info.value_global_smoke",
    "complementary_info.advantage_global_smoke",
    "complementary_info.acp_indicator_global_smoke",
    "complementary_info.value_tb_smoke",
    "complementary_info.advantage_tb_smoke",
    "complementary_info.acp_indicator_tb_smoke",
]

for field in targets:
    print(field, field in cols)
PY
```

期望看到这些字段都是 `True`。

### 5.2 检查 indicator 是否真的是 0/1

```bash
python - <<'PY'
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "local/my_dataset"
root = "/path/to/test_dataset_tb"

for field in [
    "complementary_info.acp_indicator_global_smoke",
    "complementary_info.acp_indicator_tb_smoke",
]:
    ds = LeRobotDataset(repo_id=repo_id, root=root, download_videos=False)
    arr = np.asarray(ds.hf_dataset[field]).reshape(-1)
    uniq = sorted(set(arr.tolist()))
    print(field, "unique =", uniq[:10])
    print(field, "positive_ratio =", float(arr.mean()))
PY
```

这里至少要满足：

1. 取值只包含 `0` 和 `1`
2. `positive_ratio` 不要是全 `0` 或全 `1`

## 6. 验证“新逻辑确实生效”

这一步是整个测试流程里最关键的一步。

仅仅“能跑通”还不够。你要确认时间分桶真的改变了阶段标签分布，而不是只是又写了一份和旧逻辑几乎一样的字段。

### 6.1 运行对比脚本

下面这个脚本会：

1. 读取旧逻辑和新逻辑的 `indicator`
2. 重新按时间桶划分帧
3. 统计每个任务、每个桶里的正样本数量

你只需要把 `repo_id`、`root`、`default_num_buckets` 和 `task_overrides` 改成你自己的即可。

```bash
python - <<'PY'
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "local/my_dataset"
root = "/path/to/test_dataset_tb"
default_num_buckets = 4
task_overrides = {
    # "peg_insert": 6,
    # "usb_insert": 5,
}

global_field = "complementary_info.acp_indicator_global_smoke"
bucket_field = "complementary_info.acp_indicator_tb_smoke"
task_index_feature = "task_index"

ds = LeRobotDataset(repo_id=repo_id, root=root, download_videos=False)
raw = ds.hf_dataset.with_format(None)

episode_indices = np.asarray(raw["episode_index"], dtype=np.int64).reshape(-1)
frame_indices = np.asarray(raw["frame_index"], dtype=np.int64).reshape(-1)
task_indices = np.asarray(raw[task_index_feature], dtype=np.int64).reshape(-1)
global_ind = np.asarray(raw[global_field]).reshape(-1)
bucket_ind = np.asarray(raw[bucket_field]).reshape(-1)

episodes = ds.meta.episodes.with_format(None)[:]
episode_length = {
    int(ep_idx): int(length)
    for ep_idx, length in zip(episodes["episode_index"], episodes["length"], strict=True)
}

task_index_to_name = {}
for task_name in ds.meta.tasks.index:
    task_idx = int(ds.meta.tasks.loc[task_name].task_index)
    task_index_to_name[task_idx] = str(task_name)

task_name_to_index = {v: k for k, v in task_index_to_name.items()}
task_override_by_index = {task_name_to_index[k]: v for k, v in task_overrides.items() if k in task_name_to_index}

bucket_indices = np.zeros_like(frame_indices)
for i in range(len(frame_indices)):
    ep_idx = int(episode_indices[i])
    task_idx = int(task_indices[i])
    T = episode_length[ep_idx]
    M = int(task_override_by_index.get(task_idx, default_num_buckets))
    bucket_indices[i] = min((int(frame_indices[i]) * M) // T, M - 1)

rows = []
for task_idx in sorted(set(task_indices.tolist())):
    task_name = task_index_to_name.get(int(task_idx), f"task_{task_idx}")
    buckets = sorted(set(bucket_indices[task_indices == task_idx].tolist()))
    for bucket_idx in buckets:
        mask = (task_indices == task_idx) & (bucket_indices == bucket_idx)
        total = int(mask.sum())
        global_pos = int(global_ind[mask].sum())
        bucket_pos = int(bucket_ind[mask].sum())
        rows.append((task_name, int(bucket_idx), total, global_pos, bucket_pos))

print("task | bucket | total | global_pos | bucketed_pos")
for row in rows:
    print(" | ".join(map(str, row)))
PY
```

### 6.2 你应该怎样解读结果

理想情况下，在长轨迹任务的前几个桶里，你会看到：

- `global_pos` 很少，甚至是 0
- `bucketed_pos` 明显比 `global_pos` 多

这说明时间分桶确实把早期阶段的相对高优势样本保留下来了。

如果所有桶里 `global_pos` 和 `bucketed_pos` 几乎一模一样，通常有几种可能：

1. `num_buckets=1`
2. `bucket_anneal_eta=1.0`
3. 数据集本身轨迹很短，阶段差异不明显
4. `min_bucket_samples` 设太高，几乎所有桶都回退到了全局阈值

## 7. 第二轮测试：带可视化做人工检查

如果你想更直观地确认时间分桶有没有把阶段标签分散开，可以再对极少量 episode 打开 `viz`。

建议单独复制一份 config，例如：

```text
configs/value_infer_tb_viz_smoke.json
```

把下面这些参数打开：

```json
"viz": {
  "enable": true,
  "episodes": "0,1",
  "overwrite": true,
  "vcodec": "libsvtav1",
  "frame_storage_mode": "memory",
  "smooth_window": 1
}
```

再运行：

```bash
lerobot-value-infer --config_path=configs/value_infer_tb_viz_smoke.json
```

看生成的视频时，重点不是只看末尾阶段，而是看：

1. 早期接触前后是否出现了更多高亮正样本
2. 中间对齐或姿态调整阶段是否也出现正样本
3. 是否不再像旧逻辑那样几乎全部挤在最后阶段

## 8. 第三轮测试：任务级不同 M

当单一 `M` 验证没问题后，再测试任务级不同桶数。

例如把 config 改成：

```json
"acp": {
  "enable": true,
  "n_step": 50,
  "positive_ratio": 0.3,
  "threshold_mode": "time_bucketed",
  "num_buckets": 4,
  "num_buckets_by_task": {
    "pick_bottle": 3,
    "peg_insert": 6
  },
  "min_bucket_samples": 16,
  "bucket_anneal_eta": 0.0,
  "fallback_to_global_threshold": true,
  "value_field": "complementary_info.value_tb_taskmix",
  "advantage_field": "complementary_info.advantage_tb_taskmix",
  "indicator_field": "complementary_info.acp_indicator_tb_taskmix",
  "c_fail_coef": 1.0
}
```

再运行：

```bash
lerobot-value-infer --config_path=configs/value_infer_tb_taskmix_smoke.json
```

这一步重点检查：

1. 日志里没有报任务名不存在
2. 输出结果符合你的任务先验
3. 长任务确实有更细的阶段分布，短任务没有被过度切碎

## 9. 第四轮测试：退火

当纯时间分桶跑通后，再测退火版本。

建议复制一份 config，把：

```json
"bucket_anneal_eta": 0.5
```

写入新配置里，然后运行：

```bash
lerobot-value-infer --config_path=configs/value_infer_tb_eta05_smoke.json
```

你需要确认的是：

1. 结果仍然不是完全退化到旧逻辑
2. 但比纯时间分桶更平滑
3. 早期桶里依然能保留部分正样本，只是没有纯桶模式那么激进

如果你再测一份：

```json
"bucket_anneal_eta": 1.0
```

那它理论上应非常接近旧逻辑，可作为一个很好的消融对照。

## 10. 中等规模测试

当上面的 smoke test 都通过以后，再扩大到中等规模，例如：

- 50 个 episode
- 或者每个任务 20 到 50 个 episode

这一步的目的不是最终训练，而是检查：

1. 运行时间是否可接受
2. 显存占用是否稳定
3. 小桶回退逻辑是否频繁触发
4. 各任务的正样本比例是否合理

建议此时把 `runtime.batch_size` 逐步调到你服务器上真实可用的值，而不是一直用 `8`。

## 11. 全量测试

只有在前面都确认没问题后，再去掉 `dataset.episodes` 限制，跑全量：

```json
"episodes": null
```

或者直接删除这个字段。

然后用正式字段名运行，例如：

```json
"value_field": "complementary_info.value_tb4",
"advantage_field": "complementary_info.advantage_tb4",
"indicator_field": "complementary_info.acp_indicator_tb4"
```

建议全量前记录好：

1. 当前配置文件
2. 对应代码 commit
3. checkpoint 路径
4. 数据集路径

避免后面实验无法复现。

## 12. 最小验收标准

如果你只是想判断“这个功能已经可用”，最小验收标准可以定成下面这些。

### A. 跑通标准

1. `lerobot-value-infer` 可以成功结束
2. 数据集中成功写入新的 `value / advantage / indicator` 字段
3. `indicator` 只包含 `0/1`

### B. 功能标准

1. 日志中出现 `mode=time_bucketed`
2. 时间分桶版本和旧逻辑版本的 `indicator` 不完全相同
3. 在长轨迹任务的前几个桶里，`bucketed_pos` 高于 `global_pos`

### C. 稳定性标准

1. 没有出现因任务名错误导致的 override 失败
2. 没有出现字段写回异常
3. 没有出现显存反复爆掉

## 13. 常见问题与排查

### 问题 1：`lerobot-value-infer` 命令找不到

用模块方式代替：

```bash
python -m lerobot.scripts.lerobot_value_infer --config_path=...
```

### 问题 2：报 `transformers is not installed`

安装 transformers 相关依赖：

```bash
pip install -e ".[transformers-dep]"
```

### 问题 3：日志里没有出现 `mode=time_bucketed`

优先检查：

1. 配置文件里是不是还写着 `task_global`
2. 你运行的是不是旧的 config
3. 命令里有没有把 `config_path` 指错

### 问题 4：时间分桶结果和全局结果几乎一样

优先检查：

1. `num_buckets` 是否设成了 `1`
2. `bucket_anneal_eta` 是否设成了 `1.0`
3. `min_bucket_samples` 是否太大
4. 数据集 episode 是否太短

### 问题 5：担心污染原始数据

解决办法：

1. 先复制数据集目录
2. 或至少使用新的字段名做测试

## 14. 推荐的测试顺序

如果你只想知道“先做哪一步”，直接按这个顺序执行即可：

1. 在服务器上安装代码并验证导入
2. 准备可写的数据集副本
3. 跑 `task_global` 的 5-episode smoke test
4. 跑 `time_bucketed` 的 5-episode smoke test
5. 检查新字段是否写回
6. 用对比脚本检查每个桶的正样本分布
7. 打开 1 到 2 个 episode 的 viz 做人工检查
8. 测任务级不同 `M`
9. 测 `eta=0.5`
10. 放大到 50 个 episode
11. 最后再跑全量

## 15. 你可以直接复制使用的最简命令集

### 导入检查

```bash
python - <<'PY'
from lerobot.configs.value import ValueInferenceACPConfig
print(ValueInferenceACPConfig().threshold_mode)
PY
```

### 旧逻辑 smoke test

```bash
lerobot-value-infer --config_path=configs/value_infer_global_smoke.json
```

### 新逻辑 smoke test

```bash
lerobot-value-infer --config_path=configs/value_infer_tb_smoke.json
```

### 字段检查

```bash
python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo_id="local/my_dataset", root="/path/to/test_dataset_tb", download_videos=False)
for field in [
    "complementary_info.acp_indicator_global_smoke",
    "complementary_info.acp_indicator_tb_smoke",
]:
    print(field, field in ds.hf_dataset.column_names)
PY
```

### 桶分布对比

使用第 6 节的对比脚本。

---

如果你后面要做正式实验，推荐你把：

- `global_smoke`
- `tb_smoke`
- `tb_taskmix_smoke`
- `tb_eta05_smoke`

这些配置文件都保留下来。这样后面每个实验版本都能复现，不会混乱。
