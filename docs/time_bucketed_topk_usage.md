# Time-Bucketed Top-k Usage

本文档说明 `lerobot-value-infer` 中新增的时间分桶 Top-k 阶段感知优势筛选如何使用、如何配置，以及它在实际运行时如何工作。

## 1. 改动概览

当前 `value model` 的主干结构没有修改，`value` 的训练方式也没有修改。

本次改动发生在 `value inference` 的后处理阶段：

1. 先由 value model 预测每一帧的 `value`
2. 再按原有方式构造 dense reward
3. 再计算 `n-step advantage`
4. 最后把 `advantage` 二值化成 `indicator`

原先第 4 步是：

- 对每个任务收集全轨迹范围内的 `advantage`
- 计算一个任务级全局阈值
- 用 `advantage >= threshold` 打正样本

现在新增的时间分桶 Top-k 是：

- 先按任务分组
- 再按归一化时间把轨迹切成多个时间桶
- 每个任务的每个时间桶单独计算阈值
- 再用 `advantage >= bucket_threshold` 打正样本

这样做的目的是避免长轨迹任务中高优势样本过度集中在后期阶段，导致早期阶段缺少正样本监督。

## 2. 新增参数

新增参数位于 `acp` 配置下。

### `acp.threshold_mode`

控制阈值生成模式。

- `task_global`
  旧逻辑。按任务全局做 Top-k，不分时间阶段。
- `time_bucketed`
  新逻辑。按任务和时间桶联合做 Top-k。

### `acp.num_buckets`

默认时间桶数，即默认的 `M`。

- 当没有给某个任务单独指定桶数时，使用这个值。
- 设为 `1` 时，时间分桶会退化成单桶，相当于旧逻辑。

### `acp.num_buckets_by_task`

按任务单独指定桶数。

- 类型：`dict[str, int]`
- key 是任务名，不是 task index
- value 是该任务使用的桶数

例如：

```json
{
  "pick_bottle": 4,
  "peg_insert": 6,
  "usb_insert": 5
}
```

### `acp.min_bucket_samples`

每个桶允许计算分位数阈值的最小样本数。

- 如果一个桶里的样本数小于这个值，并且开启了回退，那么该桶不使用自己的桶阈值，而使用对应任务的全局阈值。

### `acp.bucket_anneal_eta`

桶阈值向全局阈值退火的系数，范围 `[0, 1]`。

阈值计算方式是：

```text
final_threshold = (1 - eta) * bucket_threshold + eta * global_threshold
```

- `eta = 0.0`
  纯分桶阈值
- `eta = 1.0`
  完全退化成任务级全局阈值
- `0 < eta < 1`
  桶阈值与全局阈值的加权混合

### `acp.fallback_to_global_threshold`

控制小桶样本不足时是否回退到全局阈值。

- `true`
  桶样本太少时更稳
- `false`
  即使桶里样本少，也强行用桶内分位数

## 3. 实际运行流程

当 `--acp.threshold_mode=time_bucketed` 时，`lerobot-value-infer` 的内部流程如下。

### 第一步：预测 value

对数据集中的每一帧执行 value model 推理，得到：

- `complementary_info.value_<TAG>`

这一步和原来完全一样。

### 第二步：计算 advantage

脚本继续按原有逻辑：

1. 根据 episode 成功与否、剩余步数、任务最大长度等信息构造 value target
2. 从 value target 构造 dense reward
3. 用 `n-step` 方式计算 `advantage`

得到：

- `complementary_info.advantage_<TAG>`

这一步也和原来完全一样。

### 第三步：计算每一帧属于哪个时间桶

对于每一帧，脚本会拿到：

- 它属于哪个 episode
- 它在 episode 内的 `frame_index`
- 这个 episode 的总长度 `T`
- 这个 episode 对应的任务
- 该任务配置的桶数 `M`

然后计算该帧所属时间桶：

```text
bucket_idx = min((frame_index * M) // T, M - 1)
```

这是一个 0-based 的实现方式，对应论文里的归一化时间等长切桶。

### 第四步：计算阈值

脚本会同时计算两类阈值：

1. 任务级全局阈值 `global_threshold`
2. 任务-时间桶级阈值 `bucket_threshold`

再根据 `bucket_anneal_eta` 进行混合：

```text
final_threshold = (1 - eta) * bucket_threshold + eta * global_threshold
```

### 第五步：二值化 advantage

最终标签规则是：

```text
indicator = 1 if advantage >= final_threshold else 0
```

这里刻意保留了 `>=` 语义，与当前项目中原有的二值化方式保持一致。

如果配置了 intervention 强制置正，那么 intervention 帧会在最后被直接改成 `1`。

最终写回数据集的是：

- `complementary_info.value_<TAG>`
- `complementary_info.advantage_<TAG>`
- `complementary_info.acp_indicator_<TAG>`

## 4. 最推荐的使用方式

对于简单实验：

- 直接命令行覆盖基本参数

对于正式实验：

- 使用 `--config_path=<json配置文件>` 的方式
- 因为 `num_buckets_by_task` 是字典，放在配置文件里更稳定、也更容易复现

## 5. 命令行示例

### 示例 1：保持旧逻辑

这等价于按任务全局 Top-k，不做时间分桶。

```bash
lerobot-value-infer \
  --dataset.repo_id=<DATASET> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.threshold_mode=task_global \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value_global \
  --acp.advantage_field=complementary_info.advantage_global \
  --acp.indicator_field=complementary_info.acp_indicator_global
```

### 示例 2：启用时间分桶 Top-k

所有任务默认使用 4 个时间桶。

```bash
lerobot-value-infer \
  --dataset.repo_id=<DATASET> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.threshold_mode=time_bucketed \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.num_buckets=4 \
  --acp.min_bucket_samples=32 \
  --acp.bucket_anneal_eta=0.0 \
  --acp.value_field=complementary_info.value_tb4 \
  --acp.advantage_field=complementary_info.advantage_tb4 \
  --acp.indicator_field=complementary_info.acp_indicator_tb4
```

这表示：

- 每个任务默认分成 4 个时间桶
- 每个时间桶内部保留 top 30% 的 advantage 样本
- 阈值完全采用桶阈值，不向全局阈值退火

### 示例 3：中后期开始退火

```bash
lerobot-value-infer \
  --dataset.repo_id=<DATASET> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.threshold_mode=time_bucketed \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.num_buckets=4 \
  --acp.min_bucket_samples=32 \
  --acp.bucket_anneal_eta=0.5 \
  --acp.value_field=complementary_info.value_tb4_eta05 \
  --acp.advantage_field=complementary_info.advantage_tb4_eta05 \
  --acp.indicator_field=complementary_info.acp_indicator_tb4_eta05
```

这表示：

- 仍然使用 4 个时间桶
- 但最终阈值等于 50% 桶阈值 + 50% 任务级全局阈值
- 比纯分桶更平滑，适合中后期训练

### 示例 4：最终完全退回旧逻辑

```bash
lerobot-value-infer \
  --dataset.repo_id=<DATASET> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.threshold_mode=time_bucketed \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.num_buckets=4 \
  --acp.bucket_anneal_eta=1.0 \
  --acp.value_field=complementary_info.value_tb4_eta10 \
  --acp.advantage_field=complementary_info.advantage_tb4_eta10 \
  --acp.indicator_field=complementary_info.acp_indicator_tb4_eta10
```

这时虽然 `threshold_mode` 还是 `time_bucketed`，但因为 `eta=1.0`，最终阈值已经完全等于任务级全局阈值。

## 6. 配置文件示例

建议把复杂实验写进 JSON 配置文件。

例如创建一个 `configs/value_infer_time_bucketed.json`：

```json
{
  "dataset": {
    "repo_id": "local/my_long_horizon_dataset",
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
    "batch_size": 64,
    "num_workers": 4
  },
  "acp": {
    "enable": true,
    "n_step": 50,
    "positive_ratio": 0.3,
    "threshold_mode": "time_bucketed",
    "num_buckets": 4,
    "num_buckets_by_task": {
      "pick_bottle": 4,
      "peg_insert": 6,
      "usb_insert": 5
    },
    "min_bucket_samples": 32,
    "bucket_anneal_eta": 0.0,
    "fallback_to_global_threshold": true,
    "force_intervention_positive": true,
    "intervention_field": "complementary_info.is_intervention",
    "value_field": "complementary_info.value_tb",
    "advantage_field": "complementary_info.advantage_tb",
    "indicator_field": "complementary_info.acp_indicator_tb",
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
  "output_dir": "outputs/value_infer/my_time_bucketed_run",
  "job_name": "value_infer_time_bucketed",
  "seed": 1000,
  "rename_map": {}
}
```

运行方式：

```bash
lerobot-value-infer --config_path=configs/value_infer_time_bucketed.json
```

## 7. 几个实际例子

下面用几个具体数字说明新逻辑是怎么工作的。

### 例子 A：旧逻辑为什么容易只选到后期阶段

假设某个长轨迹任务一共有 6 帧，advantage 为：

```text
[0.1, 0.2, 0.3, 0.8, 0.9, 1.0]
```

你设置：

- `positive_ratio = 1/3`

按原来的任务级全局阈值做法：

1. 在整个任务范围内计算 top 33% 阈值
2. 得到一个全局阈值，大约是 `0.8333`
3. 再用 `advantage >= threshold` 打标签

结果就是：

```text
[0, 0, 0, 0, 1, 1]
```

也就是说，只有后两帧被选为正样本。早期阶段虽然也存在“相对更好”的动作，但因为绝对 advantage 不够高，全都被后期高分样本压掉了。

### 例子 B：时间分桶后如何让早期阶段也拿到正样本

同样这 6 帧，如果设置：

- `num_buckets = 2`

那么 6 帧会被切成两个时间桶：

- 桶 0：前 3 帧 `[0.1, 0.2, 0.3]`
- 桶 1：后 3 帧 `[0.8, 0.9, 1.0]`

每个桶内各自做 top 33%：

- 桶 0 阈值约为 `0.2333`
- 桶 1 阈值约为 `0.9333`

再分别做 `advantage >= threshold`，结果是：

```text
[0, 0, 1, 0, 0, 1]
```

这就和旧逻辑明显不同了：

- 旧逻辑只在后期阶段给正样本
- 新逻辑会在早期阶段和后期阶段各保留自己的高优势样本

这正是阶段感知优势筛选的核心作用。

### 例子 C：不同任务使用不同的桶数

假设你有两个任务。

任务 1：`pick_bottle`

- 轨迹一般比较短
- 只有接近、抓取、抬起三个主要阶段
- 你设置 `M = 3`

任务 2：`peg_insert`

- 轨迹较长
- 有接近、接触、对齐、微调、插入、稳定六个阶段
- 你设置 `M = 6`

配置如下：

```json
"num_buckets": 4,
"num_buckets_by_task": {
  "pick_bottle": 3,
  "peg_insert": 6
}
```

这表示：

- 未显式指定的任务使用默认 `M = 4`
- `pick_bottle` 使用 3 桶
- `peg_insert` 使用 6 桶

这样可以让简单任务不过度切桶，复杂任务又能保留足够的阶段分辨率。

### 例子 D：退火的实际意义

假设某个任务某个时间桶算出的阈值是：

- `bucket_threshold = 0.45`

该任务全局阈值是：

- `global_threshold = 0.80`

如果：

- `eta = 0.0`

则最终阈值是：

```text
0.45
```

如果：

- `eta = 0.5`

则最终阈值是：

```text
0.5 * 0.45 + 0.5 * 0.80 = 0.625
```

如果：

- `eta = 1.0`

则最终阈值是：

```text
0.80
```

也就是说：

- 训练早期用小 `eta`，保留强阶段感知
- 中后期逐渐增大 `eta`，让标签更接近任务级整体质量排序
- 最后完全退回全局阈值，避免长期强分桶导致阶段过拟合

### 例子 E：小桶样本不足时为什么要回退

假设你把某个任务切成 8 个桶，但数据量不大，某个桶里只有 3 帧：

```text
[0.12, 0.14, 0.15]
```

这时如果你强行在这个桶里做 quantile，阈值会非常不稳定。不同随机种子、不同数据批次、不同数据规模都可能导致标签波动。

所以你可以设置：

```text
min_bucket_samples = 32
fallback_to_global_threshold = true
```

这样当一个桶样本数不足 32 时，就直接回退到该任务的全局阈值，稳定性会更好。

## 8. 实验建议

### 适合启用时间分桶的场景

- 任务轨迹较长
- 任务天然具有明显阶段结构
- 早期动作学习慢
- 原有全局 Top-k 标签明显偏后期

例如：

- 接触-对齐-插入类任务
- 抓取-抬起-放置类长轨迹任务
- 需要明显中间过渡动作的操作任务

### 不一定需要分很多桶的场景

- 轨迹很短
- 任务阶段不明显
- 数据量较少
- 某些任务本身就只有 2 到 3 个关键动作

这种情况下：

- `M = 1` 或 `M = 2`
  往往就够了

### 推荐起始参数

如果你现在还没有做系统调参，建议从下面开始：

```text
threshold_mode = "time_bucketed"
positive_ratio = 0.3
num_buckets = 4
min_bucket_samples = 32
bucket_anneal_eta = 0.0
fallback_to_global_threshold = true
```

如果任务更长、更复杂：

```text
num_buckets = 5 或 6
```

如果任务较短：

```text
num_buckets = 3
```

### 推荐训练节奏

可以按迭代轮次大致这么用：

```text
前期: eta = 0.0
中期: eta = 0.3 ~ 0.6
后期: eta = 1.0
```

或者：

```text
前期: M > 1
后期: M = 1
```

## 9. 与旧逻辑的兼容性

以下两种情况会退化为旧逻辑或非常接近旧逻辑：

### 情况 1：`threshold_mode = task_global`

完全使用旧逻辑。

### 情况 2：`threshold_mode = time_bucketed` 且 `num_buckets = 1`

只有一个桶，相当于不分阶段。

### 情况 3：`threshold_mode = time_bucketed` 且 `bucket_anneal_eta = 1.0`

最终阈值完全等于任务级全局阈值。

因此，这次改动是向后兼容的。你可以在同一套代码里自由切换新旧逻辑。

## 10. 最后总结

时间分桶 Top-k 的核心价值是：

1. 在长轨迹任务中避免正样本过度集中在后期阶段
2. 给早期阶段也稳定提供正样本监督
3. 支持按任务定制阶段粒度
4. 支持退火回任务级全局阈值
5. 不改 value model 主体，不改下游 policy 训练接口，工程接入成本低

如果需要记录实验版本，建议直接把不同设置写入字段名中，例如：

- `complementary_info.acp_indicator_global`
- `complementary_info.acp_indicator_tb4`
- `complementary_info.acp_indicator_tb4_eta05`
- `complementary_info.acp_indicator_tb6_taskmix`

这样后续做多组对比时会很方便。
