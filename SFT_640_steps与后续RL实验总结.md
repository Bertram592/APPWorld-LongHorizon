# SFT 640 Steps 后的能力变化与后续 RL 实验总结

## 1. SFT 后的整体表现

完成 640 steps 的 SFT 后，模型能力得到显著提升，但主要收敛在较为简单的任务上。

- `difficulty-2` 任务仍有明显退化，集中暴露出错误恢复、中程规划和跨步骤决策能力不足。这些问题可以作为后续 RL 阶段重点解决的目标。
- `difficulty-3` 任务几乎无法成功。RL 初期不能只采样最难任务，否则大量 group 的 reward 会全部为 0，无法形成有效的组内相对学习信号。

因此，后续训练应优先使用模型存在一定成功率、但仍能暴露关键能力缺陷的任务，并逐步提升难度。

## 2. 典型失败案例

### 2.1 `6f4b9a5_*`、`32616b5_*`、`ffe6d5e_*`

这些任务主要卡在不存在的 API 上，例如：

```text
simple_note.get_notes
simple_note.list_notes
```

模型会反复调用错误 API，直到达到 50 轮上限，始终无法完成任务。

### 2.2 `3d9a636_1`

该任务中，模型反复查看 Venmo friends 和 phone contacts，最终上下文接近 22k tokens，但没有产生有效进展。

任务同时涉及 Spotify 和 `file_system`，模型调用了不存在的：

```text
file_system.read_file
```

此后又出现歌曲查找和旧歌曲映射混乱，最终未能完成任务。

## 3. 模型的主要失败模式

### 3.1 调用不存在的 API

典型错误包括：

```text
simple_note.get_notes
simple_note.list_notes
file_system.read_file
venmo.get_balance
```

这说明模型尚未充分对齐 APPWorld 0.1 的 API schema。

### 3.2 API 参数错误

常见报错包括：

```text
Unexpected parameter
Validation error
field required
```

这说明模型通常知道大致应该使用哪个 app，但不熟悉具体 API 的参数名、必填字段和调用格式。

### 3.3 重复无效动作

模型会反复查询相同的 playlist、contacts、notes 或 transactions，在没有新信息和状态变化的情况下持续空转，直到达到 50 轮上限，仍不调用 `complete_task()`。

### 3.4 上下文持续膨胀

不少失败 case 的 `prompt_tokens` 超过 20,000。上下文过长后，模型更容易出现重复、规划混乱和能力退化，部分请求甚至会因为长度问题失败。

### 3.5 对 `None` 返回值处理不当

当前终止或错误样本中：

```text
TypeError: 'NoneType' object is not iterable
```

共出现 50 次。模型经常把登录或 API 返回的 `None` 当成列表或字典继续遍历或索引，导致执行失败。

### 3.6 不会及时终止任务

相关失败样本中没有任何 `complete_task()` 调用。即使任务已经无法继续，或者已经获得足够信息，模型仍会继续生成和调用工具。

### 3.7 输出过长与严重截断

模型输出仍然偏长，`response_length/clip_ratio` 经常处于高位，许多样本会打满 4096 tokens。

在 36 个训练 step 中，有 25 个 step 的：

```text
clip_ratio >= 0.75
```

这意味着大量 rollout 被 4096 tokens 的响应长度上限截断，模型无法完整表达后续动作或正常结束任务。

## 4. SFT 数据、Prompt 与运行约束的改进

| SFT 后的问题 | 后续采用的方法 | 实际作用 |
|---|---|---|
| 调用不存在的 API | 清洗 SFT 数据，删除执行后出现 `No API named` 或 Traceback 的错误监督目标；保留错误 observation 以及后续正确的修正 action | 避免继续把错误 API action 当作正样本训练，同时保留错误恢复示例 |
| API 参数错误 | Prompt 要求模型在不确定时先调用 `search_api_docs` 或 `show_api_doc`；清洗触发 `Unexpected parameter`、`field required` 等错误的 action | 改善模型对 API schema、参数名和必填字段的对齐 |
| 重复无效动作 | RL 阶段将 `max_turns` 从采集时的 50 降到 20；设置连续失败和重复错误的终止阈值；Prompt 要求状态修改后最多验证一次，并立即调用 `complete_task()` | 限制错误轨迹无限空转，但不一定能让模型真正学会正确停止 |
| 上下文膨胀 | 设置 `MAX_PROMPT_LENGTH=4096`、`MAX_RESPONSE_LENGTH=8192`、`MAX_MODEL_LEN=12288`；截断单轮 observation；历史裁剪逻辑支持识别 `Execution output:` | 避免 prompt 增长到 20k–60k tokens 后发生模型退化或请求失败 |
| 打印大型列表或 JSON | Prompt 要求只输出数量、ID 和必要字段；禁止完整打印联系人、交易记录和 API 文档 | 减少 observation 膨胀以及由此引发的重复和规划混乱 |
| 失败轨迹缺少学习信号 | 从 binary GRPO 扩展为基于 verifier-delta 的 turn-level credit | 让正确的局部状态推进能够为当前 action 提供过程信用 |
| Reward 落在错误 token 上 | 将每轮 `turn_score` 对齐到对应的 assistant action span，而不是放在最后一个 observation token 上 | 确保 reward 能够经过 `response_mask`，真正进入 actor 梯度 |
| API 错误和重复动作仍然频繁 | 设计 Behavior Reward | 将Turn Credit由原来的终局verifier粒度控制细化为细粒度的behavior reward控制 |

## 5. RL Reward 设计

后续 RL 的 reward 由两部分组成：

1. **Outcome Reward**
   - 根据任务最终是否成功完成提供终局奖励。
   - 保留任务成功与失败之间的明确排序信号。

2. **基于 Verifier Rubrics 的 Process Reward**
   - 使用 verifier-delta 评估每轮 action 是否推动了局部任务状态。
   - 将局部增量 reward 对齐到产生该进展的 assistant action span。
   - 使尚未最终成功、但产生了可验证中间进展的轨迹也能获得过程学习信号。

此外，计划加入轻量级 Behavior Reward：

```text
  behavior reward 分项：

  +0.02  正确调用了存在的 APPWorld API，且 observation 没有异常
  +0.03  当前 action 导致数据库状态变化
  -0.03  执行失败、API 错误、参数错误、语法错误、类型错误等
  -0.02  重复相同错误
  -0.02  连续无进展，默认连续 3 轮后开始惩罚
  
```
## 6. Reward 对齐问题及修正

早期实现中，部分 `turn_score` 被放到了最后的 observation token 上。由于 observation token 会被 `response_mask` 屏蔽，因此这些 reward 无法有效传入 actor loss。

修正方式是：

- 找到每一轮对应的 assistant action span；
- 将该轮的 `turn_score` 对齐到对应 action span；
- 确认 reward 在 mask 后仍然保留，并能进入 advantage 估计和 actor 梯度。

这项修正确保了 verifier-delta 产生的局部信用不是只存在于日志中，而是真正参与模型训练。

## 7. 从 5 Turns 扩展到 20 Turns 的工程问题

小规模 5-turn 实验能够成功运行，但扩展到 20 turns 后出现了以下问题：

- CPU 内存 OOM；
- rollout 响应过长；
- 大量输出被截断；
- group size `G` 与 batch size 带来的资源压力增大；
- APPWorld worker 生命周期不完整，导致子进程和交互资源残留。

为此，实验中调整了 `G` 和 batch size，并进一步排查 worker 生命周期、CPU offload、验证频率以及无效 rollout 的资源占用。

## 8. CPU OOM 的原因判断

vanilla 实验是因为 CPU 内存 OOM 终止，并不是 APPWorld 环境或 reward 代码本身直接报错。

代码路径中存在一个高风险点：`AppWorldWorkerClient` 仅在正常终止、`calculate_score` 或 `finalize_interaction` 被调用时关闭。如果 Ray 或 agent loop 的某个异常、提前终止分支漏掉 `finalize_interaction`，父进程又没有兜底析构，APPWorld 子进程就可能持续残留。

因此，问题并非单纯由 batch 太大导致，而是以下因素共同造成：

- APPWorld 子进程和交互对象没有被完整释放；
- FSDP CPU offload 进一步加重 CPU 内存压力；
- 无效长 rollout、频繁验证和 checkpoint 增加了内存峰值。

## 9. CPU OOM 的具体解决方案

### 9.1 修复 APPWorld worker 泄漏

- 在 agent loop 的正常结束、异常结束和提前终止路径中都调用 `finalize_interaction`。
- 在 `AppWorldWorkerClient.close()` 中显式关闭 pipe。
- 等待子进程正常退出；必要时强制 kill。
- 清理完成后将 `process=None`。
- 增加 `__del__`，作为兜底清理机制。

修复后，APPWorld worker 数量不再随着训练 step 持续增长，任务结束后也能够正常回收。

### 9.2 避免 APPWorld 执行异常造成 Ray 资源残留

在 `appworld_worker.py` 中，将 `_execute` 异常转换为普通 observation：

```text
Execution failed: ...
```

这样，单个任务中的 API 调用失败不会直接使 Ray worker 或交互进程崩溃，从而减少僵尸进程和内存残留。

### 9.3 关闭 FSDP CPU Offload

使用以下配置：

```text
actor_rollout_ref.actor.fsdp_config.param_offload=False
actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
```

此前 CPU offload 会将模型参数和优化器状态转移到 CPU 内存。在 8 卡训练中，这会产生很高的 CPU 内存压力。关闭后，主要资源压力转移到 GPU 显存，CPU 内存明显更加稳定。

### 9.4 减少无效 Rollout 的资源占用

对以下情况提前终止当前任务：

- `finish_reason=length`；
- 连续执行失败；
- 重复出现相同错误；
- 重复执行完全相同的无效动作。

这样可以避免模型持续空转到最大 turns，减少历史上下文、rollout JSON 和交互状态在内存中的堆积。

这可以减少训练过程中反复创建评测环境、保存状态以及加载或同步权重所产生的 CPU 内存峰值。

### 9.5实测确认内存曲线

进行了 20-step monitor，观察到：

- CPU memory 大约从 213 GB 增长到 279 GB 后趋于稳定；
- APPWorld worker 数量保持有界；
- 实验结束后 worker 能够正常回收。

据此判断，在 512 GB 或 640 GB CPU 内存配置下，200 steps 的训练预计不会再因为线性 worker 泄漏而 OOM。

## 10. 环境兼容问题

APPWorld 环境与训练虚拟环境使用的不是同一个 Python，二者存在兼容和通信问题，因此曾出现“单独测试正常、训练时异常”的现象。

该问题需要区分两类情况：

- APPWorld 与训练虚拟环境之间的 Python、依赖或进程通信不一致；
- worker 生命周期和资源释放不完整导致的训练期异常。

本次 vanilla 实验最终确认的主要退出原因是 CPU 内存 OOM，而不是 reward 代码报错；环境兼容问题仍是需要独立检查和稳定化的工程风险。
