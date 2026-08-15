# APPWorld-LongHorizon
个人long horizon agent项目
# APPWorld 项目记录

## 1. Benchmark: APPWorld

APPWorld 是多 App、多 API 的交互式 benchmark。模型不是单轮答题，而是要在环境里多轮调用 Python/API，修改数据库或给出最终答案。

核心评测指标：

| 指标 | 含义 |
|---|---|
| task_goal_completion / TGC | 单任务完成度，按任务 verifier 统计 |
| scenario_goal_completion / SGC | 场景级完全完成情况，更严格 |
| difficulty 1/2/3 | 任务难度分层 |

初始 4B base model 全量测试：

```text
TGC 10.1
SGC 1.0
success 17/168
```

说明 base 有一点 API 使用能力，但远不足以稳定完成任务。

## 2. 模型选型

主模型：

```text
Qwen3-4B-Instruct-2507
```

选择原因：4B 适合当前 H100 资源做 LoRA SFT + GRPO；推理和训练成本可控，也能跑较长上下文。训练方式主要是 LoRA adapter，不做全参。

SFT 数据采集 teacher：

```text
qwen3.7-plus
```

采集目标是让 4B 先学会 APPWorld 的基本交互协议：读 observation、调用 API、处理错误、最终 complete/evaluate。

## 3. SFT 数据采集和清洗

采集设置：

```text
训练任务：90 个 train tasks
rollouts_per_task: 16
总 rollout: 971
成功轨迹目标: 600
最终成功轨迹: 600
成功率: 61.8%
```

原始数据：

```text
successful_trajectories.jsonl: 600 条
sft_turns.jsonl: 8753 个 assistant action
```

保留正确轨迹，并且删除正确轨迹中错误action的轨迹，清洗后：

```text
sft_turns_clean.jsonl: 7762 个 action
dropped_sft_turns.jsonl: 991 个 action
drop fraction: 11.3%
```

主要清洗掉：

```text
execution_failed: 989
http_error: 534
validation_error: 242
python_error: 121
missing_api: 119
auth_error: 75
too_many_tokens: 1
```

SFT checkpoint-640 全量测试：

```text
TGC 17.3
SGC 10.7
success 29/168
```

相比 base：

```text
TGC: 10.1 -> 17.3
SGC: 1.8 -> 10.7
success: 17 -> 29
```

说明 SFT 明显学到了基本 APPWorld tool/API 交互格式。

## 4. SFT 后主要 Failure Case

SFT 的问题集中在：

- 输出过长，容易打印完整 API docs、大 JSON、完整列表。
- 反复调用同一个错误 API，比如不存在的 show_projects。
- 对 observation 的错误恢复弱，看到 exception 后继续重复。
- 有时任务已接近完成但不调用 complete_task()。
- 有时把 None 当 list/dict 遍历，出现 NoneType is not iterable。
- 多轮历史变长后上下文溢出，需要 prompt/history 裁剪。

因此后面加入了 prompt 裁剪、observation 截断、长度错误终止、重复错误终止等测试侧保护。

## 5. 4096 Vanilla RL

第一阶段 GRPO 用 binary reward：

```text
success = 1
failure = 0
```

观察到的 failure case：

- 大量 response 打满 4096，finish_reason=length。
- 被截断后模型没有完成当前 action，环境拿不到有效状态变化。
- 一些任务会跑满 50 turns，说明模型在空转。
- 训练信号稀疏，失败轨迹基本都是 0 reward。
- 错误模式包括重复 API docs、重复空列表、重复不存在 API。
从 rollout 质量看，4096 明显限制了多轮任务的表达空间。

## 6. 为什么改到 8192

改到 8192 的直觉：

```text
4096 经常截断 -> 给模型更多输出空间 -> 减少 length 截断 -> 更容易完成长任务
```

设置：

```text
MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=8192
MAX_MODEL_LEN=12288
max_turns=20
```

8192 vanilla 全量结果：

| checkpoint | TGC | SGC | success |
|---|---:|---:|---:|
| step150 | 20.2 | 10.7 | 34/168 |
| step200 | 20.8 | 10.7 | 35/168 |

8192 确实缓解了部分截断，但又带来新问题：
- 奖励稀疏效应加剧
- 长输出更多，训练更慢。
- 空转没有根本解决，只是从“被 4096 截断”变成“有空间继续重复”。

所以 8192 不是单调更好，它改善了截断条件，但放大了长输出/空转成本。

## 7. 为什么使用差分 Delta / Turn Credit

vanilla binary reward 的核心问题是稀疏：

```text
只有最终成功才有 reward
失败轨迹全部 0
```

统计上，vanilla 有大量 zero-score / zero-grad step，大约 42%-46%。

delta 方法的目标是：即使最终失败，只要某一轮 action 推进了 verifier 进度，也给这一轮一点 credit。

计算逻辑：

```text
phi_before = verifier_progress(s_t)
执行第 t 轮 action
phi_after = verifier_progress(s_{t+1})

delta_phi = phi_after - phi_before
turn_reward = 0.3 * delta_phi
```

实现上：

- outcome reward 仍然是 success/failure。
- 同一任务 G=4 条 rollout 做 GRPO group normalize。
- process reward 不做 group normalize。
- 第 t 轮 turn_reward 对齐到第 t 轮 assistant action span。

delta 训练结果：

| checkpoint | TGC | SGC | success |
|---|---:|---:|---:|
| delta step150 | 20.8 | 10.7 | 35/168 |
| delta step200 | 20.2 | 8.9 | 34/168 |

delta 的效果：

```text
zero-score step 从 vanilla 约 42%-46% 降到约 15%
说明信号确实变密了
```

但全量收益并没有展现出信号密集的优势

## 8. Delta 还存在的问题

主要问题不是“没有信号”，而是“信号不够准”。

- APPWorld verifier 仍偏终局，很多子项是最终数据库状态，不是单步 action 质量。
- 正确查询、成功登录、找到候选 ID 这些中间行为，delta_phi 经常还是 0。
- 一轮 action 里可能包含有效 API + 大 JSON + 无关打印，turn reward 会一起广播。
- reward 与 length 耦合：长 action span 更容易吃到更多 token-level credit。
- 仍然有重复错误、重复空列表、调用不存在 API 的空转。

## 9. 为什么考虑 Behavior Reward

behavior reward 是对 turn-level credit 的打分标准增强，不是替代 delta。

原来每轮只看：

```text
是否让 verifier progress 增加
```

增强后每轮还看更即时的行为质量：

```text
+0.02 API 调用成功且没有 exception
+0.03 数据库状态发生有效变化
-0.03 调用不存在 API / 参数错误 / SyntaxError / TypeError
-0.02 重复同一个错误
-0.02 连续无进展 / 空转
```

仍然保留：

```text
终局 success = 1
failure = 0
```

设计目标：

```text
turn_reward =
    0.3 * delta_phi
  + behavior_reward
```

并且 process 总量 cap 到大约 0.3，避免行为分压过最终成功奖励。

最终结果：

| 阶段 | 成功目标 | TGC ↑ | SGC ↑ | D1 TGC | D2 TGC | D3 TGC |
|---|---:|---:|---:|---:|---:|---:|
| 直接推理 | 17/168 | 10.1 | 1.8 | 21.1 | 4.2 | 1.0 |
| SFT step320 | 20/168 | 11.9 | 3.6 | 22.8 | 12.5 | 1.6 |
| SFT step640 | 29/168 | 17.3 | 10.7 | 45.6 | 4.2 | 1.6 |
| Vanilla 4096  | 34/168 | 20.2 | 7.1 | 49.1 | 10.4 | 1.6 |
| Vanilla 8192 | 34/168 | 20.2 | 10.7 | 50.9 | 8.3 | 1.6 |
| Delta 8192 | 35/168 | 20.8 | 10.7 | 50.9 | 10.4 | 1.6 |
| Delta + Behavior | **39/168**| **23.2** | **12.5** | **52.6** | **14.6** | **3.2** |

