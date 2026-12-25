# OneRec 首测结果与下一轮对照

**这次运行已过载。** 设备和 Host 都复用了历史 KV，尚不能判断开启 Host 是否更快。主测的 34.21% 是实际发出的 2,903 次请求的 HBM 完整前缀块复用率。请勿用它代表无丢弃的 35 请求/秒或线上业务命中率。

证据为团队回传的实机摘要，运行编号 `run-amazon-a42dd421`，对应[首测脚本版本 22d36fe](https://github.com/xie1inrui/GR-kv/blob/22d36fe/scripts/grkv_round.py)。服务端 `vllm 65ada0c40`、`vllm-ascend 1557e5b95`。单卡 OneRec-1.7B，请求 BF16，1,000 输入、贪心输出 3，APC 开，设备池 22 GiB，Host 32 GiB，块长 128，服务端最大序列数 8，客户端在途上限 64。日志出现 FULL_AND_PIECEWISE 与图捕获，实际回放未核验。详见[执行协议](onerec-round.md)。

## 主测的两个分母

| 项目 | 实测或据实测折算 |
| --- | --- |
| 120 秒内的计划 | 35 请求/秒，共 4,200 次。用户池 30,000，计划活跃 2,159 人。256 人预热与计划窗口重叠 80 人 |
| 客户端发包 | 在途槽用尽，1,297 次未发出，占计划 30.88%。发出 2,903 次，均成功。窗口内完成 2,839，另 64 次晚完成，排空 2.39 秒 |
| 性能 | 23.66 请求/秒在窗口内完成。100 ms 内完成 0 次。成功请求 E2E 平均 2,602.28 ms，P50 / P95 / P99 为 2,662.69 / 2,726.13 / 2,901.81 ms |
| 可复用完整块 | 每次 7 块，排除末尾 104 个 token。实际分母 2,903 × 7 = 20,321 块 |
| 来源分解 | HBM 6,951 块（34.21%），Host 252 块（1.24%），重算 13,118 块（64.55%）。含尾部的输入 token 比例依次为 30.65%、1.11%、68.24% |
| 访问特征 | 全计划的 200 人逻辑 LRU 机会率 40.36%。1,029 次已发送请求复用 896 token，1,874 次未复用，合计复用率 35.45% 含 Host |

客户端在满载时跳过到期事件，实际轨迹受服务速度影响。逻辑 LRU 在发包前按全计划计算，不能直接把 40.36% 与 34.21% 的差归因于引擎。按商品序号构造的词元只占计划输入的 1.55%，其余包括头部、边界符与合成填充。没有真实 Amazon 语义映射、约束 Beam 或推荐精度结论。

## 为什么只换淘汰策略达不到 95%

下述上界只针对当时的 256 人预热策略。专家后来明确允许全池预热，下一轮见[全池预热与缩比实验](full-prefill.md)。

34.21% 的分子包含窗口内新计算或从 Host 加载后，再次被设备复用的块。计划中只有 80 名用户与预热集合重叠，在每人第一次处理时至多贡献 80 × 7 = 560 个命中块。固定历史、每用户独立盐、无预取时，6,951 个 HBM 命中块里至少 6,391 个（91.94%）来自复访。预热用户的第二次访问也算复访，无法仅凭此推断取消预热的因果效应。

固定用户历史、缓存盐隔离、仅预热指定的 256 人、没有额外预取且首访计失时，完整计划有至少 2,159 − 80 = 2,079 名用户的首次请求无法复用。每个请求有相同的 7 个可复用块。即使预热重叠用户全部命中、历史永不淘汰、每次复访都及时就绪，完整计划的命中率上界仍是 **(4,200 − 2,079) / 4,200 = 50.50%**。

实际发出的子序列中，即使把全部 1,297 次未发送都算成不同用户的唯一冷访问，也至少还有 782 人必须首访，故其宽松上界为 **1 − 782 / 2,903 = 73.06%**。这两个上界只针对本轮假设。确认正式测试的预存范围、首访分母、到达前预取信号及请求分布后需重新计算。

## 时延、搬运和采集

- 平均排队 2,209.85 ms，约为客户端平均 E2E 的 84.9%。引擎平均 Prefill 168.28 ms、Decode 168.27 ms。不同阶段包含调度和等待，不能直接解释为纯算子时间。独立串行 8 对样本中，3 token 首访和复访的 E2E 中位数为 111.89 和 107.14 ms，逐对节省的中位数为 4.57 ms。即使没有大队列，100 ms 也需要单独验证。
- [请求级 TTFT](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/entrypoints/generate/base/serving.py#L41-L88) 从首次调度开始，P50 为 168.85 ms。[引擎 TTFT](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/metrics/stats.py#L538-L546) 从到达开始，均值 2,430.44 ms。起点和统计量都不同。
- 引擎容量 205,952 token，折合 1,609 个块。采样峰值 3.42% 对应[块池中非空闲块的比例](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/core/block_pool.py#L912-L923)。[空闲队列可保留有哈希的块](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/core/block_pool.py#L798-L852)，不可据此推断仅 3.42% 的容量保存了历史，也不能推断 HBM 实际物理占用。
- BF16 下每块 14 MiB。预热 D2H 为 25,088 MiB，恰好是 256 × 7 × 14。主测 D2H 为 183,652 MiB，H2D 为 3,528 MiB，后者等于 252 × 14，写出量约为回读量的 52 倍。传输累计时间分别为 12.33 秒和 0.27 秒，不能直接相加或从 E2E 中扣除。主测已观察到回读，但单独的贪心输出一致性探针被错误分支跳过。
- 主测外另采 5 秒，175 次中成功 157 次，采集段 H2D 仅 98 MiB。导出有时间线和算子明细，MatMulV2/V3 合计占所读 CSV 事件累计时长 59.7%，FusedInferAttentionScore 占 14.7%。这些比例不代表 E2E 占比，无法独立证明矩阵乘或搬运是瓶颈。

## 下一轮

以下均待服务器操作员执行。保留原服务时可直接做前两步。只保留一个发包客户端。

1. 单独补受控探针。预期 `HOST_RESTORE_CONFIRMED` 且 `greedy_outputs_identical=True`。若原服务已停止，按[启动说明](onerec-round.md)换新实验名重启。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe rec32a
```

2. 低负载测 Host 开启组。先用 5 请求/秒 × 120 秒，保留 256 人预热，不开采集。这 600 个事件只与下方同窗口对照比较。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test rec32a --case amazon --prefill-users 256 --rate 5 --seconds 120 --output 3
```

3. 在终端 A 用 Ctrl+C 停掉自己的服务，等进程释放后按同一配置重启设备组。保留显式 `--host-gib 0`，避免切换到驱逐后换盐的旧模式。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve rec0b --model onerec --host-gib 0 --block-size 128
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test rec0b --case amazon --prefill-users 256 --rate 5 --seconds 120 --output 3
```

两组均须核对预热与主测 `order`、发出且成功 600 次、无丢弃、来源对账。优先比较低排队时的 E2E、超限和重算占比。若该子序列没有自然 H2D，开关差异主要反映写出与管理成本，不能推出回读相对重算的加速。下一步再固定 Host 开关，单独改变负载或 `max-seqs`，逐项测吞吐与排队。
