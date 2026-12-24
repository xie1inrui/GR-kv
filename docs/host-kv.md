# Host KV 基线：从设备淘汰后恢复一份历史

第一轮只加一项能力，即同机 NPU 与 CPU 内存之间的 KV 双向传输。使用现有单卡 `grkv` 容器、Qwen3-1.7B BF16 和未压缩的 KV。暂不引入 SSD、独立 Embedding Cache、真实 SID 或 Beam。以下命令供服务器操作员执行，尚无本项目实机结论。

## 为什么选这个实现

| 方案 | 能力 | 本轮选择 |
| --- | --- | --- |
| [vLLM-Ascend 原生 KV CPU offload](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md) | 在线服务可用 `OffloadingConnector` 和 `CPUOffloadingSpec`。Ascend 将其映射为 NPU 传输实现，CPU 层支持 LRU | 首选。对应现有环境的上游源码，无需额外存储服务 |
| [vLLM-GR 的 User KV](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/docs/configuration/README.md#user-history-kv-residency) | 管理用户历史版本并保留设备完整页，缺失时可重算 | 适合后续研究显式用户目录。需要离线 Beam 和匹配图形状 |
| [UserStoreConnector 方案](https://github.com/vllm-project/vllm-gr/issues/1074) | 用户历史快照与本地 Host 或 Mooncake 恢复 | 更接近最终推荐应用。核对上游时仍为分阶段集成方案，当前容器没有 vLLM-GR |
| [LMCache-Ascend](https://github.com/LMCache/LMCache-Ascend) | 扩展 KV 存储层和传输能力 | 增加额外组件和版本配套，留作后续对照 |

实现依据为容器报告的 vLLM-Ascend `1557e5b95` 与 vLLM `65ada0c40` 对应的公开源码。可查 [Ascend 注册](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/vllm_ascend/distributed/kv_transfer/__init__.py)、[单卡用例](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/tests/e2e/pull_request/one_card/test_cpu_offloading.py)、[来源计数](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/metrics/stats.py#L445-L482)和[传输指标](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py)。开发镜像可能含有本地修改，实机以启动日志和计数为准。

## 第一次执行

在宿主机仓库根目录更新 `bench`。确认分配到的 NPU 空闲，原来的服务若仍在运行，在自己的服务前台 Ctrl+C 停止，容器保持运行。一次只运行一个模型实例，测试窗口不得有其他发包客户端。

```bash
git switch bench
git pull --ff-only origin bench
docker exec grkv grep MemAvailable /proc/meminfo
```

**终端 A** 启动带 32 GiB Host KV 的服务。32 GiB 是本轮建议值，单独占用主机内存，可能使用锁页内存。先核对共享服务器的团队配额。脚本按可见的 MemAvailable 和容器内存余量进行初筛，额外预留 8 GiB，不保证主机或驱动一定可分配。内存不足时不要强行分配。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve host01 --host-gib 32
```

**终端 B** 服务就绪后运行同一份 Amazon 轨迹，完成短测后自动执行隔离的恢复验证。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test host01 --case amazon --synthetic-history --verify-host
```

只想先确认读写链路时，可以改为执行下行，单独运行受控复访，不包含主压测。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe host01
```

回传 `GRKV FEEDBACK BEGIN` 至 `GRKV FEEDBACK END`。单独 probe 只打印 5 行。若没有 `HOST_RESTORE_CONFIRMED` 或输出一致性不是 `True`，先看下方判读表。日志位于 `runs/grkv-round/host01/`。服务重启需换名字。

## 对照组

在 A 停掉上一个服务后，依次在对应终端执行。必须显式指定 `--host-gib 0`，让设备对照与 Host 实验拥有相同的用户标识生命周期。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve device01 --host-gib 0
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test device01 --case amazon --synthetic-history --verify-host
```

对照预期为 `CONTROL_RECOMPUTE`。两组使用同一模型、22 GiB KV 池、30,000 人池、固定历史 1,000 token、普通输出 3 token、35 请求/秒、60 秒。核对两份摘要的 `order`、`active` 和服务参数一致。稳定后可给 test 增加 `--profile`，另采同一轨迹前 5 秒，采集段和恢复验证都不进入基线统计。若线上短测很少发生 Host 读取，短时间线也可能没有换入。

## 什么证据可以说明复用

先用不同历史预热。A 第一次请求计算 KV，立即重复应有本地命中。再串行提交 256 份各不相同的 1,000 token 历史，对 HBM 施加置换压力，然后带着原来的 token 和缓存盐再次请求 A。这里不用清空整个服务的缓存或开启开发管理接口。压力段是独立验证，不是 35 TPS 的业务负载。

按 128 token 一页举例，每条历史有 896 个完整页内 token。256 份约 24.5 GiB，超过 22 GiB。即使每条保存全部 1,000 token，257 份的裸 KV 也约为 27.45 GiB。这是选择 32 GiB Host 池的理由。实际页长、对齐、并发及淘汰策略会影响结果，最终看计数，不预设一定命中。若 Host 池小于设备池，提前写入的旧块可能比 HBM 更早被淘汰。

| 独立验证结果 | 解释 |
| --- | --- |
| `HOST_RESTORE_CONFIRMED` | A 写入期有 D2H 字节，复访时设备复用为零、外部来源 token 和 H2D 字节均大于零，且来源计数完整。另看 `greedy_outputs_identical=True` |
| `CONTROL_RECOMPUTE` | 设备对照中 A 被挤出后重算 |
| `STILL_ON_DEVICE` 或 `PARTIAL_DEVICE_HIT` | 仍有设备复用，未隔离出纯 Host 恢复 |
| `NO_HOST_REUSE` | 复访没有读到外部历史。检查 Host 容量、写入与版本 |
| `UNKNOWN_SOURCE_COUNTERS` 或 `UNCONFIRMED_TRANSFER` | 指标缺失、异步延迟、其他流量或版本口径不符。先查前后快照，不能据此断言卸载生效 |
| `CHECK_COLD_HOT_CONTROL` | 首访和立即重复未形成有效对照，先核对 APC 和前缀一致性 |

## 测量边界

- 这是按前缀块读写的在线缓存。同一用户在一个窗口内固定历史、固定盐。不同窗口不共享用户标识。不建立 30,000 份离线快照，没有独立用户持久化目录。
- 开启 Host 组使用 `kv_role=kv_both`，每个传输块包含一个设备块，`store_threshold=1`，CPU 侧按 LRU 淘汰。可在完整块生成后写入 Host，不要求恰好在驱逐时才写。32 GiB 只代表有限的二级缓存。
- 显式给出 `--host-gib` 后，200 人 LRU 只作对照统计，实际设备驻留由引擎按 22 GiB 管理。若沿用原来的 200 人驱逐后换盐，Host 历史也会失去匹配机会。省略参数仍沿用旧实验。
- `Prompt source` 用基线窗口的来源计数增量，区分设备复用、唯一外部 CPU 层和本地计算。只在三者之和等于成功请求总输入 token 数时给出占比。HTTP 中的 cached_tokens 可能同时包含设备和外部读取，不能用它宣称 HBM 命中。完整用户到达时的 HBM 驻留率仍为 NA。
- 先看探针是否证实读回，再看 Amazon 是否自然读回。两者可以不同。比较复用、D2H 与 H2D 字节、重算占比、首尾延迟、吞吐与超限。传输累计时间可能与计算重叠，不能当成额外端到端耗时。全程不启用 KV 压缩，不报告推荐精度。
