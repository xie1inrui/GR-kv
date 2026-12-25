# Host KV 基线：从设备淘汰后恢复一份历史

使用本地推荐权重的首测见 [OneRec 与 Amazon](onerec-round.md)。下文命令保留原版 Qwen3 方案，未指定 `--prefill-users` 时不预热 Amazon 用户。

第一轮只加一项能力，即同机 NPU 与 CPU 内存之间的 KV 双向传输。使用现有单卡 `grkv` 容器、Qwen3-1.7B BF16 和未压缩的 KV。暂不引入 SSD、独立 Embedding Cache、真实 SID 或 Beam。以下命令供服务器操作员执行，尚无本项目实机结论。

先读[难题 4 共享基线](project-context.md)中的 1,000 token 例子。需要一次拿到多项指标时，完成[上机检查](#第一次执行)后直接做 [Amazon 商品历史短测](#amazon-商品历史短测)。只查回读链路可单独用 `probe`。

## 为什么选这个实现

| 方案 | 能力 | 本轮选择 |
| --- | --- | --- |
| [vLLM-Ascend 原生 KV CPU offload](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md) | 在线服务可用 `OffloadingConnector` 和 `CPUOffloadingSpec`。Ascend 将其映射为 NPU 传输实现，CPU 层支持 LRU | 首选。对应现有环境的上游源码，无需额外存储服务 |
| [vLLM-GR 的 User KV](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/docs/configuration/README.md#user-history-kv-residency) | 管理用户历史版本并保留设备完整页，缺失时可重算 | 适合后续研究显式用户目录。需要离线 Beam 和匹配图形状 |
| [UserStoreConnector 方案](https://github.com/vllm-project/vllm-gr/issues/1074) | 用户历史快照与本地 Host 或 Mooncake 恢复 | 更接近最终推荐应用。核对上游时仍为分阶段集成方案，当前容器没有 vLLM-GR |
| [LMCache-Ascend](https://github.com/LMCache/LMCache-Ascend) | 扩展 KV 存储层和传输能力 | 增加额外组件和版本配套，留作后续对照 |

实现依据为容器报告的 vLLM-Ascend `1557e5b95` 与 vLLM `65ada0c40` 对应的公开源码。可查 [Ascend 注册](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/vllm_ascend/distributed/kv_transfer/__init__.py)、[单卡用例](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/tests/e2e/pull_request/one_card/test_cpu_offloading.py)、[来源计数](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/metrics/stats.py#L445-L482)和[传输指标](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py)。开发镜像可能含有本地修改，实机以启动日志和计数为准。

## 从一次复访理解用户级预取

**用户决定要准备谁的历史，层和块决定准备哪部分，触发时刻决定能提前多久。** 这些选择可以组合。当前主线只在收到请求后按需回读。

| 时刻 | 脚本和服务各自知道什么 | KV 的变化 |
| --- | --- | --- |
| 准备轨迹 | 客户端把 Amazon 用户映射成本地编号。给每人生成固定历史和随机缓存盐 `cache_salt`，同一窗口内复访时保持不变 | 配对实验的 Amazon 用户尚未发给服务。发包计划不会自动填充缓存 |
| A 首访 | 客户端提交完整的 1,000 个 token 和缓存盐。引擎用前缀内容与盐等信息匹配块 | 若两级都没有该前缀，执行 Prefill。完整块可异步写到 Host，HBM 仍可保留一份 |
| A 立即复访 | 再次提交相同输入。前缀缓存直接查找已有块 | 可在 HBM 复用的前缀无需 H2D。无法复用的尾部仍会计算 |
| 其他用户到来 | 设备池有置换压力。客户端 200 人 LRU 与引擎的实际块池各自变化 | A 的一部分或全部块可能被覆盖。Host 有独立容量限制，也可能已淘汰 A |
| A 再回来 | 收到请求后，引擎先找 HBM 前缀，再查能接上的 Host 块 | 若能恢复，分配目标块并提交 H2D。A 等这批块完成后才继续计算。没有可恢复块就重算相应后缀 |

代码可查 [`workload`、`prepare`、`make_body` 和 `drive`](../scripts/grkv_round.py) 以及 [`stable_arrivals`](../grbench/host_kv.py)。即使同一用户，只要历史从某个块开始变化，后面的缓存匹配也会受影响。更换缓存盐会隔离旧前缀。当前没有跨窗口持久化的用户目录，也没有按用户 ID 直接取回一整份快照的接口。

**提前信号能改变什么**　假设推荐请求抵达前 20 ms，登录服务就知道 A 和对应的历史版本。如果目录能定位有效的 Host 块，且允许占用 HBM，可以在这时发起 H2D。假设查找、排队和搬运共 8 ms，理想情况下能提前 12 ms 就绪。此处数字仅说明时序。若通知过晚、版本失效或误判用户，仍会等待或浪费带宽，还可能挤出其他用户。

| 方案 | 触发方式 | 当前状态 |
| --- | --- | --- |
| 按需回读 | A 已发起推理。回读期间可安排另一个就绪请求 B 计算 | 已接入，重叠程度待测 |
| 用户级预取 | A 发起推理前，按上游信号或预测提前准备 A 对应版本的历史块 | 未接入。需另报提前量、预测正确率、无效字节和误驱逐 |
| 层级预取 | 已知请求后，计算某层时提前加载后面层需要的 KV | 未接入。需要按层安排传输和等待 |
| 层内块级预取 | 按 Attention 的消费顺序提前搬下一批块，计算已到达的块 | 未接入。需要分块就绪通知和部分结果合并。当前 Dense Attention 仍需全部有效历史 |

统计时要分清时刻。若 A 到达时 HBM 缺块，收到请求后才恢复，即使 A 开始计算时所需块已经就绪，到达时仍有缺口。若能在请求到达前完成预取且保留到访问时，才有机会改变到达时的驻留情况。是否把该收益计入正式命中率待专家确认。直接用回放文件里的未来用户名单只能做理想上界。

## 异步搬运的边界

以下结论限定在[本项目的连接器配置](../grbench/host_kv.py)和上面两个上游版本。这里的 Block 是一段连续 token 对应的 KV。一个传输块对应一个设备逻辑块，多个块可合成一次搬运任务。调度器按请求判断回读完成。

| 环节 | 当前实现 | 源码 |
| --- | --- | --- |
| D2H 写入 Host | 完整块可在计算后写出。常规写任务延至下一引擎步提交，复制流先等模型流写完。HBM 驱逐和 Host 写入是不同事件，有限的 CPU 池也可能淘汰旧块 | [写任务提交](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py#L256-L297) |
| H2D 查找与回读 | 请求到达后，按 token 前缀和缓存盐匹配。先找设备连续前缀，再从该边界查 Host，遇到缺块就停。已在 HBM 的前缀不用重复传输 | [连续匹配](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L443-L473) |
| 异步复制 | 昇腾按方向管理 NPU Stream 和 Event，以 `swap_blocks_batch` 批量提交 DMA。同方向任务按事件排序，可与不依赖这些数据的计算重叠 | [昇腾传输实现](https://github.com/vllm-project/vllm-ascend/blob/1557e5b95/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py#L117-L205) |
| 请求等待 | 同步加载预算默认为 0。异步回读时，调度器给该请求分配 0 个新计算 token，置为 `WAITING_FOR_REMOTE_KVS`。收到完成通知后才恢复调度，期间可运行其他请求 | [默认预算](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py#L236-L239) · [暂停计算](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/core/sched/scheduler.py#L1325-L1329) · [恢复条件](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/core/sched/scheduler.py#L3727-L3737) |

当前连接器的 [`wait_for_layer_load` 与 `save_kv_layer`](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py#L120-L141) 均为空实现。提前预测下一个用户、计算第 L 层时加载后续层、同层先算驻留块再用在线 Softmax 合并回读块，都是可研究的方案。Attention 内核自身的分块计算不能证明有 Host 搬算流水。

**验证重叠**　先确认采集窗口内有 KV 回读，再将该次 H2D 起止、其他请求的计算区间、回读完成通知和本请求恢复执行的时刻放到同一时间轴。若无法关联到请求，只报告设备级重叠。实际延迟收益看同负载下无 Profiling 的对照。独立探针串行执行，只验证能否读回。

## 现在能做哪些测试

| 推荐顺序 | 现有入口 | 回答的问题 | 判断边界 |
| --- | --- | --- | --- |
| 1　受控复访 | `probe`，先开 Host，必要时再关 Host | 已从 HBM 挤出的 A 能否从 CPU 内存恢复 | 验证功能和三次贪心输出一致性。单次时延只作线索 |
| 2　Amazon 配对短测 | `test --case amazon --synthetic-history`，分别开、关 Host | 自然复访中有多少输入来自设备、Host 和重算，开启 Host 的净收益如何 | 35 请求/秒是计划发包率。短测不能证明正式 30 分钟达标 |
| 3　分离瓶颈 | `test --case hot`、`--case cold`、`--case uniform` 或 `--case mix` | 8 个热用户反复访问、全新历史、独立随机或人为混合时，Prefill 与排队开销如何变化 | 可用设备组单独做。人工冷热比例不能代替实测命中率 |
| 4　查时间线 | 稳定后对 `test` 加 `--profile` | 是否存在可与 H2D 重叠的计算，以及等待发生在哪里 | 独立采集前 5 秒可能没有 Host 回读。详情见[性能分析](profiling.md) |

**首选先做第 1 项。** Amazon 短测里，A 可能在 HBM 驻留期间就再次访问，或者等到 Host 也已淘汰才回来。此时即使读回功能正常，Host 命中也可能为零。受控复访能单独排查这条链路。后续配对短测测量的是整个系统开启卸载后的净效果，其中也含 D2H 写入和调度开销。要单独比较回读和重算的时延，需重复采样相同的复访条件。

## 第一次执行

在宿主机仓库根目录更新 `bench`。确认分配到的 NPU 空闲，原来的服务若仍在运行，在自己的服务前台 Ctrl+C 停止，容器保持运行。一次只运行一个模型实例，测试窗口不得有其他发包客户端。

```bash
git status --short --branch
git switch bench && git pull --ff-only origin bench
git rev-parse --short HEAD
docker inspect -f '{{.State.Status}}' grkv
npu-smi info
```

若容器为 `exited`，先执行 `docker start grkv`。确认容器看到分配的卡、宿主机上的这张卡可用、容器内已挂载更新后的项目。若有其他人的计算进程，另约时间，不要停止别人的任务。

```bash
docker exec grkv npu-smi info
docker exec grkv grep MemAvailable /proc/meminfo
docker exec -w /workspace/GR-kv grkv python3 scripts/grkv_round.py --help
```

帮助中应该有 `serve`、`probe`、`test` 和 `report`。即使只做合成复访，`serve` 也会校验 Qwen 和 Video_Games 文件。模型保留在版本号子目录即可，按 [资源清单](../configs/assets.lock.json) 定位。

**终端 A** 启动带 32 GiB Host KV 的服务。32 GiB 是本轮建议值，单独占用主机内存，可能使用锁页内存。先核对共享服务器的团队配额。脚本要求可见的主机与容器可用内存至少 40 GiB（32 GiB 加 8 GiB 余量），初筛通过仍要确认分配成功。若配额不足，可先做下文 `--host-gib 0` 设备组并保留结果。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve host01 --host-gib 32
```

**终端 B** 服务就绪后，先单独做受控复访。保持 A 运行，两个终端的实验名一致。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe host01
```

先回传结尾从 `Separate probe` 到 `revisit` 的 5 行。同时出现 `HOST_RESTORE_CONFIRMED` 和 `greedy_outputs_identical=True` 表示本次回读和样例输出一致性检查通过。其他结果按[判读表](#什么证据可以说明复用)排查。若服务启动失败，带回首条关键错误与最后约 20 行脱敏异常。日志保留在 `runs/grkv-round/host01/`，每次重启都换一个新名字。

若要对照相同顺序下关闭 Host 的行为，按下文启动 `device01`，在终端 B 执行 `docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe device01`，预期为 `CONTROL_RECOMPUTE`。若只验证功能就结束，回到终端 A 按 Ctrl+C 停掉本次服务，释放内存和卡资源。

## Amazon 商品历史短测

用现有 `grkv` 一轮观察容量、负载、复用、时延和传输。若运行过其他服务，先停掉自己的服务。新启动的服务选未用过的名称。先确认分配的卡空闲，团队允许使用 32 GiB 主机内存，脚本还要预留 8 GiB。两个终端都在宿主机执行。

```bash
# 终端 A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve items32 --host-gib 32
# 终端 B，待 A 启动后执行
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test items32 --case amazon --rate 35 --seconds 120 --output 3 --profile --verify-host
```

取 30,000 人池末尾 63,000 条事件的前 4,200 条。历史只用窗口前商品，每件商品分配三个标识 token，每人最多保留最近 332 件，余下位置用固定合成输入补到 1,000。没有历史的用户使用全合成输入。看 `History` 中的真实商品覆盖情况。当前是冻结历史、贪心生成 3 token，无语义 SID、Beam、压缩或 3 万人全量预热。

脚本先做串行诊断，再主测 120 秒，之后另采前 5 秒轨迹，最后单独做受控复访。主测统计不含诊断、采集和探针。采集使用新的缓存盐，175 个请求可能没有自然回读。若有错误导致探针跳过，服务正常时可单独运行 `docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe items32`。

| 先看摘要中的字段 | 如何判断 |
| --- | --- |
| `Graph`、`KV`、`History`、`Plan` | 核对实际容量线索、输入组成和计划发包。图捕获不能单独证明回放 |
| `Errors`、`Rate`、`Backlog`、`Trend`、`E2E ms` | 区分发送与成功吞吐，检查 100 ms 内完成量、超限、排队与积压。窗口边界可能有晚完成 |
| `Prompt source`、`Transfer MiB` | 仅在 `reconciled=True` 时解读主测输入 token 的 HBM、Host、重算比例。完整用户驻留率仍为 NA |
| `Separate probe`、`Profile` | 回读探针通过与主测是否实际发生回读分别判断。采集成功后仍需看时间线才能判断掩盖程度 |

回传 `GRKV FEEDBACK BEGIN` 至 `GRKV FEEDBACK END`。做同输入的设备对照时，停掉自己的上一组服务，再依次使用下面两个终端。Host 内存不足时也可直接从设备组开始。

```bash
# 终端 A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve items0 --host-gib 0
# 终端 B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test items0 --case amazon --rate 35 --seconds 120 --output 3 --profile --verify-host
```

对比前确认两组的 `order`、`active`、`item_tokens`、模型和 KV 配置一致。不要拿下方 60 秒纯合成历史组做对照。当前入口最长 120 秒，正式 30 分钟测试另行准备。

## Amazon 配对短测

链路确认后，分别用新启动的两组服务，避免上一轮受控复访的缓存状态只影响其中一组。先在终端 A 停掉自己的服务，再启动下一组。以下命令在各自终端执行。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve amazon32 --host-gib 32
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test amazon32 --case amazon --synthetic-history
```

在 A 停掉上一个服务后，依次在对应终端执行。必须显式指定 `--host-gib 0`，让设备对照与 Host 实验拥有相同的用户标识生命周期。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve device01 --host-gib 0
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test device01 --case amazon --synthetic-history
```

回传两组 `GRKV FEEDBACK BEGIN` 至 `GRKV FEEDBACK END`。两组使用同一模型、22 GiB KV 池、30,000 人池、固定历史 1,000 token、普通输出 3 token、35 请求/秒、60 秒。核对两份摘要的 `order`、`active` 和服务参数一致。先看失败与积压、来源计数是否对账，再比较 Host 回读字节、重算占比、窗口内成功吞吐和 E2E 分位。

如需将链路检查附在短测后面，两组 `test` 都可加 `--verify-host`，预期 Host 组为 `HOST_RESTORE_CONFIRMED`，设备组为 `CONTROL_RECOMPUTE`。主测失败可能跳过验证。稳定后可给 `test` 增加 `--profile`，另采同一轨迹前 5 秒。采集段和恢复验证都不进入基线统计。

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
