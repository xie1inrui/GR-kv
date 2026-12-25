# OneRec-1.7B 与 Amazon 的 KV 首测

本轮用现有单卡容器 `grkv` 里的普通 vLLM-Ascend 加载 OneRec。先测 HBM 能直接复用多少完整前缀块，多少需要从 Host 读回，35 请求/秒下的时延和排队如何。[首测实机分析与低负载对照](onerec-results.md)已记录。未启用 vLLM-GR Beam、约束解码、独立 Embedding Cache 或 KV 压缩。Graph 使用后端默认策略，捕获日志不能证明实际回放。

## 服务器操作

在已挂载进容器的宿主机仓库根目录执行。先停止自己的旧服务，确认工作区干净、分配的卡空闲、无其他发包客户端。容器若显示 `exited`，用 `docker start grkv` 启动。

```bash
git status -sb
git switch bench && git pull --ff-only origin bench
git rev-parse --short HEAD
docker inspect -f '{{.State.Status}}' grkv
npu-smi info
```

终端 A 检查设备与主机配额，启动后保持运行。单卡 910B3，BF16，22 GiB 设备 KV，32 GiB 额外 Host 内存，预检另留 8 GiB。若配额不足，先用下方设备对照组。

```bash
docker exec grkv npu-smi info
docker exec grkv grep MemAvailable /proc/meminfo
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve rec32a --model onerec --host-gib 32 --block-size 128
```

服务启动时应看到 `served as onerec17`、三组 SID 的词表大小和 Host 内存预检。脚本使用容器内的 `GR_ROOT` 或仓库 `assets/`。在 `models/OneRec-1.7B/` 或其唯一的版本子目录查找配置、分词器和 safetensors，检查框架所需的模型形状、权重分片是否存在和大小，记录配置摘要。没有对权重做上游逐字节校验。评分表按资源清单校验。缺文件时不会下载或回退到 Qwen。

终端 B 等服务启动后执行。首轮把以下步骤串起来，只有主测窗口用于性能比较。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test rec32a --case amazon --prefill-users 256 --rate 35 --seconds 120 --output 3 --profile --verify-host
```

| 阶段 | 具体行为 |
| --- | --- |
| 串行诊断 | 用单独的缓存盐做 1、3、16 token 输出的首访、复访，预热服务 |
| 用户 Prefill | 仅从窗口开始之前的记录，按最近访问取 256 名不同用户，再按最后一次访问从早到晚发出。每人 1,000 输入、1 输出，复用主测的历史与盐。允许把完整块异步写到 Host |
| 主测 | 种子 42 抽 30,000 名候选用户。从按时间戳和行号排序的末 63,000 个事件中，取前 4,200 个，以 35 请求/秒开环发出。每请求 1,000 输入、3 个贪心输出。排空后取计数差 |
| 独立采集 | 开启用户预热时，沿用服务与缓存盐，采集紧接着的 175 个事件，另计 5 秒加排空和导出。未设用户预热的旧命令仍以新盐重放前 5 秒 |
| 独立回读验证 | 使用另一组缓存盐，对 A 首访、立即复访、插入 256 份陌生历史、再次访问 A，见[证据判读](host-kv.md#什么证据可以说明复用) |

256 是实验设置，200 人 LRU 仅作逻辑对照。按每块 128 token 计算，256 人可复用的 896 token 前缀合计约 24.5 GiB，给 22 GiB 池制造压力。Host 和设备可同时持有相同块。没有给 3 万人预建快照，也不保证最后 200 人全部驻留。预热的 D2H 指标只能说明观察期间的写入量，验证能读回还要看探针。

## 输入与指标

脚本从 [OneRec 分词器](https://modelscope.cn/models/OpenOneRec/OneRec-1.7B/resolve/master/tokenizer_config.json)读取三个 SID 词元族和边界符。默认把窗口前商品序号按三位 64 进制映射到这三族，保留每人最近至多 199 件，不足部分用每人固定的合成三元组填充。4 个合成头部 token、199 组各 5 个 token 和最后 1 个开始符组成 1,000 token。窗口内历史冻结。这是性能输入，未学习商品语义，不能评价 NDCG。若提供 `--sid-map`，文件应将 `parent_asin` 映射到三个对应阶段的实际模型 token ID。

| 终端行 | 判读方式 |
| --- | --- |
| `Prefill excluded` | 已经完成 Prefill 的人数、与主测重叠的人数、预热 D2H 和耗时，均在主测外 |
| `HBM blocks` | 主测成功请求中，实际从设备复用的完整前缀块占可复用完整块的比例。固定长度、单卡、全注意力下按来源计数折算。排除 Host、未满块和逻辑模拟 |
| `Eligible blocks` | 同一分母下由 Host 恢复和重算的完整块数。末尾 token 另计到 `Prompt source` |
| `Lookup tokens` | 调度器查询的设备和外部命中，独立的查询比例仅在查询 token 总量匹配时展示 |
| `Rate`、`Backlog`、`E2E ms` | 成功吞吐、100 ms 内成功吞吐、积压、排空、P50/P95/P99 和超限次数。发包率本身不能证明达标 |
| `Transfer MiB`、`Profile only`、`Separate probe` | 分开看主测搬运、采集段 H2D 和受控恢复。采集段可能没有回读，不能把任意 H2D 或累计传输耗时当作 KV 等待 |

块长 B 优先取引擎 `cache_config_info`，缺失时标记 `cli` 并按指令值估算。保留最后一个查询 token，每请求可复用完整块数为 `floor((1000 - 1) / B)`。B 为 128 时每请求 7 块，尾部 104 token 不入分母。若 4,200 个请求均成功，分母为 29,400，分子为主测 `local_cache_hit` 增量除以 128。来源对不上、块长冲突、未对齐或发出后有请求失败时显示 `NA` 和原因。客户端未发出的丢弃单列。完整用户到达时的驻留率仍为 NA。

依据见 [vLLM 设备与外部来源](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/metrics/stats.py#L445-L482)、[本项目统计](../grbench/host_kv.py)和[请求构造](../grbench/onerec.py)。

## 回传与设备对照

回传 `GRKV FEEDBACK BEGIN` 至 `GRKV FEEDBACK END`。本地结果保留在 `runs/grkv-round/rec32a/`。如果采集或探针失败，主测摘要仍可从同一目录重印。服务仍运行时可单独补探针。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py report rec32a
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe rec32a
```

如要判断 Host 净收益，先在 A 按 Ctrl+C 停本次服务，再分别在 A、B 执行。两组的预热与主测顺序摘要应一致。重启服务时更换实验名。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve rec0a --model onerec --host-gib 0 --block-size 128
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test rec0a --case amazon --prefill-users 256 --rate 35 --seconds 120 --output 3 --profile --verify-host
```
