# 910B 单卡基线与 310P 对照

首次跑 vLLM-GR 请按[服务器首测](first-run.md)操作。本页中的普通 vLLM-Ascend 及 `scripts/probe.py` 仅作跨硬件对照，请勿在 GR 容器中安装另一套插件。

**当前助手只能访问 Mac。** 本地负责准备代码、核对配置、CPU 回放及分析脱敏结果。下列 NPU 命令由团队在分配到的服务器环境执行。没有实机结果前，不据理论规格宣称达到吞吐或时延目标。

## 平台选择

| 平台 | Cube / Vector 核 | 内存依据 | 建议任务 |
| --- | ---: | --- | --- |
| 910B3 | 20 / 40 | [公开实机示例](https://github.com/vllm-project/vllm-ascend/issues/12581)显示 65,536 MiB | 优先用一张独占卡，运行完整推理基线及迁移对照 |
| 910B1 | 24 / 48 | [公开实机示例](https://github.com/vllm-project/vllm-ascend/issues/152)显示 65,536 MiB | B3 排队时使用，另可独立复核算子并行度的影响 |
| 910B4 | 20 / 40 | 专家参考值为 32 GB、0.8 TB/s。[实机示例](https://github.com/vllm-project/vllm-ascend/issues/13585)显示 32,768 MiB | 对最终使用该机型的结论做复测。核对后缀，[B4-1 示例](https://github.com/vllm-project/vllm-ascend/issues/7447)容量不同 |
| 310P | 独立软件路径 | 检查单芯片实测空闲空间 | FP16 小池功能验证和已校准的日常回归 |
| Mac / CPU | 无需加速卡 | 只保存键与元数据 | 全量 200 人缓存和缩小到 64 人的确定性回放 |

核数来自昇腾[编译器目标定义](https://github.com/Ascend/AscendNPU-IR/blob/0a5ff17487e8db90331bacc861e7cfd205860453/bishengir/include/bishengir/Dialect/HACC/Targets/NPUTargetSpec.td#L78-L112)。[vLLM-Ascend 硬件映射](https://github.com/vllm-project/vllm-ascend/blob/4d3b537d19d7cb7788c66a3eea4ef088432c5bd0/vllm_ascend/device/hardware.py#L25-L46)将三款 910B 归为 A2。两类来源分别给出编译目标和软件路径。公开日志只说明特定机器，实际可见资源受板型与虚拟化影响。B1 多 20% 核数不代表端到端快 20%。同为 A2 也不能证明芯片只做了屏蔽或降频。

**一次实验先用一张卡。** 1.72B 个独立参数按 16 位估计约 3.2 GiB，加 22 GiB KV 约 25.2 GiB。另留图捕获、算子工作区、输出及 Beam 分支空间。更大的 B1/B3 不能借用额外内存扩大参考池。移到 B4 前检查包含驱动和进程开销的整卡峰值，使用目标卡实际可用字节做准入。另测 HBM 读写、主机传输、Prefill 重算、解压与 P99。相同容量不会模拟带宽。自定义算子应按运行时核数分块，复核二进制兼容性，按需重新编译。A100 仅作为可选 CUDA 对照。

单卡能开展实验，35 次/秒且单次时延 ≤100 ms 仍需实测。30,000 人全量历史若完整保存将占约 3.13 TiB，按需重算或分层存放。只有要并行跑多组、开展更大规模训练，或确认单卡瓶颈后才评估额外卡。增加副本会改变用户路由及总缓存容量，结果另列。

## 在 310P 上开发的判据

| 对照组 | 固定条件 | 验证范围 |
| --- | --- | --- |
| B3 主基线，B1 可替代 | 1.7B、BF16、1,000 token、22 GiB、最多 200 人 | 全量效果与性能 |
| 同一张 910B 的缩小对照 | FP16、例如 8 GiB 和 64 人 | 先辨别容量和精度变化的影响。必要时单独只切换精度 |
| 310P 缩小对照 | 与 910B 缩小对照使用同一套输入和预算 | 先检查算子能否运行，再检查功能、决策和相对收益 |
| B4 复核 | 恢复主基线并使用同一轨迹、精度和输出 | 峰值内存、首访与复访、吞吐、时延、预取和压缩收益 |

8 GiB / 64 人是建议例子，按 128 token 一页时 64 份历史占 7 GiB。若设备或实现受限，两端同时下调。统一模型与 tokenizer 版本、序列、随机种子、用户键、预热、到达时间和缓存预算。记录实际块大小和可用块数。若两端块大小不同，隔离用户级逻辑命中和引擎块级命中。

- 固定顺序、等大静态对象、无预取的确定性回放应逐请求比对命中、驱逐、失效记录。策略实现不依赖硬件，这部分可以直接在 Mac 做。
- 310P 若能跑通同一 1.7B，且小池下的用户隔离、历史追加、换权失效、恢复误差及候选质量满足预先约定的标准，可承担这些回归。先排查差异，再扩大使用范围。
- 比较优化与未优化版本时，从冷启动、热访问、热点迁移等多条轨迹中分别计算同卡收益，重复运行，查看策略排序是否一致。单次同向不能证明普遍迁移。涉及算子、搬运、预取提前量的改动仍在 910B 上验证，正式 22 GiB 测试保留在 910B。

**Mac 上的容量检查**　先用 `python3 scripts/assets.py games` 准备评分数据。以下命令只模拟用户键，未执行 FP16 推理。

```bash
python3 -m grbench --scenario all
python3 -m grbench --scenario all --pool-gib 8 --resident-users 64 --kv-dtype float16
```

同一 Amazon 轨迹、同一批 63,000 次请求，LRU 在 200 人时命中 21,927 次（34.80%），64 人时命中 19,432 次（30.84%）。这 3.96 个百分点由容量差异引起，不能解释成设备差异。

**团队在服务器上采集环境**　在已安装 torch-npu 的实验容器内，服务启动前执行。脚本只查询分配给当前作业的逻辑设备，不发网络请求。它会初始化 NPU 上下文，不能据此推算引擎启动后的 KV 空间。

```bash
mkdir -p runs
python3 scripts/ascend_info.py --device 0 > runs/device.json
```

每台机器单独保留输出。可选字段缺失显示 `null`。另记录镜像 digest、实际 KV 块数、并发、模型和轨迹版本、峰值与成功请求统计。团队审核后只将脱敏结果带回 Mac。无需提供登录信息或原始服务器日志。

## 1　下载并校验

在有网机器设置 `GR_ROOT`，例如共享文件系统已挂载至 `/mnt/gr-public` 时使用以下命令。单机开发可省略 export，默认落在仓库下的 `assets/`，Git 会忽略。使用 Python 3.9+、curl 和支持硬链接的目录。

```bash
export GR_ROOT=/mnt/gr-public
python3 scripts/assets.py games
python3 scripts/assets.py beauty
python3 scripts/assets.py qwen17
python3 scripts/assets.py qwen17 --check
```

1.7B 目录约 4.08 GB，按版本固定并逐文件校验。只查配置时用 `python3 scripts/assets.py qwen17 --config-only`。`--check` 不联网。校验失败保留原文件，先排查版本或下载是否完整。若使用容器，代码和资产分别挂载，服务只需读取权重。输出目录单独可写。

## 2　通用 vLLM 单请求探测

由团队成员在分配到的单卡容器中执行。用 `npu-smi info` 在现场核对准确后缀与空闲内存。昇腾按[官方快速入门](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/quick_start.html)选择匹配驱动的镜像，查阅时 Ubuntu 的 310P 对应 `quay.io/ascend/vllm-ascend:v0.30.0.post2-310p`，A2 对应 `quay.io/ascend/vllm-ascend:v0.30.0.post2`。固定镜像 digest 并记录宿主机驱动、框架和算子版本。

下面两段命令二选一。服务端与探测客户端位于同一容器或网络命名空间。先关闭自动前缀缓存，完成后换成 `APC=--enable-prefix-caching` 重启，保持其他参数一致。

**910B3 或 910B1 单卡基线**　容器只暴露团队分配的一张整卡，TP、PP、DP 均为 1。使用 A2 镜像，启动后核对实际 KV 块数。检查 22 GiB 是否生效。

```bash
MODEL=$(python3 scripts/assets.py qwen17 --check) || exit 1
APC=--no-enable-prefix-caching
vllm serve "$MODEL" --served-model-name gr17 --host 127.0.0.1 \
  --dtype bfloat16 --max-model-len 2048 --max-num-seqs 8 "$APC" \
  --kv-cache-memory-bytes 23622320128 \
  --enable-prompt-tokens-details --enable-per-request-metrics
```

**310P 的首次命令**　[Atlas 300I Duo 官方示例](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/getting_started/quick_start/online/qwen3-0.6b-310p.inc.md)验证的是 0.6B。这里将权重换成 1.7B，须在实际板型确认。先让引擎自动分配 KV，记录有效块数和预算。若失败再用 0.6B 定位问题。需要跨平台比较时，在 910B 上另跑 FP16，两边都用实测能满足的小池。若两端均能用 8 GiB，给下方 310P 命令增加 `--kv-cache-memory-bytes 8589934592`，并将上方 910B 命令的精度和 KV 字节数改成相同值。

```bash
MODEL=$(python3 scripts/assets.py qwen17 --check) || exit 1
APC=--no-enable-prefix-caching
vllm serve "$MODEL" --served-model-name gr17 --host 127.0.0.1 \
  --dtype float16 --max-model-len 2048 --max-num-seqs 8 "$APC" \
  --enable-prompt-tokens-details --enable-per-request-metrics \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}'
```

另开终端验证模型。只运行 `python3 scripts/probe.py --tokens 1000` 会准备输入而不发请求。加 `--run` 后预热 3 次，每组首次和立即重复的请求共用缓存盐，不同组隔离。输出 16 个 token 是普通解码的探测值，后续以约定的 SID 深度和 Beam 取代。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
mkdir -p runs
RUN=$(mktemp -d runs/gr17-XXXXXX)
python3 scripts/probe.py --run --tokens 1000 --pairs 8 > "$RUN/fixed.jsonl"
python3 scripts/probe.py --run --pairs 8 > "$RUN/beauty.jsonl"
```

检查 `cached_tokens`、`server_ttft_ms`、`client_e2e_ms` 和末尾的 `completed_pairs`。缺失字段为 `null`，不能按零命中处理。TTFT 含排队开销，不能当作纯 Prefill 时间。普通前缀缓存可能只复用完整页，必须另测完整用户命中。`--max-num-seqs` 限制调度并发，不限制总驻留用户数。[KV 池参数](https://docs.vllm.ai/en/v0.30.0/configuration/engine_args/)只控制预算。强制用户上限需要接入用户级缓存管理器。

## 3　正式压测接口与验收

当前已提供 CPU 轨迹、通用串行探测及 GR 开环客户端。以下为实机核查项和完整用户缓存的后续实现要求。

1. 使用 `python3 -m grbench --scenario all --out runs/v1` 导出轨迹。按 `request_id,offset_us,user_key` 开环发送，时间从统一单调时钟起算。允许并发，不等上个请求返回。记录计划时间、实际发送、首 token、完成与失败。避免在发包器积压时漏掉排队延迟。
2. 访问键包含模型版本、局部用户号、历史版本与前缀摘要。相同用户的固定前缀必须可复现。新历史、权重切换、跨用户隔离单独验证。未命中要记录重算还是从主机加载。
3. 记录到达时已完整驻留的用户请求数、部分命中块数、缓存 token、字节、预取命中及无效搬运。应用和设备计数交叉核对。离线用户命中、引擎前缀命中、业务 HBM 命中分别展示。
4. 分开报告冷启动和预热稳态，各组使用相同轨迹。按 1,800 秒内成功完成量计算吞吐，单列跨窗口完成和残余队列。扫描 35 及以上到达率，记录时延分位数、最大值、超限率、错误和吞吐。35 请求/秒的计划负载本身无法证明达标。
5. 推荐任务另开 [vLLM-GR CUDA](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/getting_started/installation/gpu.md) 或[原生 Ascend 环境](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/getting_started/installation/npu.md)。所查提交采用 vLLM 0.36.0rc0。原生 Ascend 面向 ARM64、910B 单卡 Beam，不加载 vLLM-Ascend。[User KV](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/configuration/README.md#user-history-kv-residency) 限制为 Ascend 离线单请求等条件，不应假设其直接支持 A100 或本项目的并发测试。先验证具体算子和推荐权重兼容性。
