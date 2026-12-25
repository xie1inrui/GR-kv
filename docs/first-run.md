# 独立 vLLM-GR 环境的单卡实验

现有普通 vLLM-Ascend 容器 `grkv` 使用[Host 配对实验](host-kv.md)。本文的 Beam 和服务启动参数仅用于独立的 vLLM-GR 环境。不同阶段的范围见[共享基线](project-context.md)。

## OneRec 与 910B 版本对照

[OpenOneRec 官方说明](https://github.com/Kuaishou-OneRec/OpenOneRec)将 OneRec-1.7B 的骨干列为 Qwen3-1.7B。[vLLM-GR 的模型说明](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/docs/models/onerec.md)和 [A2 模型测试](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/tests/ascend/test_onerec_model.py)覆盖该推荐权重。其他 Qwen 微调权重需单独验证模型结构、词表、历史模板和解码限制。

| 环境 | 运行方式 | 验证范围 |
| --- | --- | --- |
| [vLLM-GR v0.34.0 官方 A2 组合](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/docs/getting_started/installation/npu.md) | Linux ARM64、910B、兼容 CANN 9.3.0 的驱动，vLLM 0.34.0、vLLM-Ascend 0.34.0rc1 和匹配的 GR 算子 | [OneRec 快速示例](https://github.com/vllm-project/vllm-gr/blob/v0.34.0/docs/getting_started/quickstart.md#ascend)用 Eager、宽度 128、3 步 Beam。示例跑通不能证明 Graph、并发 Host 卸载或 Amazon 精度 |
| [本仓库镜像脚本](../scripts/prepare.sh)固定的 [4aaaaeca](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/getting_started/installation/npu.md) | 原生 GR Ascend 插件，vLLM 0.36.0rc0，独立镜像 | 本文下方脚本走此路线，不能直接套用 v0.34.0 的安装步骤 |
| 现有 `grkv` 容器 | 普通 vLLM-Ascend 开发版，未安装 GR | 原始 Qwen3-1.7B 或[本地 OneRec 权重](onerec-round.md)做缓存和时延测试，均用贪心解码。GR 在独立环境准备 |

OneRec 自带推荐语义与词表。用于 Amazon 的有效推荐评测还需要相匹配的商品 SID、映射、推荐权重和候选库。只替换模型路径无法完成这一步。

## 先区分两种问题

这次先测在固定用户历史和访问顺序下，vLLM-GR 的原生前缀缓存可以复用多少计算，复访能省多少时间。**在服务器执行推理，Mac 只负责写代码和读报告。** 首次无需在 Mac 下载权重或重跑公开集。

| 材料 | 能提供什么 | 本次怎样用 |
| --- | --- | --- |
| [Amazon Reviews 2023，Video_Games 5-core](https://amazon-reviews-2023.github.io/data_processing/5core.html) | 用户、商品、评分、发生时间 | 只用用户复访顺序。抽 30,000 人，取最后 63,000 个事件，保留顺序，以 35 请求/秒重放 |
| [Qwen3-1.7B](https://www.modelscope.cn/models/Qwen/Qwen3-1.7B) | Decoder-only 权重和 tokenizer，28 层、8 个 KV 头 | 每个局部用户号生成一条固定的 1,000 token 合成历史。相同用户回来时前缀不变 |
| vLLM-GR | 对候选序列做 Beam Search，可按商品目录限制输出 | 初始建议用全词表、宽度 128、3 步，无 SID 边界标记。属于实验参数，后续按合作方负载调整 |
| Semantic ID（SID） | 用一组离散码表示一件商品。相似商品可能有相同的前几级码 | 主实验没有 Amazon SID 映射，生成的 3 个 token 没有商品语义。不能据此报 NDCG |
| [OneRec-1.7B](https://huggingface.co/OpenOneRec/OneRec-1.7B) | 上游已验证的推荐权重、SID 词元和示例 | 可选的真实 SID 通路自检。其视频编码不能直接复用为 Amazon 商品编码 |

**示例**　假设商品 A 编为 `[12, 5, 7]`，B 编为 `[12, 5, 19]`。用户看过 A，推荐模型读取 A 的码序列，逐级预测下件商品的码。目录约束在每一步排除不存在的组合，最后将合法码反查成商品。码本规定数字含义，tokenizer 规定这些码怎样成为模型输入，训练让模型学会从历史预测后续。随便给 ASIN 分配三个随机数字只能模拟形状。

## 第一次需要带到服务器的东西

优先使用一张独占的 910B3 或 910B1，Linux ARM64 宿主机，已安装与镜像 CANN 兼容的昇腾驱动及固件，能使用 Docker、Buildx、Git、curl 和 Python 3.9+。脚本按标准 Atlas A2 Linux 驱动目录编写。对已有容器、Kubernetes、非标准设备挂载或 x86_64 服务器，先让平台人员确认镜像和设备映射，勿直接套用宿主机命令。

```bash
uname -m
npu-smi info
docker version
docker buildx version
```

确认 `aarch64`、所分配的物理 NPU 编号与空闲内存。标准脚本显式挂载一张设备和驱动，服务只监听容器里的 127.0.0.1，测试脚本通过 `docker exec` 进入同一容器。无需放通外网端口或给助手服务器权限。

### 一次性准备

将这个项目复制到服务器或从团队仓库克隆。以下命令都在该项目根目录运行。

```bash
# 默认将下载内容放入项目下 Git 忽略的 assets/
bash scripts/prepare.sh
```

准备脚本等价于依次执行 `bash scripts/prepare.sh image` 和 `bash scripts/prepare.sh data`。前者构建固定版 GR 镜像，后者下载并校验 Qwen3-1.7B 全目录约 4.08 GB、Video_Games 评分表约 12.8 MB。首次不需要 Amazon 全量评论、商品图片、0.6B 或 OneRec 权重。若多人共用目录，可在准备和启动的终端均设置 `export GR_ROOT=/data/gr/public`。下载目录须允许创建硬链接。

**下载慢或中断时**，在原仓库根目录、相同的 `GR_ROOT` 下运行：

```bash
python3 scripts/assets.py qwen17 --jobs 4
python3 scripts/assets.py qwen17 --check
```

ModelScope 的两个权重文件按顺序处理，单个大文件默认用 4 条连接并行下载。进度行显示当前文件的完成比例、本轮平均速度和预计剩余时间。中断后重跑第一条命令即可续传。可以把并发调为 2 或 8，无需清空进度。共享网络限速时，增加连接未必提速。

**只在从旧版脚本切换时**，若旧进程仍在下载，先别停止。另开终端进入同一份仓库，更新 `bench` 后运行 `python3 scripts/assets.py qwen17 --save-partial`。看到 `Saved ... bytes` 后再在原终端按 Ctrl+C，然后用上面的命令续传。此操作复制当时已有的字节，原进程之后下载的少量数据可能需要重下。若没有找到临时文件，先核对下载目录与旧进程状态。

大文件按 64 MiB 分段，断点放在模型版本目录的 `.downloads/` 下。组装时会额外占用约一个分片的磁盘空间。仅在大小及 SHA-256 一致后发布完整文件。校验失败的分段会隔离为 `.bad-*`，重新执行会从头获取该文件。如果服务器忽略 Range，脚本退回普通单连接下载，该模式没有分段续传。

- [固定的 vLLM-GR 版本](https://github.com/vllm-project/vllm-gr/tree/4aaaaeca81d05def8962e1ac951f78291eb24efe) 的 [NPU 构建说明](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/getting_started/installation/npu.md)指定 Linux ARM64、CANN 9.3.0、vLLM 0.36.0rc0、torch 与 torch-npu 2.14.0、xLLM 算子和 GR 的原生 Ascend 插件。与之前的普通 vLLM-Ascend 镜像分开。构建需要访问上游镜像、代码和依赖源，可能是第一次最耗时的步骤。
- **无外网时**，在有网 ARM64 构建机准备同一套资源。用 `docker save -o gr4-image.tar gr4-ascend:4aaaaeca` 导出，服务器用 `docker load -i gr4-image.tar` 加载。复制 `assets/models/` 与 `assets/datasets/` 后分别执行 `python3 scripts/assets.py qwen17 --check` 和 `python3 scripts/assets.py games --check`。内网已有同版镜像可设置 `GR_IMAGE`。请保留仓库中的版本清单。
- **可选正对照**，若要先确认上游真实 SID 通路，或 Qwen 无约束 Beam 不兼容，在有网环境用 `hf download OpenOneRec/OneRec-1.7B --local-dir "${GR_ROOT:-$PWD/assets}/models/OneRec-1.7B"` 下载可信权重并记录 revision。需要保留准备镜像时的固定 GR 源码目录。执行 `NPU_ID=0 bash scripts/start.sh onerec`，该模式单独起服、用上游两条 SID 样本校验目录、打印 `SUCCESS` 后退出。不要与 Qwen 服务同时占用同一张卡。示例会信任模型代码，仅使用审查过的快照。

### 日常只有两个入口

**终端 A**　把 0 换成分配到的卡号，保持进程运行。

```bash
NPU_ID=0 bash scripts/start.sh
```

**终端 B**　在同一台宿主机、同一用户、同一项目目录运行。

```bash
bash scripts/test.sh
```

默认先查 `/health` 和 `/v1/models`，确认别名 `gr17`。8 次独立预热后，发送 A、A、B、A、换命名空间的 A 共五次。验证每次返回 128 个候选、合计 384 个生成 token 和输入长度。随后自动准备轨迹并运行 60 秒、2,100 条的短测。第一次通过后再执行 `bash scripts/test.sh full` 运行 30 分钟。终端 A 用 Ctrl+C 正常结束。下一组更改启动参数前先停掉上一组，新的结果目录会自动创建。

| 目的 | 终端 A 的启动参数 | 终端 B 的命令 |
| --- | --- | --- |
| 验证复访、隔离与短测 | `NPU_ID=0 bash scripts/start.sh on observe` | `bash scripts/test.sh` |
| 只验五次请求，不需要 Amazon | 同上 | `bash scripts/test.sh smoke` |
| 尾页对照，1,024 历史加 1 查询 | 同上 | `bash scripts/test.sh aligned` |
| 无前缀复用对照 | `NPU_ID=0 bash scripts/start.sh off observe` | `bash scripts/test.sh` |
| 正式记录页命中率 | 重新启动 `on observe` | `bash scripts/test.sh full` |
| 无监测代码的性能对照 | 分别启动 `on plain` 和 `off plain` | 每次先 `bash scripts/test.sh`，再 `bash scripts/test.sh full` |
| 采集独立的性能跟踪 | `NPU_ID=0 bash scripts/start.sh on profile` | `bash scripts/test.sh profile`，完成后尽快在 A 停服，等待 msprof 刷盘 |

若多人使用同一账号，两端设置相同的唯一 `GR_CONTAINER`。同一服务上一次只跑一个客户端。每次运行使用新的命名空间，避免复用上一轮的用户前缀。做严格冷启动比较时重新起服，单独报告预热方式。`profile` 模式要求镜像内的 `msprof` 支持应用拉起，采集覆盖启动期，分析时只取稳定请求区间。

## 先看两个问题

1. **首次调度时复用了多少历史？** 只统计单卡本地 KV、无外置 KV 连接器的请求。[上游 HTTP 结果转换](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/vllm_gr/entrypoints/beam_search/output_processor.py#L269-L326)没有传出逐请求缓存数。`observe` 校验固定源码的 SHA-256，在新目录复制包，仅在副本插入观察函数，不改已安装包。它从首次调度的 `NewRequestData.num_computed_tokens` 记录本地已计算前缀，不写入用户原文。若首次调度和请求数对不上、出现重复、块大小变化，拒绝输出命中结论。
2. **命中是否降低 E2E，且成功吞吐达到多少？** 比较相同负载、相同模式下 APC 开和关，比较有、无复用两组时延。Beam 的 HTTP 响应一次返回全部候选，不能通过首字节反推 Prefill 或逐 token 时延。正式时延以没有观察代码的 `plain` 对照为主。报告窗口内成功率、P50/P95/P99、最大值、超过 100 ms 的请求、发包滞后和排空数量。按计划发送 35 次/秒和实际完成 35 次/秒不同，窗口末尾的请求可能在结束后才完成。

### 为什么复访预期是 896

[当前原生 Ascend 后端](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/vllm_gr/platforms/npu/platform.py#L161-L166)要求每块 128 token。普通 APC 复用完整页，并为生成保留至少一个查询 token。1,000 token 最多命中 7 页，共 896 token，尾部 104 个仍需计算。默认五次请求预期 `[0,896,0,896,0]`，关闭 APC 全为 0。对齐诊断预期 `[0,1024,0,1024,0]`，不能与标准 1,000 长度混报。

| 汇总字段 | 含义 |
| --- | --- |
| `logical_lru_rate` | 按计划到达顺序模拟的用户 LRU 命中。200 人上限由客户端轮换缓存盐控制，旧物理页仍可能驻留 |
| `reuse.all_eligible_pages_rate` | 成功请求中首次调度复用了全部 7 个可复用页的比例 |
| `reuse.eligible_page_reuse_rate` | 实际复用页数合计占全部可复用页数的比例 |
| `reuse.token_reuse_rate` | 复用 token 总数除以输入总数。即使每次都复用 7 页，最高也只有 89.6% |
| `hbm_full_history_hit_rate` | 当前为 `null`。整份历史在请求到达时已经驻留的比例需要用户级目录和到达时刻的计数，当前不能据此申报 >95% |
| `success_per_s`、`e2e_ms`、`from_schedule_ms` | 窗口内完成吞吐、从发出起计与从计划到达起计的时延。另看失败原因和 `launch_lag_ms` |

**口径限制**　200 个可复用逻辑用户、引擎 22 GiB KV 池和物理常驻 200 份完整用户 KV 是三种约束。此脚本提供前两项。上游 [User KV](https://github.com/vllm-project/vllm-gr/blob/4aaaaeca81d05def8962e1ac951f78291eb24efe/docs/configuration/README.md#user-history-kv-residency) 属于离线单请求和特定图模式，不能默认替代 HTTP 并发测量。后续要做完整驻留验收，需在真实用户目录按到达时刻统计版本、所需总页、在 HBM 的页和未覆盖尾部，区分首次访问、预取命中、部分命中和全命中。

## 结果在哪里

终端 A 显示宿主机输出目录，默认 `runs/gr17-*/`。每个测试子目录有 `summary.json`、`plan.json`、请求明细，服务支持时还会有前后两份 Prometheus 计数。每个通过的子测试都生成 `review.zip`，只含设备与版本、启动配置、计划、汇总和校验值。先在团队内审阅，再把允许共享的压缩包带回 Mac。请勿发服务器地址、口令、原始用户数据和完整日志。失败时保留首个异常及上下文，去掉内部路径、主机和令牌。

- 镜像失败先查宿主架构、CANN 与驱动、xLLM 算子和 `vllm check-env --gr --npu`。若只有 Qwen 失败，先跑上游 OneRec 正对照。当前公开支持清单重点为 OneRec，原始 Qwen3-1.7B 的原生 GR 无约束 Beam 属于待实机验证的实验路径。
- `Unexpected GR scheduler` 表示监测点不匹配。可先用 `on plain` 验证服务，不要绕过版本校验去算命中率。若候选数、命名空间或实际页长异常，先停在 smoke。
- `client_saturated`、超时、发包明显滞后均表示负载没有按计划完整执行。优先排查客户端与服务队列。不要只对成功样本宣称达标。

详细的分析方法见[性能跟踪与设计判断](profiling.md)。
