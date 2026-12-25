# GR-kv

Memory Management and KV Cache Compression for Generative Recommendation

## 生成式推荐的用户 KV 缓存与压缩

**新窗口、开发者和评审**　先[核对 GitHub 上的代码版本](docs/workflow.md#新窗口先读)，再读[难题 4 共享基线](docs/project-context.md)和对应实现。共享基线区分总体目标、业界已有能力、本项目进度和待验证的问题。

这是 `bench` 分支的开发与测试指南。团队从 `bench` 创建任务分支，先合入 `bench`，实机结果通过复核后再发起 `bench → main` 的 Pull Request。服务器首次检出选择 `bench`，已有检出在工作区干净时执行 `git pull --ff-only origin bench`。

首阶段以 **Qwen3-1.7B、每用户 1,000 个历史 token、22 GiB KV 池** 为基准。200 人是参考容量，Host 配对实验按块管理实际驻留。优先用一张独占 910B3，排队时可换 910B1。910B4 是参考环境。310P 与 910B 先做同容量、同精度对照，再决定哪些回归可以交给 310P。详见[硬件与迁移测试](docs/baseline.md)和[两张规格表](docs/spec.md)。

**当前工作**　[OneRec 首轮实机分析](docs/onerec-results.md)记录了一次过载运行。计划 35 请求/秒，窗口内完成 23.66 请求/秒，实际发出请求的 HBM 完整前缀块复用率为 34.21%。有 Host 回读证据，独立一致性检查与净收益待验证。另见[复现命令](docs/onerec-round.md)和[按需回读原理](docs/host-kv.md#从一次复访理解用户级预取)。

**新实验**　专家允许全池预热。[首访复核、回读与重算对照、全池缩比实验](docs/full-prefill.md)提供只读复核命令和下一轮测量方法。缩比保持容量比例，吞吐与正式参考环境分开报告。

[第一阶段的请求分布对照](docs/grkv-round.md)保持原有入口。Host 对照使用稳定用户键，实际 HBM 由 22 GiB 的块池管理。

<details>
<summary>查看早期访问顺序对照图（不含当前 Host 卸载实验）</summary>

![第一轮基线与待确认事项](docs/kv-baseline.png)

</details>

[服务器首测与 SID 说明](docs/first-run.md)　[性能跟踪](docs/profiling.md)　[GitHub 与多窗口协作](docs/workflow.md)　[实验与人员分工](docs/team.md)　[模型精度与 GQA](docs/precision.md)　[参数文件](configs/reference.json)　[资源清单](configs/assets.lock.json)

## 后续阶段使用独立的 vLLM-GR 环境

适用环境为装好驱动的 Linux ARM64 昇腾 A2 宿主机，具备 Docker Buildx。进入仓库根目录。首次检出时执行以下命令。

```bash
git clone --branch bench https://github.com/xie1inrui/GR-kv.git
cd GR-kv
git rev-parse --short HEAD
```

首次用 `bash scripts/prepare.sh` 构建固定版镜像并准备 Qwen3-1.7B 和 Amazon 评分表。常用操作只有两个入口。

| 终端 | 命令 | 用途 |
| --- | --- | --- |
| A | `NPU_ID=0 bash scripts/start.sh` | 0 替换为分配到的物理卡号。启动本机容器内的 GR 服务 |
| B | `bash scripts/test.sh` | 等待就绪、检查 5 次请求和隔离，再进行 60 秒短测 |
| B | `bash scripts/test.sh full` | 短测通过后单独跑 30 分钟 |

测试使用 Amazon 复访顺序和合成 token 历史，原始 Qwen 的全词表 Beam 是系统实验，不能作为 Amazon 推荐质量结果。首轮详见[测试说明](docs/first-run.md)。真实设备运行情况待团队确认。

## 可选的 CPU 开发检查

需要 Python 3.9+。从仓库根目录运行。合成实验和单元测试不联网，无需模型权重。

```bash
python3 -m unittest discover -s tests -v
python3 -m scripts.rehearse
python3 -m grbench
```

再用 UCSD 的 [Video_Games 5-core](https://amazon-reviews-2023.github.io/data_processing/5core.html) 验证真实评论事件顺序。下载脚本依赖 curl，默认将数据放在 Git 忽略的 `assets/`。团队共用机器可设置 `GR_ROOT` 指向共享盘。每次输出选择一个新目录，避免覆盖已有实验。

```bash
python3 scripts/assets.py games
python3 -m grbench --scenario all --out runs/first-replay
```

`report.json` 保存参数、统计及轨迹校验值。三个 CSV 文件各含 63,000 行请求，以局部用户编号和计划到达时间表示，供后续压测使用。整个离线回放无需等待 30 分钟。没有调用模型，也没有测量设备时延。

## 三个阶段分别回答什么

| 阶段 | 输入与实现 | 可交付结果 |
| --- | --- | --- |
| 1　访问与调度 | 真实评论顺序、均匀和 Zipf 请求。`grbench/traces.py` 构建轨迹，`grbench/cache.py` 比较 LRU 与理论最优置换 | 访问分布、首访上限、固定用户数下的命中率和调度改进空间 |
| 2　模型与硬件 | 相同计划到达时间、相同用户历史、原始 Qwen3-1.7B，显式限制 KV 预算。当前用 `scripts/grkv_round.py` 对照 Host 开关，独立 vLLM-GR 环境用 `scripts/test.sh` | 本地前缀复用、实际块数、吞吐、排队、尾时延和搬运成本。完整历史到达时刻的驻留率仍需独立观测 |
| 3　推荐与压缩 | 约定的推荐权重、商品到 Semantic ID 映射、候选库与时间切分。固定未压缩基线再变更策略 | 在同一场景同时报告用户级 HBM 命中率、KV 实占压缩率、NDCG@100 损失及性能 |

## 已复现的 CPU 离线对照

表中每组都是从 30,000 人池生成或抽取 63,000 次请求。空缓存起步，首访计未命中，无预取，按用户整份等长、版本固定的 KV 处理。每次未命中后强制装入，最多驻留 200 人。随机种子 42。Belady 利用未来访问顺序，给出上述置换模型的最优结果，不能直接上线。

| 访问顺序 | 窗口活跃用户 | 仅由首访决定的命中率上限 | LRU | Belady |
| --- | ---: | ---: | ---: | ---: |
| 均匀随机 | 26,300 | 58.25% | 0.61% | 10.68% |
| Zipf，指数 1.2，合成对照 | 6,611 | 89.51% | 69.59% | 80.36% |
| Amazon Video_Games，按评论时间 | 14,693 | 76.68% | 34.80% | 49.86% |

**先核对业务访问分布和预取规则。** 这三组轨迹都无法仅靠置换达成 95% 以上的命中率。真实推荐业务可能有短会话密集请求、预加载或不同的统计分母，需独立验证。不要调整 Zipf 参数去凑目标值。

## 数据如何进入推荐实验

1. **小样本调试。** `python3 scripts/assets.py beauty` 获取 All_Beauty 5-core，用于验证读取与排序。它只有 253 位用户。
2. **访问回放。** Video_Games 共 94,762 位用户、25,612 件商品和 814,586 条评分。按用户编号排序后用种子 42 均匀无放回抽取 30,000 人，保留这批人的全部 257,866 条记录，再按时间戳及原文件行号排序，取最后 63,000 条。原始跨度约 1,566 天，重排为 35 次/秒只保留顺序。评分行为不能直接代表线上请求。
3. **容量测试。** 原数据用户交互数中位数为 6，最长 473。另用固定 1,000 token 的输入测试 KV 预算。历史事件数、SID 长度、输入 token 数分别记录，严禁把填充或重复拼接标成真实长历史。
4. **质量测试。** 保留 `user_id、parent_asin、timestamp、rating`，先定时间切分和正例标准。仅用训练期数据学习物品编码、推荐模型与热门度。冻结候选集和物品去重规则，保留验证集调参，测试集只做最终评价。若需商品语义，按 `parent_asin` 关联[官方元数据](https://amazon-reviews-2023.github.io/)，记录缺失覆盖率。当前仅下载评分表。
