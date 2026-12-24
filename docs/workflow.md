# GitHub 和多窗口分工

## 新窗口先读

每个窗口或工作树先核对 GitHub 的 `bench`，再读同一提交的文档和实际代码。以下命令只更新远端跟踪信息，不合并到工作区。

```bash
git status --short --branch
git fetch origin bench
git rev-parse HEAD origin/bench
git diff --stat HEAD origin/bench
```

1. **读目标与现状。** 先读[共享基线](project-context.md)和[参考规格](spec.md)。若提交不同，可用 `git show origin/bench:docs/project-context.md` 查远端版本，保留本地工作。网络不可用时注明依据的本地提交。
2. **对照代码。** 按任务读对应专题、配置和入口函数。以 Host 实验为例，连读[实验说明](host-kv.md)、[请求构造与调度](../scripts/grkv_round.py)和[缓存键与来源判定](../grbench/host_kv.py)。核对默认值、实际命令和观测字段。分支有差异时，可用 `git show origin/bench:scripts/grkv_round.py` 等查看远端实现。
3. **留下增量。** 在交接里写清本轮沿用的基线、改变的变量和已有证据。若目标、上游方案、接入状态或实机结论变化，同步更新共享基线，保留指向专题、上游版本和脱敏结果的链接。缺实机证据的改动仍标为待验证。

新克隆和独立工作树不会自动带上本机忽略的窗口指引。创建窗口时可直接用这句开场。

> 请先按 docs/workflow.md 核对 GitHub bench，读 docs/project-context.md、相关规格和实现，再说明本任务从哪组基线往前走。

## 稳定分支和开发分支

仓库默认分支为 `main`。首版只保留项目首页、忽略规则和团队协作模板。所有测试与开发先进入 `bench`，临时功能分支的 PR 以 `bench` 为目标。发布时固定已测试的提交号，通过 `bench → main` 的 PR 复核。不要把测试版直接推到主分支。

合入主分支前检查 CPU 测试、910B 单卡运行记录、模型与轨迹版本、性能结论和已知限制。建议为 main 设置至少一人复核和必需的 CPU 检查。

## 服务器检出与更新

公开仓库可通过 HTTPS 直接克隆。令牌不要写入仓库 URL、脚本或聊天。

```bash
# 首次在服务器上执行
git clone --branch bench https://github.com/xie1inrui/GR-kv.git
cd GR-kv
git branch --show-current
git rev-parse HEAD
```

后续更新时先停止正在使用该检出的服务，确认没有未提交的改动。首次检出才用 clone，已检出的仓库用 pull。

```bash
git status --short
git switch bench
git pull --ff-only origin bench
git rev-parse HEAD
```

将提交号记入实验记录。已有普通 vLLM-Ascend 容器 `grkv` 按[Host 配对实验](host-kv.md)执行，独立 vLLM-GR 环境按[服务器首测](first-run.md)准备镜像、模型和数据。正式运行期间不要在同一检出中更新代码。

## 同时开多个窗口

当前窗口负责接口、验收与汇总。每个窗口只负责一个 Issue，采用独立分支与独立工作目录。首次本地提交后可在 Codex 使用工作树，或从项目根目录运行以下示例。

```bash
git worktree add -b codex/survey-cache ../gr-survey bench
git worktree add -b codex/runtime-observe ../gr-runtime bench
git worktree add -b codex/sid-evaluation ../gr-sid bench
```

| 窗口 | 负责范围 | 交付内容 |
| --- | --- | --- |
| 调研 | `docs/research/` | 每篇工作列原文、开源实现、硬件、缓存单位、是否预知未来、基线和可复现实验，标注能否用于短 Decode |
| 推理与测试 | `scripts/`、`grbench/load.py`、`grbench/observe.py` | 启动、探测、缓存观测、性能采集。默认保留原始未优化对照 |
| 数据与推荐 | `grbench/traces.py`、SID 数据处理与评测 | 数据时间切分、码本训练、候选目录、推荐权重、有效 SID 比例和 NDCG@100 |
| 缓存与压缩 | `grbench/cache.py` 及新增算法模块 | 置换、预取、编码按单变量做消融，保留同输入和归一化容量 |
| 集成 | `configs/`、首页、测试协议、评审 | 冻结指标、合并接口变动、核验结果和决定下一轮实验 |

跨目录改接口先在 Issue 写清请求字段、单位及兼容性。共用 `configs/reference.json` 作为参考，试验性参数单独保存。每个工作树独立写 `runs/`，如共用公开模型目录只读挂载。同一张 NPU 同一时间只跑一组性能实验。

## 交接模板

```text
任务、负责人和依赖
分支与提交、改动文件
假设、对照组、唯一变化的变量
设备、镜像、模型与轨迹版本
复现命令、完成的检查及尚缺的实机证据
关键指标、失败情况、运行编号和下一步判断
```

服务器侧先审阅测试目录中的 `review.zip`，仅把允许共享的结果带回。集成窗口对照轨迹 SHA、APC、测量模式、窗口与成功数后再比较性能。
