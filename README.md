# GR-kv

Memory Management and KV Cache Compression for Generative Recommendation

研究生成式推荐推理中的用户历史 KV 缓存、分层存储、预取调度与压缩，评估复用率、端到端时延和推荐质量。

## 分支约定

- `main` 保存通过复核的稳定版本。首次初始化只包含项目说明、忽略规则和协作模板。
- [`bench` 测试分支](https://github.com/xie1inrui/GR-kv/tree/bench)存放实验代码和服务器运行指南。先在 `bench` 上完成单卡验证，稳定后通过 Pull Request 合入 `main`。
- 并行开发从 `bench` 创建独立任务分支，完成后先向 `bench` 发起 Pull Request。

首次上机请先看 [服务器首测指南](https://github.com/xie1inrui/GR-kv/blob/bench/docs/first-run.md)。从服务器检出测试分支后，记录提交号、工作负载版本和容器镜像标识。

```bash
git clone --branch bench https://github.com/xie1inrui/GR-kv.git
cd GR-kv
git rev-parse --short HEAD
```

模型权重、原始数据、密钥及完整运行日志单独存放。代码仓库保留获取脚本、配置和可共享的结果摘要。
