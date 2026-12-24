# grkv 单卡短测与可复制摘要

使用已挂载项目的普通 vLLM-Ascend 容器 `grkv`。模型为原版 Qwen3-1.7B。桌面端准备脚本，服务器操作员负责测试。先看清第一轮的范围。

本页描述未指定 `--host-gib` 的原始行为。评估 Host 卸载请使用[配对基线](host-kv.md)，其中 200 人 LRU 仅作对照，用户在离开 LRU 后仍保留相同的缓存盐。

![当前基线与待确认条件](kv-baseline.png)

## 第一轮只改用户访问顺序

把每份完整历史当作一个对象。在请求到达前已缓存 200 位用户、每次从 30,000 人中独立等概率抽取且没有提前通知时，下一位恰好在缓存中的概率为 200 / 30,000，约 0.67%。缓存未填满时更低。此时只依赖过去做置换无法提高这个期望。若访问集中在少量用户身上，同样的 200 个位置可以覆盖更多请求。

先以均匀随机建立参照，再只换成 Amazon 复访顺序。两组都保持固定 1,000 token 合成历史、普通生成 3 token、单卡 22 GiB、200 个逻辑键、35 次/秒、60 秒。每组有独立的缓存命名空间，均不预先装入被测用户。不要把用户池大小等同于窗口中实际到访人数。

先向专家确认请求按什么分布和顺序到达，再确认命中按请求到达时完整用户 KV、可复用页、token 或字节中的哪一种来计，以及首访和预取是否计入。随后逐项加入确认需要的 Host KV、独立 Embedding Cache、SID 和 Beam 实验。

## 在服务器上执行

在宿主机的仓库根目录更新 `bench`，确认容器已挂载新版脚本、Qwen3-1.7B 和 Video_Games。只使用分配给你的卡。确保 `grkv` 已启动，原终端如果还有自己的 8000 端口旧服务，先停掉旧服务。不要同时拉起两份模型。

```bash
git switch bench
git pull --ff-only origin bench

# 终端 A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve g01
```

看到服务就绪后，在另一终端依次执行。第一组若出现服务错误、丢弃或持续积压，先看摘要，必要时降低两组速率后再对照。

```bash
# A 组，独立均匀抽取
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test g01 --case uniform

# B 组，Amazon 访问顺序，另采 5 秒 Profiling
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test g01 --case amazon --synthetic-history --profile
```

比较两组的 `logical_opportunity`、`any_cached`、`cached_tokens_all_tiers`、冷热时延与成功吞吐。前者是计划访问中逻辑上可能复用的比例，后两者来自引擎上报，均不能替代完整 HBM 驻留率。复制每组 `GRKV FEEDBACK BEGIN` 至 `GRKV FEEDBACK END` 之间的摘要即可。完整日志保留在 `runs/grkv-round/g01/`。每次测试创建独立子目录，摘要文件是 `run-*/feedback.txt`。重启服务请改用新名字，例如 `g02`。两个终端的名字始终保持一致。

## 单独运行及后续导出

- 仅测性能，省去 `--profile`。若镜像不接受 Profiler 参数，启动时另加 `--without-profiler`。
- Eager 对照由启动端增加 `--eager`。关闭前缀缓存对照由启动端增加 `--no-apc`。默认不强制 Eager。日志捕获线索不代表每个请求都发生图回放。
- 复核瓶颈时在同一个服务上逐次运行 `test g01 --case hot --rate 5 --seconds 30`、`test g01 --case cold --rate 5 --seconds 30`，再决定是否升压。`--case mix` 每 20 次安排 19 次热请求和 1 次新请求，属于人工负载。
- 请求失败或超时会保留统计并跳过采集。若只有客户端并发已满且存在成功响应，仍按要求尝试独立采集。首次启动或采集报错时先保留关键异常，不连续重复压测。

已生成的报告可以重印，无需重新推理。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py report g01
```

若采集成功但暂未生成算子 CSV，等待文件落盘后，使用容器内 torch-npu 离线解析，再打印摘要。只对本次采集产生的新目录使用，先确认磁盘有足够空间。可加 `--run run-amazon-xxxx` 选择同一服务下指定的子目录。

```bash
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py report g01 --analyse
```

## 口径

1. 先用固定合成输入做 1、3、16 token 的首访与复访，每种 8 对。随后独立执行主测，不把这批诊断请求、预热或 Profiling 时间计入主测。
2. 默认从 Video_Games 用种子 42 抽取 30,000 名候选用户，在最后 63,000 条排序事件中取前 2,100 条。窗口前的商品历史冻结，三段编号只代表商品身份，无语义训练。历史左侧以用户固定的合成 token 补到 1,000。没有窗口前历史的用户仅使用合成 token。摘要给出有历史的人数和真实商品编码贡献的 token 比例。
3. 若已有匹配 Qwen tokenizer 的真实映射，可加 `--sid-map /workspace/GR-kv/your-map.json`，JSON 对象的键为 parent_asin，值为三个合法整数 token ID。未覆盖所用商品会报错。`--synthetic-history` 则只保留 Amazon 访问顺序。当前为普通贪心生成 3 token，不包含约束 Beam，也不评价推荐精度。
4. 200 个逻辑复用键按计划到达顺序使用 LRU。驱逐后更换盐，旧物理页仍可能存在。若客户端有丢弃，逻辑机会率仍按原计划统计。`any_cached` 按有任意前缀复用的成功请求数计算，`cached_tokens_all_tiers` 按复用 token 数占成功请求总输入 token 数计算。完整用户到达时的 HBM 驻留率留空。
5. 主测按 35 请求/秒持续 60 秒。`success` 吞吐只计窗口内完成，`within_100ms` 还要求本次客户端耗时不超过 100 ms。E2E 分位包含窗口后才完成的成功请求，超时与其他失败单列。窗口边界可能令恰好 35 次/秒发包的完成率略低于 35，需结合排空、积压与首尾两段时延判断。
6. `Engine` 统计使用引擎 /metrics 的前后增量或约每秒采样的峰值，可能遗漏瞬时峰值。服务应没有其他客户端。`NA` 表示缺失或不适用。请求统计、Prometheus 统计和用户目录统计各自口径不同。
7. `--profile` 使用单独的新命名空间重放同一序列前 5 秒，随后排空并调用停止采集接口。输出显示是否找到新文件，以及一个设备导出的累计耗时前五项。算子时间可能互相重叠，不能当作 E2E 各阶段占比。没有真实 Host KV 换入时，不能把任意 H2D 复制当成 KV 预取收益。
