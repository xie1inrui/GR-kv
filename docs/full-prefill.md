# 全池预热、Host 回读成本与吞吐

专家允许测试前对全部 30,000 人做 Prefill。先区分三个状态。历史算过，代表预热完成。历史仍保存在任一级，代表可能复用。用户请求到来时前缀已在设备上，才有机会直接命中 HBM。以下是服务器待执行方案，未实测。

## 先复核上一轮，不跑模型

如需补旧服务的输出一致性探针，在更新前执行 `docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py probe rec32a`。再回到终端 A 停掉自己的旧服务，保持容器运行。服务会检查脚本版本，更新后新测要另起服务名。

```bash
# 宿主机仓库根目录
git status -sb
git switch bench && git pull --ff-only origin bench
docker exec -w /workspace/GR-kv grkv python3 scripts/grkv_round.py capacity
docker exec -w /workspace/GR-kv grkv python3 scripts/grkv_round.py report rec32a --run run-amazon-a42dd421 --visits-only
```

`capacity` 只读主机可用内存和容器可见的 cgroup 限制，不分配 KV。数字不代表团队配额或可锁页上限。复核命令读取原始 `baseline/` 的计划、逐请求记录和摘要，并通过锁定的 Amazon 评分表还原顺序。数据、访问顺序、预热顺序、请求数量或零复用计数不符时拒绝归因。只打印聚合数，不改旧报告。

- `Sent visits` 按客户端实际发送时刻，把已发请求分成预热用户首访、未预热用户首访和窗口内复访。跳过客户端未发出的事件。
- `No prefix (all tiers)` 是上述各组里 HTTP 返回缓存 token 为零的成功请求数。复访时零复用可能来自淘汰、未及时就绪等，不能区分具体原因。
- `Any prefix (all tiers)` 在已发请求全部有成功观测时给出。HTTP 合计包含 Host，旧日志没有逐请求 HBM 来源，不能把它拆成每个用户的 HBM 和 Host 命中率。发送顺序也可能与调度顺序不同。

## 先在原容量下比较回读和重算

首测用 256 份不同历史制造置换压力。这里用合成历史依次预热 0 到 255 号，再按相同顺序各发一次。每次复访之间隔了 255 个不同用户。256 份七块前缀为 24.5 GiB，超过 22 GiB 设备池，能放入 32 GiB Host。目标是尽量让两组发生相同的设备缺失。实际执行路径须用计数验证。

```bash
# A 启动 Host 组，B 在服务就绪后执行
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve cycle32a --model onerec --block-size 128 --host-gib 32
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test cycle32a --case cycle --rate 4 --seconds 64 --output 3

# A 停掉上一组后启动设备组，B 在服务就绪后执行
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve cycle0a --model onerec --block-size 128 --host-gib 0
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test cycle0a --case cycle --rate 4 --seconds 64 --output 3
```

检查两组顺序、成功 256 次、零丢弃、队列很短，优先看 `Cycle` 是否分别显示 `HOST_RESTORE` 与 `RECOMPUTE`。前者要求所有可复用块来自 Host 且 H2D 为正，后者要求所有可复用块重算。出现 `UNCONFIRMED` 时不要当作纯路径。比较 E2E P50/P95、调度后首 token 时间、排队和传输，重复几轮交替执行。该差值包含连接器和调度成本。不要用累计 DMA 直接扣减 E2E，也不要将合成轮转的命中率当作 Amazon 的结果。

## 缩比全池预热

沿用每人 1,000 token、BF16、每块 128 token 的设定。实机每人可复用 7 块，共 98 MiB。未满的 104 token 每次仍需计算。实际池另需对齐和管理开销。

| 比例 | 候选人数 | 设备池 | 逻辑 LRU 人数 | Host 完整前缀净载荷 | 1,000 token 裸 KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30,000 | 22 GiB | 200 | 2,871.09 GiB | 3,204.35 GiB |
| 1/5 | 6,000 | 4.4 GiB | 40 | 574.22 GiB | 640.87 GiB |
| 1/10 | 3,000 | 2.2 GiB | 20 | 287.11 GiB | 320.43 GiB |

先确认团队允许使用相应的 Host 配额和独占 NPU。下面示例为 1/10 组，Host 设置为 320 GiB，按七块前缀留出约 33 GiB 余量。启动前还有额外 8 GiB 可用内存预检。若配额不足，先只跑前面的 32 GiB 对照。

```bash
# A
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve scaled10a --model onerec --block-size 128 --host-gib 320 --scale-divisor 10
# B
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test scaled10a --case amazon --prefill-all --rate 5 --seconds 120 --output 3
```

服务端按比例调整设备 KV 字节数，客户端自动使用同一缩放倍数。原参考配置不变。先选定原始 30,000 人与时间边界，再保留随机抽样顺序的前 3,000 人，过滤其他用户事件。只用窗口前商品编码。窗口前无交互的人也会有固定合成输入，先预热这部分，再按历史最后访问时间从早到晚预热其余人。不按未来访问热度挑选。每次 test 都重新分配缓存盐并预热。

`Full prefill` 说明每个人都完成过请求。检查预热 D2H 是否接近 294,000 MiB，然后核对主测是否零丢弃、来源对账、`recomputed=0`、`No prefix` 为零。通过后只能说本次已测请求没有完整块缺失。不能证明所有未访问者始终驻留。即便 HBM 和 Host 合计覆盖全部完整块，仍有 10.4% 输入 token 需计算。若仍有缺块，先查写入、容量、版本、缓存盐和重复请求的时序。

## 再验证吞吐

使用原规模 22 GiB、256 人预热、Host 32 GiB，另起两轮服务分别设置 `--max-seqs 8` 和 `--max-seqs 16`。两轮按同一顺序把发包率逐级提高。命令示例中的服务名必须与当前终端 A 匹配。

```bash
# A，第二轮换为 perf16 和 --max-seqs 16
docker exec -it -w /workspace/GR-kv grkv python3 scripts/grkv_round.py serve perf8 --model onerec --block-size 128 --host-gib 32 --max-seqs 8
# B，第二轮将 perf8 换为 perf16
for rate in 15 20 25 30 35; do
  docker exec -w /workspace/GR-kv grkv python3 scripts/grkv_round.py test perf8 --case amazon --prefill-users 256 --rate "$rate" --seconds 120 --output 3 || break
done
```

只比较同一速率下相同计划的两组。检查未发送数、窗口成功吞吐、100 ms 内吞吐、积压、排空、P99 和抢占。达到发包率仍需检查 100 ms。发生丢弃时不能把两组实际命中率直接归因于调度参数。缩比改变了复访间隔和在途请求占池比例，其性能不能外推正式结果。
