# 一张 RTX 5070 上如何验证 Strata 双进程切层

测试日期：2026-11-27。目标是验证**两个进程接力计算同一条序列**，并测出缓存和显存分配的代价。不是让两个进程各自回答一个问题，也不是模拟两张卡的总算力。全程只用本机物理 GPU 0，没有连接 3060，没有 TCP，没有启动 HTTP 服务。

## 1. 固定硬件、引擎和权重

| 项目 | 本机实测使用的值 |
| --- | --- |
| 运行环境 | Windows x64，PowerShell 工作目录 `D:\Strata-Tunnel`；Ryzen 5 9600X，RTX 5070 12 GB，NVIDIA 驱动 `621.40` |
| 引擎 | 正确性参考用 Strata 正式版 CUDA 引擎 `0.1.69`。双进程用 `v0.2.22` 源码，提交 `b28ca95e3e6847f2d5e317994f253b66716deeaa`，加本地 SHM 补丁。速度对照的各处理组使用同一实验二进制，不拿不同引擎的加载时间相比 |
| 构建 | MSVC x64、CMake/Ninja、Release、本地 CUDA 13.0.1、`CMAKE_CUDA_ARCHITECTURES=120-real`；生成到 `artifacts`，不覆盖已安装的引擎 |
| 模型 | `Qwen3.8-Flash-Next-UD-IQ3_XXS-v31`，修订 `d96201194f103c906994f283f504209dc8d2a10c`；四个 GGUF 分片合计约 83.63 GB，**这是文件体积，不是显存占用** |
| 载入入口 | 模型根目录 `D:\Models\Qwen3.8-Flash-Next-UD-IQ3_XXS-v31`；`--pack` 指向 `pack`，`--native` 指向 `gguf` 中第 1 个分片，`--ple-gguf` 指向第 4 个分片，`--expert-profile` 使用现有专家热度表 |
| 运行前检查 | 参考脚本检查引擎版本、模型名、分片数量与收据中的文件长度，不会每次重算 83.63 GB 的哈希。大缓存参考要求至少 40 GiB 空闲系统内存，双进程脚本要求至少 28 GiB |

引擎和预设的实际绝对路径、引擎 SHA-256、模型修订、完整参数和环境变量见[未切层参考报告](artifacts/qwen-iq3-parity/20261127-061619-274/parity.json)。实验版二进制有自己的 SHA-256，例如[最终配置的一次运行](artifacts/qwen-shm-relay/20261127-083605-238/relay.json)。如果本地源码后来改过，应按报告中的哈希区分新构建和历史实测。

## 2. 先取得不依赖 SHM 的标准答案

1. 让正式引擎只看到 `CUDA_VISIBLE_DEVICES=0`，启动一个不切层的进程，按正常顺序跑完 48 层。通过标准输入传原始 token ID，不经过聊天模板、分词器或 HTTP。短输入是 `1, 2, 3, 4, 5,` 对应的 14 个固定 ID。
2. 等引擎输出 `READY` 后发送下面这条请求。从标准输出读取每一行 `T <id>`，一直到 `DONE`。要求产生 32 个 token、结束原因是长度上限，且草稿提议数和接受数都是零。保存这 32 个 ID，然后退出进程。
3. 再启动一个正式引擎进程，**仅增加** `--layer-split 24 --split-device 0`，发送完全相同的请求。`24` 是后段首层，`0` 是后段也用第 0 张 GPU。日志必须确认 `0-23 (CUDA0), 24-47 (CUDA0)`，输出必须与上一步逐 ID 相同。这一步**仍然只同时运行一个引擎进程**，验证切层本身，不验证 SHM。

```text
GEN 32 temperature=0 seed=42 ckpt=0 16,11,220,17,11,220,18,11,220,19,11,220,20,11
```

## 3. 同时启动两个真实引擎

启动顺序是 **bridge → tail 就绪 → head 就绪 → 向 head 发请求**。三个都是独立的 Windows 进程，只有后两个做模型计算。两个 worker 都继承 `CUDA_VISIBLE_DEVICES=0`，并打开同一份模型，分别持有自己的会话和缓存。

| 进程 | 如何设置 | 一个位置上实际做什么 |
| --- | --- | --- |
| bridge | `strata_bridge.exe local <run-id>`；每轮新建 32 位十六进制会话标识和四个本机命名映射 | 从 head TX 转发到 tail RX，从 tail TX 转发到 head RX。只校验和搬运帧，不选专家或下一个 token |
| head | `STRATA_TUNNEL_ROLE=head`，`STRATA_TUNNEL_CUT=24` | 处理第 0–23 层，提交这些层的状态，把中间激活、位置和输入 token 信息写入自己的 TX；从 RX 取回尾段选出的 ID |
| tail | `STRATA_TUNNEL_ROLE=tail`，相同的切点和 `STRATA_TUNNEL_RUN` | 读到激活后计算第 24–47 层和输出头，提交本段状态，回传一个 4 字节 token ID。桥上不传全量 logits、KV 或专家权重 |

SHM 双进程**不使用** `--layer-split 24 --split-device 0` 把两个进程连起来；每个 worker 的层范围由自己的角色和切点决定。控制器只向 head 发送 `GEN 32 temperature=0 <同一串ID>`，预期输出留在控制器做比较。当前实现一次运行只处理一个贪婪请求；提示词也逐位置经过两段，不重叠执行两个阶段。

实际每行激活是 `(4 × 2560 + 2560 + 4) × 4 = 51,216` 字节的 FP32 数据，不是 8 KiB 的模拟包。最后一个输入产生第一个输出，所以 14 输入、32 输出需要 **14 + 32 − 1 = 45 次交接**。例如上述最终配置报告中，head PID `8396`、tail PID `23888`、bridge PID `15044`；bridge 记录 `BRIDGED 45 2304720`。2,304,720 字节只计正向激活，不含头部、反向 ID 和结束帧。

## 4. 参数怎么设

下表是**每个引擎进程**的值。单进程不切层和同进程切层使用相同的大缓存参考参数；实验版另跑过采用 worker 小缓存的单进程作为速度对照。

| 参数 | 大缓存单进程参考 | 初始双进程，每进程 | 最终双进程，每进程 |
| --- | ---: | ---: | ---: |
| `--resident-budget-gib`，主存专家缓存预算 | 32 GiB | 10 GiB | 10 GiB |
| `--expert-cache`，显存专家缓存预算 | 1500 | 128 | 640 |
| `--pool-workers`，CPU 专家线程池参数 | 6 | 2 | 2 |
| `--prefill`，请求的预填充块上限 | 256 | 64 | 64；SHM 实际仍逐行，不是每次交接 64 个 token |
| PowerShell `-CacheScope` | 不适用 | `global` | `stage`：保留热度排序，只让本段层的专家参与显存和主存预填 |
| PowerShell `-MemoryScope` | 不适用 | `full` | `stage`：按本段分配块投影和 QSA/KV、GDN 状态；共用张量和固定工作区仍有开销 |

`640` 是按最大专家块折算的字节预算，不等于恰好存 640 个专家，也不是 640 MiB。一个实际 `stage/640` 样本中，head/tail 在 GPU 分别存了 **861/803** 个本段专家，主存分别存了 **5,480/5,046** 个，四项外段计数都是零。每个 worker 分配 **6 个 QSA 层、18 个 GDN 层**，总计 24 层。较小的 10 GiB、128 和两条 CPU 线程是为让两个进程同驻一张卡而选的起始配置，不是该卡单进程的最快配置。

| 所有方案共同固定的部分 | 实际设置及原因 |
| --- | --- |
| 生成 | 纯文本、一个请求、`temperature=0`、固定生成 32 个 ID。正式引擎参考请求还带 `seed=42 ckpt=0`；SHM 使用自己的贪婪协议，不把这两个键传给 worker |
| 上下文和 KV | `--max-context 1024 --kv k8v4 --kv-resident 1024`；不要把 KV 格式和层间传输的 FP32 格式混为一谈 |
| 禁用草稿 | `--spec 2 --suffix-draft 0 --lookup-max-t 0 --lookup-chain 0`，不加载 MTP 或 DFlash2。原生 IQ 包拒绝 `--spec 1`；`2` 是允许的验证窗口，不表示实际有草稿。单纯去掉 MTP 仍可能触发后缀预测 |
| 缓存和调度 | `--resident-experts --no-prefill-borrow --adapt-every 0 --adapt-swaps 0 --pcie-frac 0 --conversation-cache-mib 0`，固定专家缓存和调度策略；`--vram-reserve-mib 224 --ple-io direct --stats` |
| 进程环境 | `CUDA_VISIBLE_DEVICES=0`、`STRATA_ADAPT_FETCH=0`、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_ROUTE_PRIOR=0`、`STRATA_ROUTE_TAIL_SKIP=0`、`STRATA_RESIDENT_PIN=1`、`STRATA_RESIDENT_HEADROOM_GIB=5`、`STRATA_UNBUFFERED_LOAD=1`、`STRATA_VRAM_FREE=device`、`STRATA_ARENA_RAM_FALLBACK=0` |

双进程的 `-CacheScope`、`-MemoryScope` 和 `-ExpertCacheSlots` 是**实验启动脚本**的参数，不是正式版 Strata CLI 的同名参数。无参数启动仍是 `global/full/128`，不是最快的 `stage/stage/640`。

## 5. 怎么计时、怎么验收

- **启动耗时**：开始创建进程到全部 `READY`，单独保存为 `load_to_ready_s`。**首 token 延迟（TTFT）**：所有进程就绪之后，从写入请求前到收到第一行 `T <id>`。它包括读提示和生成第一个 token，不含加载权重。
- **解码速度**：PowerShell 用同一单调时钟记录 32 行输出到达时刻。用 **31 除以第 32 个与第 1 个 token 的时间差（秒）**；每 token 毫秒数是这个时间差（毫秒）除以 31。不把启动、TTFT、退出计入，也不是用 `32 / 请求总秒数`。
- **显存和 I/O**：`ready_added_mib` 是两进程就绪后整卡 `memory.used` 减启动前读数，单位 MiB，不是峰值。文件 MB/token 是两段引擎在首 token 之后 31 步读的专家文件字节之和，除以 31 和一百万，不是整机 SSD 吞吐。GPU/RAM 的本段与外段专家数分别查实际驻留表，不用名义预算推算。
- **轮数和公平性**：每个配置重启进程测三次。缓存 A/B 的顺序是旧/新、新/旧、旧/新；三组对照逐轮轮换首组。每项取三轮中位数。每个实验内固定二进制、模型、输入和切点；不同实验开发阶段的绝对值不当作只改变一个参数的 A/B。
- **先验正确，再报性能**：两个 worker 必须有不同 PID，专家回调必须覆盖各自 24 层；bridge 与两端的步数和字节数必须一致；`stage` 缓存模式不得出现外段专家；32 个 ID 全部匹配独立未切层参考。仅有输出文本相似或进程成功退出不算通过。

## 6. 实际测得什么

以下都是 14 入、32 出的短提示三轮中位数；表内各段是分别做的实验。括号内是单进程主存预算或每个 worker 的显存缓存参数。

| 实验 | 配置 | 解码 tok/s | TTFT 秒 | 就绪新增显存 MiB |
| --- | --- | ---: | ---: | ---: |
| [起始速度对照](artifacts/qwen-speed/20261127-074716-761/speed.json) | 大缓存单进程（32 GiB） / 小缓存单进程（10 GiB） / 初始双进程 | 18.78 / 4.53 / 4.80 | 0.63 / 2.50 / 3.18 | 未采样 |
| [只改专家归属](artifacts/qwen-cache-ab/20261127-081902-393/speed.json) | 全模型排名（128） / 分段排名（128） | 4.83 / 7.40 | 3.18 / 1.76 | 未采样 |
| [只改分配，再加缓存](artifacts/qwen-memory-ab/20261127-083517-036/speed.json) | 分段排名，完整分配（128） | 7.46 | 1.81 | 10,277 |
| 同上 | 分段排名，按层分配（128） | 7.42 | 1.80 | 6,574 |
| 同上 | 分段排名，按层分配（640） | **9.15** | **1.54** | **9,169** |

第一项优化不增加预算，文件读取从 708.7 降到 368.7 MB/token。第二项里，固定 128 只裁剪分配，速度基本没变，却腾出 3,703 MiB；把部分空间给本段热点专家后，文件读取降到 256.9 MB/token。这解释了为何不能把 18.78 与 4.80 之差叫作“纯 SHM 开销”：专家预算、CPU 线程、提示处理方式也变了。两个进程共享同一张 GPU 和同一台主机的 RAM/SSD，不能由此推断双机的网络损耗或速度。

另外做过一个[较长提示的独立验收](artifacts/qwen-shm-relay/20261127-085941-145/relay.json)：把 `1` 至 `80` 的数字、空格和逗号组成 **310 个输入 ID**，正式版先生成[新参考](artifacts/qwen-iq3-long-parity/20261127-082315-262/parity.json)，其预填充实际使用 256-token 块。最终 worker 配置逐行完成 **341 次交接**，同样 **32/32 一致**；单次 TTFT **43.87 秒**、解码 **6.31 tok/s**。不是三轮中位数，也不是聊天质量、32K 上下文或批量预填充基准。

## 7. 在这台机器上复跑

下面命令用于**将来实际运行**，会占用 5070，不要与其他 GPU 作业同时运行。假定已有本地权重、预设以及固定版本源码。仅阅读历史结果无需构建或推理。

```powershell
Set-Location 'D:\Strata-Tunnel'
# 首次构建实验版；已有对应二进制时可跳过，不替换日常安装。
.\build-shm-engine.cmd
if ($LASTEXITCODE -ne 0) { throw 'Strata build failed' }

# 先用正式引擎做单进程不切层和单进程同卡切层，得到本次短提示参考。
$ref = .\run-qwen-split-parity.ps1 -PassThru
# 只跑一次推荐的真实双进程配置，并核对 32 个输出。
.\run-qwen-shm-relay.ps1 -ReferencePath $ref -CacheScope stage -MemoryScope stage -ExpertCacheSlots 640
```

三套测速可独立运行，不用为了复跑一个结果而跑全套：

```powershell
.\measure-qwen-speed.ps1 -ReferencePath $ref
.\measure-qwen-speed.ps1 -ReferencePath $ref -CompareCacheScopes
.\measure-qwen-speed.ps1 -ReferencePath $ref -CompareMemoryScopes
```

较长输入另建参考，避免拿短提示的答案比对：

```powershell
$longRef = .\run-qwen-split-parity.ps1 -LongPrompt -PassThru
.\run-qwen-shm-relay.ps1 -ReferencePath $longRef -CacheScope stage -MemoryScope stage -ExpertCacheSlots 640
```

每次运行写入新时间戳目录。参考报告看 `request`、`common_args`、`arms.unsplit.tokens`；双进程报告看 `worker_args`、`pids`、`summaries`、`expert_cache`、`stage_allocations`、`tokens`、`first_mismatch`、`timing`；三轮汇总看 `summary`，每一轮的 `file` 指回各自原始记录。
