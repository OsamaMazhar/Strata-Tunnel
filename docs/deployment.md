# 双机部署指南 / Dual-host deployment

Strata-Tunnel 把一个 Strata MoE 模型按配置的 `cut` 切层分给两台 **CUDA 13+** 机器（以 RTX 5070 + RTX 3060 实测 31/17 为参考基线，任意不同显存/内存的双卡均可通过 `tunnel-doctor.py` 自动算参并配置切层）。两端各自持有本段的 KV 和专家，跨机 TCP 桥接传递层间激活和验证所需的数据。只在主机执行 `run-tunnel.cmd`，它会经 SSH/SFTP 部署并启动从机、等待两端就绪。

Run `python tunnel-doctor.py` first to verify SSH/SFTP, bridge TCP reachability,
CUDA 13+ runtime DLLs, and live free VRAM/RAM on both hosts, and to generate a
decoupled `tunnel.json` with recommended `cut`, `head_experts`, `tail_experts`,
and RAM budgets. Then run the [CMD quickstart](../README.md#windows-cmd-快速开始)
on the head. The resident path currently targets Windows x64 + NVIDIA CUDA 13+
on both hosts, while the config schema and SSH transport also carry `platform:
"linux"` and `backend: "basalt"` fields for upcoming Linux/Basalt workers.
Clients send requests to a single OpenAI-compatible endpoint on the head.

## 两端准备

| 条件 | 主机（Head） | 从机（Tail） |
| --- | --- | --- |
| 系统和运行时 | Windows x64（或预留 Linux）、支持 **CUDA 13+** 的 NVIDIA 驱动和 cuBLAS DLL、Python 3.11+、OpenSSH Client。构建还需要 Git、VS 2022 C++ Build Tools、CMake、Ninja 和 CUDA 13+ Toolkit。 | Windows x64（或预留 Linux）、支持 **CUDA 13+** 的 NVIDIA 驱动和 cuBLAS DLL、OpenSSH Server（含 SFTP）。SSH 登录账户的 `PATH` 要能找到 `python.exe`（3.11+）和 Windows PowerShell。 |
| 实测参考硬件 | RTX 5070 12 GiB 显存、64 GiB 系统 RAM（SM120）。任意 CUDA 13+ 卡可用 `build-shm-engine.cmd sm<NN>` 构建对应引擎。 | RTX 3060 12 GiB 显存、32 GiB 系统 RAM（`build-shm-engine.cmd sm86`）。其他卡按 `tunnel-doctor.py` 提示的 `sm<NN>` 重编。 |
| 本机模型 | 同一固定版本的 GGUF 分片、原生 pack 和本机校验回执（可选独立 Engram/PLE）。 | 同样的模型版本和资产，路径可与主机不同。SSH 账户必须能读模型和 CUDA 13 DLL，并能写 `tail.remote_dir`（默认 `C:\Strata-Tunnel`）。 |
| 可选资产 | 图文需要兼容的 `strata-vision.exe`、BF16 mmproj 和同版 tokenizer GGUF。DFlash2 需要匹配的 selector pack 和词表。 | 视觉和草稿资产留在主机，从机会完成本段目标模型计算。 |

每台机器至少为四个 GGUF 和 Engram 留约 **166 GB（154 GiB）** 本地磁盘空间，另留 pack、临时文件和可选资产的空间。用 `prepare-tunnel-assets.py --role head` 或 `--role tail` 生成对应机器的回执。模型会在启动时从各自磁盘加载。全驻留检查通过后，目标专家由本机 VRAM/RAM 服务，Engram 可按需读取。启动前为两端内存和显存留足余量。 [构建、下载与准备命令](../README.md#构建和准备文件)

## 网络与端口

| 用途 | 方向 | 默认或示例端口 | 部署条件 |
| --- | --- | --- | --- |
| SSH / SFTP | 主机 → 从机 | TCP `22` | 必需。用于连接、同步 worker 文件、启动从机和收集日志。 |
| 层间桥接 | 主机 → 从机 | TCP `55009` | 必需。按 `bridge_port` 配置，从机防火墙放行主机的桥接网卡地址。 |
| 推理 API | 主机本机 | TCP `8080` | `run-tunnel.cmd` 监听 `127.0.0.1`，端口用 `--port` 改，API base URL 以 `/v1` 结尾。 |
| 内网 API 转发 | OMP 或 Agent → 主机 | TCP `8081` | 远端客户端才需要。单独把主机内网 IP 上的端口转发到本机推理 API，防火墙放行客户端 IP。 |
| 监控 HTTP | 浏览器 → 主机 | TCP `8765` | 可选。`monitor.py` 默认监听回环。访问内网监控需要 `--bind`、`--allow-client` 和防火墙规则。 |
| 监控采集 | 主机 → 从机 | TCP `22` 或从机监控端口 | 用 `--ssh-connection` 可复用 SSH。若在从机另起 HTTP 监控并用 `--peer` 聚合，才需要额外放行从机的监控端口。 |

- **SSH/SFTP**。去从机安装 OpenSSH Server 并启动 `sshd`，启用公钥登录和 SFTP 子系统。主机保管私钥。把验证过的从机 ED25519 主机公钥写入 `known_hosts`，再填写 [连接配置样例](../examples/connection.example.json) 的 `host`、`user`、`identityFile` 和 `knownHostsFile`。启动要求 SSH 和 SFTP 都能非交互完成。 [安装 OpenSSH Server](https://learn.microsoft.com/windows-server/administration/openssh/openssh_install_firstuse) · [配置 Windows 公钥登录](https://learn.microsoft.com/windows-server/administration/openssh/openssh_keymanagement)
- **SMB**。只在需要手动分发大模型时选用，可以改用独立下载或移动硬盘。运行不要求共享盘、映射盘符或 TCP 445。SHM 是每台机器内部引擎和桥接进程使用的共享内存。
- **Agent / OMP / MCP**。普通双机启动不需要额外的计算 Agent、任务队列或 MCP 服务。OMP、自动化 Agent 等在需要推理时调用主机的同一个 API。MCP 工具可以继续在客户端侧运行，工具结果由客户端随会话发回 API。

主机通过 SFTP 同步从机引擎、桥接程序、阶段脚本、专家配置和启动清单到 `C:\Strata-Tunnel\resident\`，已有同哈希文件时复用。从机运行日志在 `C:\Strata-Tunnel\resident-runs\`。模型文件需要提前在各自机器准备好。

## 局域网和网线直连

两端可挂到同一个交换机，也可用专用网线直连。例子给主机直连网口设 `10.77.0.1/30`，从机设 `10.77.0.2/30`，专用网口不填默认网关。在 `.local\tunnel.json` 根对象加入 `"bridge_ip": "10.77.0.2"`，从机的桥接端口放行 `10.77.0.1`。`.local\connection.json` 的 `host` 可以用同一条直连地址，也可以继续使用从机的管理网地址。走不同网卡时，两条路径分别配置路由和防火墙。两块 2.5 GbE 网卡用原有 TCP 桥接即可。

在主机先用 PowerShell 检查端口和 SSH。先从样例建立并填写 `.local\connection.json`。

```powershell
$c = Get-Content .local\connection.json -Raw | ConvertFrom-Json
Test-NetConnection $c.host -Port 22
$target = "$($c.user)@$($c.host)"
$opts = @('-i', $c.identityFile, '-o', "UserKnownHostsFile=$($c.knownHostsFile)",
          '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlgorithms=ssh-ed25519',
          '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes')
ssh @opts $target 'where.exe python.exe'
'pwd' | sftp @opts -b - $target
```

从机端口 `55009` 由程序启动时短暂监听并接受主机会话。用启动日志中的 `Resident workers ready` 和 `/v1/models` 验证桥接成功。

## LAN client access

双机 API 启动后，主机本地先请求 `http://127.0.0.1:8080/v1/models`。第三台机器可以用现有反向代理，或通过 Windows TCP 转发访问。下面假设主机管理网 IP 是 `192.168.50.10`，OMP 或 Agent 在 `192.168.50.30`。在主机的管理员 PowerShell 中替换地址并执行，API 仍使用默认端口 `8080`。

```powershell
netsh interface portproxy add v4tov4 listenaddress=192.168.50.10 listenport=8081 connectaddress=127.0.0.1 connectport=8080
New-NetFirewallRule -DisplayName 'Strata-Tunnel API' -Direction Inbound -Action Allow -Protocol TCP -LocalAddress 192.168.50.10 -LocalPort 8081 -RemoteAddress 192.168.50.30
```

在 OMP 或 Agent 中选 OpenAI-compatible provider，把 Base URL 设为 `http://192.168.50.10:8081/v1`，模型 ID 以 `/v1/models` 返回值为准。这个示例靠私网和防火墙限制来源，转发自身不加认证。使用 HTTP 反向代理时需透传 SSE 流式响应，避免缓冲直到生成结束。 [Windows TCP 转发命令](https://learn.microsoft.com/windows-server/networking/technologies/netsh/netsh-interface-portproxy)

```bat
curl.exe http://192.168.50.10:8081/v1/models
```

在客户端用 PowerShell 发一条流式测试请求，确认能逐段看到 `data:` 事件。

```powershell
$api = 'http://192.168.50.10:8081/v1'
$model = (Invoke-RestMethod "$api/models").data[0].id
@{ model = $model; messages = @(@{ role = 'user'; content = 'Reply with OK.' });
   max_tokens = 16; stream = $true } | ConvertTo-Json -Depth 5 -Compress |
    curl.exe -N -H 'Content-Type: application/json' --data-binary '@-' "$api/chat/completions"
```

监控另开一个终端，在主机运行以下命令。如果需要从管理机访问，在主机防火墙将 TCP `8765` 放行给该管理机 IP，然后打开 `http://192.168.50.10:8765/`。`/api/cluster` 返回同一份双机状态的 JSON。

```bat
python monitor.py --name "RTX 5070" --bind 192.168.50.10 --port 8765 --allow-client 192.168.50.30 --ssh-connection .local\connection.json
```

## 验证和升级

1. 第一次先用 `--no-vision --drafting off` 启动，两端就绪后先验证本机，再验证第三台机器的 `/v1/models` 和流式对话。模型保持常驻，后续对话继续请求同一个 API。
2. 检查监控里的两端显存、RAM、`Expert file reads`、`Prefill` 和 `Cached prefix`。短请求跑通后，再用真实长度和同一会话的追加请求检查续算。开启图片时用 `--vision --prefill-batch 2048`，复用的图像前缀还需匹配图像内容与位置。 [参数与调参](../README.md#cmd-启动和参数)
3. 升级到 Strata-Tunnel `v0.2.1` 时，用包含两端新版引擎的 Windows 包，或在干净的 Strata `v0.2.23` checkout 上构建两端。已有打过补丁的 `v0.2.22` checkout 时，在新目录按快速开始重新构建。原模型、pack 与本机配置可复用，下一次启动会将新版 worker 文件同步给从机。

遇到 `Resident expert layout failed` 时，先看失败端的 `SHM_CACHE` 和日志里的可用 RAM 上限。如果显存专家已达标、RAM 专家仅差少量，先腾出该机器的 RAM。也可按两端的实际剩余内存，在 `tunnel.json` 根对象把可用 RAM 预留 `ram_headroom_gib` 从默认的 `5` 调到 `4`。两端仍须满足全专家驻留检查。

## Hy4 Windows 双机

v0.3.0 新增 Hy4 Flash SQ-96 文本路径。准备两台 Windows x64 CUDA 13+ 主机、Python 3.10+，以及尾端可接收主端 TCP 的私网接口。Windows 发布包含一份同时支持 RTX 3060（SM86）和 RTX 5070（SM120）的 `artifacts/hy4-engine/strata-hy4.exe`。两端使用同一个引擎。模型、Engram、CUDA DLL 由用户提供。

### 准备引擎和模型

1. 在主端把 [Strata v0.2.23](https://github.com/Niko1221/Strata/releases/tag/v0.2.23) 检出到 `upstream`，主端 HTTP 服务复用该 checkout 的 `terminal/serve`。安装 `python -m pip install -r upstream\terminal\requirements.txt`。从源码构建时，安装 MSVC Build Tools、CMake、Ninja 和 CUDA Toolkit，在项目目录运行 `build-hy4-engine.cmd`。
2. 从官方模型页下载 `Hy4-Flash-SQ-96.strata`（89.58 GB）和 `Hy4-Flash-Engram-Q8.strata`（67.58 GB），核对模型页 SHA-256。两端的模型来自同一个 SQ-96 pack，Engram 各自读本机副本。尾端可以使用完整 pack，也可以从同一完整 pack 制作 NTFS 稀疏副本。切点 28 的副本实测只需写约 34.97 GB，保留原始头、张量目录和尾段专家的原文件偏移。改切点时需要覆盖新的尾段范围。 [SQ-96 模型文件与校验值](https://huggingface.co/strata-engine/Hy4-Flash-Strata#files-and-checksums)

```bat
git clone --branch v0.2.23 --depth 1 https://github.com/Niko1221/Strata.git upstream
python -m pip install -r upstream\terminal\requirements.txt
python prepare-hy4-tail.py "D:\Models\Hy4-Flash-SQ-96.strata" "D:\Models\Hy4-Flash-SQ-96-tail28.strata" --cut 28
```

稀疏副本命令在目标卷上执行。源文件可以由只读 SMB 提供，目的地应位于支持稀疏文件的本地卷。普通文件复制工具可能把空洞写实，复制后应检查实际磁盘占用。主端从完整模型导出词表和模板，以下用 `D:\CUDA\bin\x64` 表示实际存放 CUDA DLL 的目录。

```bat
set "PATH=D:\CUDA\bin\x64;%PATH%"
artifacts\hy4-engine\strata-hy4.exe --export-tokenizer "D:\Models\Hy4-Flash-SQ-96.strata" "D:\Models\hy4-export"
python upstream\terminal\tools\hy4_tokenizer.py --hf-json "D:\Models\hy4-export\tokenizer.hf.json" --template "D:\Models\hy4-export\chat_template.jinja" --out "D:\Models\tokenizer"
```

### 启动尾端和 API

示例尾端为 `10.77.0.2`。TCP `55009` 仅放行主端。H4L3 的握手用于检查模型与协议兼容性，链路应放在可信隔离 LAN。Hy4 的公开 CLI 手动起两端，SSH 可用于启动命令或读取监控资源，模型数据经 TCP 直达尾端。

```bat
rem 3060，先启动并等到 tail listening
python serve-hy4-dual.py tail --tunnel-ip 10.77.0.2 --cut 28 --context 131072 --chunk 2048 --kv q8 --model "D:\Models\Hy4-Flash-SQ-96-tail28.strata" --engram "D:\Models\Hy4-Flash-Engram-Q8.strata" --runtime-dir "D:\CUDA\bin\x64" --log-dir artifacts\hy4-tail

rem 5070，启动 HTTP API
python serve-hy4-dual.py head --tunnel-ip 10.77.0.2 --cut 28 --context 131072 --chunk 2048 --kv q8 --draft dfly2 --reasoning-budget-tokens 3072 --model "D:\Models\Hy4-Flash-SQ-96.strata" --engram "D:\Models\Hy4-Flash-Engram-Q8.strata" --runtime-dir "D:\CUDA\bin\x64" --log-dir artifacts\hy4-head
```

默认 API 为 `http://127.0.0.1:8097/v1`，模型 ID 为 `hy4-flash-sq-96-dual`。第三台机器可使用前文的 LAN 转发，或在主端设置 `STRATA_API_KEY` 后用 `--bind` 指定管理网地址。两端应保持切点、上下文、分块与 KV 格式一致。DFly2 只在主端打开。默认思考预算可被请求值覆盖。主端结束会关闭 TCP 会话，手动重启时先重新启动尾端。

需要调整显存专家时，`--vram-reserve-gib` 越小，通常留给专家的显存越多，给 KV 增长和计算缓冲的余量也越少。省略该参数使用自动预留。对照测试可以用 `--sync-prefill` 关闭主端流水，或用 `--draft off` 逐 token 解码。`--plan` 只打印启动计划。部署先验证短请求，再逐步提高分块、上下文和专家预算。

```bat
python monitor.py --bind 127.0.0.1 --port 8766 --name Head --ssh-peer-name Tail --ssh-connection .local\connection.json --hy4-dir artifacts\hy4-head --hy4-api-port 8097
```

如果主端能通过 SMB 或其他本机路径读取尾端日志，追加 `--hy4-tail-log PATH` 就能显示尾端专家驻留。通过 `--bind` 与 `--allow-client` 可让管理机访问独立监控端口。Hy4 的 SSD 专家指标是启动时的放置计数，Qwen 的 `Expert file reads` 是请求期间的读字节计数。

## 双机技术报告

### 公共原理

两台机器各保存同版模型所需的权重，每台只执行一段连续的 Transformer 层。切点之前的中间激活经 TCP 发给尾端，尾端接着向下计算，回传最终隐藏状态、输出 token 或草稿验证所需的数据。每端用自己的显存和 RAM 驻留所属层的专家。控制消息维护模型身份、token 位置、分块边界和会话状态。正常推理不经网络搬整层权重。健康的连接对正确顺序和会话续算很重要，改线或断链后应重建两端 worker。

工程上共享的是跨机切层的思路、TCP 读写和监控。具体激活结构、KV、递归状态和草稿提交由模型各自定义。支持另一种模型需要给对应引擎实现切点两侧的计算与状态接口。

### 从 Qwen 到 Hy4 改了什么

| 项目 | Qwen3.8-Flash-Next | Hy4 Flash SQ-96 |
| --- | --- | --- |
| 构建 | 将补丁打进 Strata v0.2.23 Qwen 引擎，分别编译 SM120 和 SM86；另编译 SHM/TCP bridge | 同一上游版本单独编译 `strata-hy4` CUDA 目标，Windows 下链接 Winsock，一个二进制包含 SM86 和 SM120 |
| 改动入口 | 在 `generate`、`Verifier`、`Prefill` 和专家数据源上增加阶段运行、切点收发和本层专家放置 | 在原生 Hy4 的 `GpuModel`、`Runner`、`serve`、DFly2/Spec 和 CLI 上增加分段权重加载、激活收发、状态交换和远程验证 |
| 结构与切点 | 48 层，包含 QSA 注意力和 GDN 递归状态；Q4_K_XL 实测常用 31/17，短 IQ3 对照也测过 24/24 | 42 层，混合稀疏注意力与 SWA；实跑 28/14。5070 执行第 0–27 层，3060 执行第 28–41 层 |
| 层间传输 | 引擎用本机 SHM 接 bridge，bridge 用 TCP v9 接另一端；Flash-Next 逐位置激活 51,216 B，批量 prefill 约 40,964 B/输入位置 | 引擎直接用 H4L3/TCP；每个位置传 4 条、每条 3,072 个 FP32 元素的残差流，共 48 KiB，另带 token ID；尾端算完回 ACK，需要产 logits 时回传相应末层激活 |
| 会话状态 | 各自拥有本阶段的 QSA KV 和 GDN 递归状态，支持前缀续算和检查点；实测使用 k8v4 以及可调的显存 KV 窗口 | 各自负责本阶段的 SWA 环形 KV 和稀疏 MLA/IndexPool 状态；保留 prompt-end 检查点，协议有 rewind、checkpoint 和 commit；本版仍沿用一部分上游全层缓存分配 |
| 草稿 | 主端运行 Qwen DFlash2，验证窗口仍完整经过两端，靠对应的目标层特征与状态提交；历史短测也对照过 MTP | 主端运行 Hy4 原生 DFly2，尾端计算目标层并同步草稿所需的稀疏 KV 增量与选中索引。两端按接受前缀提交，当前双机用线性验证窗口 |
| 输入与运行时 | 已实现双机文本、视觉、常驻 API 和监控；兼容模型的 PLE/Engram 走其对应的本地文件接口 | 当前双机验证文本；完整 Engram 由两端各自从本机读取。FP16 或 Q8 MLA KV 均可配置，和 Qwen 的 K8V4 是不同格式 |

Qwen 发布补丁为 `patches/strata-v0.2.23-worker.patch`，配套 worker/bridge 实现位于仓库根目录。Hy4 补丁为 `patches/strata-v0.2.23-hy4-tunnel.patch`，增加独立 H4L3 协议。握手携带专家 section 的标识、切点、上下文和分块，DFly2 会额外检查远端 KV 的行宽和索引布局。尾端只加载自己范围的 trunk 与专家，主端保留模型嵌入、输出头和可选草稿权重。模型配套文件以各发布方的许可为准。

Hy4 DFly2 依赖目标模型第 25、29、33、37、41 层的稀疏缓存。在 28/14 切点，尾端向主端同步后四层的新增 KV 行，并发送草稿所需的 IndexPool 选择结果。草稿由主端生成，两端都执行目标模型验证。候选被拒绝后，尾端收到确定的提交位置，下一批覆盖无效的后续行。已验证 token 和后续还要重算的 token 因此使用同一逻辑边界。

两套 prefill 都有按块的阶段流水。尾端在算第 N 块时，主端可开始第 N+1 块，每台仍按位置顺序更新自己的状态。跨请求续算基于相同的 token 前缀及可用检查点。多个交错会话、变化的系统模板或编辑过的工具结果可能缩短复用范围。

### 支持范围

- **已实测并提供发布入口**。Qwen3.8-Flash-Next **UD-Q4_K_XL v3.1** 的常驻文本与图文 API、**UD-IQ3_XXS v3.1** 的双机对照，以及 **Hy4 Flash SQ-96** 的双机文本 API。Flash-Next 兼容量化可以走通用资产准备接口，实际能力取决于对应 pack、权重驻留和验证结果。
- **Edge0 120B / 145B** 属于不同的模型架构和 Strata 分支。接入需要单独实现阶段切点、潜变量激活布局、会话状态和草稿验证，v0.3.0 没有发布该 worker。 [Edge0 引擎与模型格式](https://github.com/Edge0-AI/Edge0/blob/main/edge0-strata/EDGE0.md)
- 此处的 Windows x64 下载针对 CUDA。混合 NVIDIA/AMD、Hy4 视觉以及 Hy4 SQ-64/SQ-128 的双机配置尚未纳入本次实测。

### 实测与网速

| 双机观察 | 结果与范围 |
| --- | --- |
| Hy4 SQ-96，28/14，128K 配置，2,048 分块，Q8 KV、DFly2 | RTX 5070 12 GB + 64 GiB RAM 与 RTX 3060 12 GB + 32 GiB RAM。9,836 输入、256 输出的重复计数提示，冷轮约 68 秒进入生成、解码 25.9 tok/s。重复轮复用 9,835 个输入 token，代表性各轮约 25–26 tok/s。该提示的草稿在冷轮首批验证中接受率很高。 |
| Hy4 SQ-96 同一运行进程的实际 OMP 请求 | 样本中多轮生成约 12.8–15.9 tok/s。一个 13,041 新输入请求耗时约 107 秒才结束 80 个输出 token。实际提示、思考长度和草稿接受率变化较大。 |
| Qwen Q4_K_XL，千兆 LAN / 2.5G 直连历史对照 | 同一 36,016 输入、18 批、总传输约 1.475 GB，冷 prefill **48.73 / 41.85 s**，缓存后重复 **60.1 / 58.8 ms**。Qwen 引擎分别为 0.1.69 / 0.1.70，连接拓扑也有变化。两端累计计算时间几乎相同，这组数字是两套实测配置的总差值。 |

Hy4 这轮的加载日志显示 5070 有约 **4.74 GB 显存专家和 49.87 GB RAM 专家**，3060 有约 **8.86 GB 显存专家和 19.45 GB RAM 专家**，SSD 专家均为零。Engram 仍可从本机 SSD 读取。128K 是服务配置，表里的请求没有填满 128K。Q8 将每端估算的 128K KV 加 IndexPool 从约 2.72 GB 降到 1.94 GB。其速度影响还需要固定专家布局的同负载 A/B。

这套层切分在稳定的千兆有线 LAN 也能工作。**带宽带来的收益主要出现在长冷 prefill**，因为一整块会同时搬运许多位置的激活。按 Hy4 的 48 KiB/位置，约 63K 新输入会产生约 3.1 GB 主方向激活，按链路标称速率单算传输约 25 秒（1 GbE）和 10 秒（2.5 GbE）。阶段流水能重叠部分传输与计算。这是线速估算，Hy4 尚无固定配置的 1G/2.5G A/B。

热续算与解码的包通常更小，端到端耗时更受 CPU/GPU 计算、草稿命中率，以及连接稳定性和尾延迟影响。逐层远端专家池的行为不同，模型可能在多个连续层等待远端结果，瓶颈取决于阻塞的 RPC 次数和端到端时间。升级到更快网口会降低搬数据的时间。只有实际降低 RPC 延迟、减少阻塞次数或提高可重叠计算的比例，才能改变远端专家池的整体表现。 [上游切层提议和 1 GbE 历史数据](https://github.com/Niko1221/Strata/issues/7553)
