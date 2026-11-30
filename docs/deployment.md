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
