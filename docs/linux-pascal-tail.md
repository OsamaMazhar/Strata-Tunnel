<!-- Generated from linux-pascal-tail.ipynb; edit the notebook and regenerate. -->


# Windows head + Linux Pascal tail: Qwen3.8-Flash-Next Gyro-S on an RTX 3060 and a GTX 1060

This notebook rebuilds a two-PC Strata-Tunnel setup from scratch:

| Role | Hardware | OS | Layers (calibrated) |
|---|---|---|---|
| **Head** | RTX 3060 12 GB (sm_86), 16 GB RAM | Windows 11 | 0–27 |
| **Tail** | GTX 1060 6 GB (Pascal, sm_61), 16 GB RAM | Ubuntu 20.04-based Linux | 28–47 |

The model is **Qwen3.8-Flash-Next Gyro-S** (TQ1_0 GGUF, 58.5 GB: 48 layers × 512 experts). It does not fit either PC, but it fits both together with **every expert resident** in VRAM or pinned RAM, so nothing is read from disk while generating. The head serves an OpenAI-compatible API.

**Result:** a 125K-token prompt prefills at **180 tok/s** (11.6 min). Generation runs at about **12 tok/s** on long answers and **10–11 tok/s** through the OpenAI-compatible API in real coding sessions; short one-sentence benchmark answers reach 15–16 tok/s. Full numbers are in [Benchmarks](#benchmarks).

What this branch adds to Strata-Tunnel:

1. **Linux tail** (`shm_channel.hpp`, `tcp_channel.hpp`, `strata_bridge.cpp`, `resident_cluster.py`, `tunnel_config.py`): POSIX shared memory, semaphores and sockets behind the existing protocol-v9 frames, `tail_bridge_file` and `tail.python`.
2. **Pascal worker patches** for the pinned Strata v0.2.24:
   - `patches/strata-v0.2.24-pascal-dotg.patch` makes the fused kernels compile for sm_61;
   - `patches/strata-v0.2.24-external-mmq.patch` links llama.cpp-style **dp4a MMQ** prompt kernels built from Strata v0.2.15. Without them a Pascal card dequantizes every expert to FP16 and prefill is about 3× slower.
3. **Build and setup scripts** in `scripts/`:
   - `setup-linux-tail-deps.sh` (driver, CUDA 12.2, gcc 10, Python 3.10, CMake);
   - `build-linux-tail.sh` (bridge + v0.2.15 MMQ library + patched v0.2.24 Pascal worker);
   - `get-cuda-12.9.ps1` (portable CUDA for the head);
   - `build-windows-head.cmd` (head worker + bridge);
   - `install-head-service.ps1` (API as a logon task, API key, firewall, clean stop).
4. **Tools:**
   - `calibrate-tunnel.py` (placement sweep) and its test `test_calibrate_tunnel.py`;
   - `bench-tunnel.py` (prefill and decode benchmark);
   - `check-mixed-bridge.py` (Windows ↔ Linux bridge byte check);
   - `serve-qwen-dual.py --host/--api-key-file` (serve on the LAN with a key).

## How it works, and why the tail needs special kernels

- **Contiguous split.** The head runs layers `0..cut-1`, the tail runs `cut..47`. For every prompt row the head sends one activation (≈41 KB) to the tail; during decode, one activation per token (≈51 KB) goes out and one token comes back. Each host keeps its own experts, so only activations cross the network.
- **Resident mode.** Each stage keeps `*_experts` experts in VRAM and pins the rest of its experts in RAM (`*_ram_gib`). A run refuses to start unless every owned expert is resident.
- **Pascal prompt path.** Gyro-S experts use the trellis formats TQK6 (gate/up) and TQK7 (down).
  - Strata's fused prompt kernels for them use int8 tensor-core MMA, so they need sm_75 or newer, and Strata removed its llama.cpp MMQ path in v0.2.16.
  - On a GTX 10-series card the tail therefore falls back to FP16 dequantization; the worker logs `prompt kernels: every chunk runs 48 of 48 layers on the FP16 path`.
  - Strata **v0.2.15** still ships `strata_mmq`, with dp4a MMQ tiles for TQK6/TQK7 that compile for sm_61. Its `moe_mmq.hpp` is identical to v0.2.24's, so the library links unchanged into a v0.2.24 worker.
- **The network is part of the pipeline.** Prefill moves ≈41 KB per token per hop. On a link degraded by a faulty cable (≈8 MB/s instead of ≈110 MB/s), prefill was about a third slower (see Benchmarks).

## 0. What you need

| | Head | Tail |
|---|---|---|
| GPU | RTX 20-series or newer (tested: RTX 3060 12 GB, sm_86) | GTX 10-series Pascal (tested: GTX 1060 Max-Q 6 GB, sm_61) |
| RAM | 16 GB (tested) | 16 GB (tested) |
| OS | Windows 10/11 (tested: Windows 11 Pro) | Ubuntu 20.04 or a derivative (tested: elementary OS 6.1, kernel 5.11) |
| Disk | ≈61 GB free on a local SSD | ≈61 GB free on a local SSD |
| Network | wired gigabit to the tail | wired gigabit to the head |

**Exact versions used for the verified build:**

| | Head (Windows) | Tail (Linux) |
|---|---|---|
| NVIDIA driver | 621.47 | 535.230.02 (`nvidia-driver-535`, Ubuntu archive) |
| CUDA | 12.9.1 (redistributable archives, `scripts/get-cuda-12.9.ps1`) | 12.2.2 (`cuda-toolkit-12-2`, NVIDIA apt repo) |
| C++ compiler | MSVC 19.44 (VS 2022 Build Tools 17.14) | g++ 10.5 |
| CMake / Ninja | 3.31 / 1.12 (bundled with VS) | 4.x / 1.x (pip, `~/.local/bin`) |
| Python | 3.12.10 | 3.10.16 (deadsnakes) |
| Strata | v0.2.24 at `70ac2f2` + worker patch | v0.2.24 at `70ac2f2` + worker + pascal-dotg + external-mmq patches; v0.2.15 for `strata_mmq` |

**The network:** check that both ends negotiate **1000 Mb/s** (Linux: `sudo ethtool <nic> | grep Speed`; Windows: `Get-NetAdapter`).
- A faulty cable showed up as `Downshift occurred ... check cabling!` in `dmesg` and cost about a third of prefill speed.
- A USB-C cable between two ordinary PCs makes no network link; that needs Thunderbolt or USB4 networking on both ends.

The rest of this notebook is in order:
1. **Tail:** build.
2. **Head:** build.
3. Copy the Linux binaries to the head.
4. SSH.
5. Model files.
6. Config.
7. Verify.
8. Serve.

Cells are tagged **[tail]** (Linux shell) or **[head]** (Windows). Replace the `<PLACEHOLDERS>`; nothing needs Jupyter.

## 1. Tail (Linux, Pascal)

### 1.1 System packages

`scripts/setup-linux-tail-deps.sh` installs:
- the driver 535 from the Ubuntu archive (if a 535+ driver isn't there yet; reboot and run it again);
- CUDA toolkit 12.2 from NVIDIA's apt repository (toolkit only, so it keeps that driver);
- gcc/g++ 10;
- Python 3.10 with `venv` from the deadsnakes PPA;
- the OpenSSH server;
- CMake ≥ 3.24 and Ninja from pip, because Ubuntu 20.04 ships CMake 3.16 and Strata needs ≥ 3.24.

Read it before running: it adds two apt sources and uses `sudo`.

```bash
# [tail]
git clone -b linux-pascal-tail https://github.com/OsamaMazhar/Strata-Tunnel.git ~/Strata-Tunnel
cd ~/Strata-Tunnel
scripts/setup-linux-tail-deps.sh          # reboot if it installed the driver, then run it again
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.profile && export PATH="$HOME/.local/bin:$PATH"
```

### 1.2 Build: bridge, MMQ library, Pascal worker

`scripts/build-linux-tail.sh` does everything with g++-10 and CUDA 12.2 pinned explicitly:
1. Builds the Linux `strata_bridge` and runs its shared-memory self-test.
2. Clones Strata v0.2.24 into `upstream/`, checks it is at `70ac2f2`, and applies the three patches in order: the repository's worker patch, `pascal-dotg`, then `external-mmq`. The result must be `8 files changed, 717 insertions(+), 8 deletions(-)`.
3. Clones Strata v0.2.15 into `build-deps/` and builds only its `strata_mmq` target for sm_61. Those are the dp4a MMQ kernels with TQK6/TQK7 tiles.
4. Builds the v0.2.24 tunnel worker for sm_61 with `STRATA_EXTERNAL_MMQ_LIBS` pointing at those libraries. It stops if CMake didn't report `external MMQ prompt kernels`.

It runs with `JOBS=3` because `iq_kernels.cu` alone needs several GB of RAM per compile job. The full build takes roughly an hour on a 4-core laptop CPU. Override `CUDA_HOME`, `CC`/`CXX`, `ARCH` or `JOBS` through the environment. The script can be re-run: applied patches and existing clones are detected.

```bash
# [tail]
cd ~/Strata-Tunnel && scripts/build-linux-tail.sh 2>&1 | tee build-linux-tail.log
# last lines: sha256 of build-linux-worker-mmq/strata and build-linux/strata_bridge
```

### 1.3 Let the head in

- The head deploys the stage into `tail.remote_dir`, starts it over SSH, and connects to the tail's bridge on `bridge_port` (TCP 55009).
- `ufw` is off by default on Ubuntu; if you enabled it, open the port to the head only.
- Stop any other inference service that holds the tail's VRAM.

```bash
# [tail]
sudo systemctl enable --now ssh
sudo ufw status | grep -q active && sudo ufw allow from <HEAD_IP> to any port 55009 proto tcp
mkdir -p ~/strata-tunnel-run
```

## 2. Head (Windows)

### 2.1 Tools

Install them from an **elevated** PowerShell. The Build Tools components are exactly the ones used for the verified build:
- MSVC x64 tools;
- the Windows 11 SDK;
- C++ CMake tools, which bring CMake and Ninja.

Then fetch CUDA 12.9 with `scripts/get-cuda-12.9.ps1`. It downloads NVIDIA's redistributable archives, checks them against NVIDIA's SHA-256 manifest, and extracts them to `C:\CUDA-12.9`; no full CUDA installer is needed.

```powershell
# [head, elevated PowerShell]
winget install --id Git.Git -e --source winget
winget install --id Python.Python.3.12 -e --source winget
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100 --add Microsoft.VisualStudio.Component.VC.CMake.Project"
Get-WindowsCapability -Online -Name OpenSSH.Client* | Add-WindowsCapability -Online   # usually already installed
```

```powershell
# [head, normal PowerShell, new window so PATH has git and python]
git clone -b linux-pascal-tail https://github.com/OsamaMazhar/Strata-Tunnel.git $env:USERPROFILE\Strata-Tunnel
cd $env:USERPROFILE\Strata-Tunnel
powershell -ExecutionPolicy Bypass -File scripts\get-cuda-12.9.ps1          # -> C:\CUDA-12.9
```

### 2.2 Build: worker and bridge

`scripts\build-windows-head.cmd`:
- finds Visual Studio through `vswhere` and loads `vcvars64`;
- clones Strata v0.2.24 into `upstream\` with line-ending conversion off, checks it is at `70ac2f2`, and applies the repository's worker patch (the head needs no Pascal patches);
- builds `build\strata.exe` for sm_86, and `build-bridge\strata_bridge.exe` with its self-test.

Set `ARCH=75` for an RTX 20-series head or `ARCH=89` for an RTX 40-series. Then create the Python environment the controller, packer and server use.

```bat
:: [head] in %USERPROFILE%\Strata-Tunnel
scripts\build-windows-head.cmd
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r upstream\terminal\requirements.txt
```

## 3. Give the head the Linux binaries

The head's controller copies the tail worker and bridge to the tail over SFTP at every start. It reads them from the **head's** `tail_engine_file` and `tail_bridge_file` paths, and rejects a bridge that isn't an ELF binary.

```bat
:: [head] in %USERPROFILE%\Strata-Tunnel
mkdir artifacts\linux-tail
scp <TAIL_USER>@<TAIL_IP>:Strata-Tunnel/build-linux-worker-mmq/strata artifacts/linux-tail/strata
scp <TAIL_USER>@<TAIL_IP>:Strata-Tunnel/build-linux/strata_bridge artifacts/linux-tail/strata_bridge
certutil -hashfile artifacts\linux-tail\strata SHA256
```

## 4. SSH from the head to the tail

The controller uses a dedicated key and a pinned host key, never your agent or default `known_hosts`.

```bat
:: [head] in %USERPROFILE%\Strata-Tunnel
mkdir .local
ssh-keygen -t ed25519 -N "" -C strata-tunnel-head -f .local\tail_ed25519
ssh-keyscan -t ed25519 <TAIL_IP> > .local\known_hosts
type .local\tail_ed25519.pub
```

```bash
# [tail] paste the head's public key, restricted to the head's address
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo 'from="<HEAD_IP>" ssh-ed25519 AAAA...paste... strata-tunnel-head' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Create `.local\connection.json` on the head. Forward slashes are fine on Windows.

```json
{
  "host": "<TAIL_IP>",
  "user": "<TAIL_USER>",
  "identityFile": "C:/Users/<HEAD_USER>/Strata-Tunnel/.local/tail_ed25519",
  "knownHostsFile": "C:/Users/<HEAD_USER>/Strata-Tunnel/.local/known_hosts"
}
```

```bat
:: [head] must print the tail's GPU without asking anything
ssh -i .local\tail_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=.local\known_hosts -o StrictHostKeyChecking=yes <TAIL_USER>@<TAIL_IP> nvidia-smi -L
```

## 5. Model files (both hosts)

The pinned Gyro-S GGUF is from `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`, revision `fb134ad6f72722f0830db6afd05e32d397ea68d1`:

| File | Bytes | SHA-256 |
|---|---|---|
| `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` | 58,487,015,808 | `1a8267c29026748ac7445e37b2f9d50c27aa30426be8eab70a30c7fa019264f0` |

**Layout.** Each host needs a model root with the GGUF in `gguf/`, hard-linked rather than copied, and a native pack in `pack/`.

**Packing.** `prepare-tunnel-assets.py --generic` hashes the GGUF, runs Strata's `upstream/terminal/tools/iq_pack.py --compat-bf16` to write the pack (about 1.5 GB), and writes `pack-receipt.json`. It needs the `upstream/` checkout from the build step.

**Disk reads at runtime.** The model's 51B-parameter n-gram embedding table stays in the GGUF and is read directly from disk. That's why the 58.5 GB file needs only about 28 GB of RAM and VRAM. Keep the model on a local SSD, not a network share.

```bash
# [tail]
sudo mkdir -p /models && sudo chown "$USER" /models
M=/models/Qwen3.8-Flash-Next-Gyro-S; F=Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf
mkdir -p $M/gguf /models/download
curl -fL -C - -o /models/download/$F \
  https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/fb134ad6f72722f0830db6afd05e32d397ea68d1/$F
echo "1a8267c29026748ac7445e37b2f9d50c27aa30426be8eab70a30c7fa019264f0  /models/download/$F" | sha256sum --check
ln /models/download/$F $M/gguf/$F
cd ~/Strata-Tunnel && python3.10 -m venv .venv && .venv/bin/pip install -r upstream/terminal/requirements.txt
.venv/bin/python prepare-tunnel-assets.py --role tail --model-root $M --generic
```

```bat
:: [head] in %USERPROFILE%\Strata-Tunnel (D: is an example; any local SSD)
set M=D:\Models\Qwen3.8-Flash-Next-Gyro-S
set F=Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf
mkdir %M%\gguf
curl.exe -fL -C - -o D:\Models\%F% https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/fb134ad6f72722f0830db6afd05e32d397ea68d1/%F%
certutil -hashfile D:\Models\%F% SHA256
mklink /H %M%\gguf\%F% D:\Models\%F%
.venv\Scripts\python prepare-tunnel-assets.py --role head --model-root %M% --generic
```

## 6. Tunnel config

Copy `examples\gyro-s-linux-tail.example.json` to `.local\tunnel.json`. It is the calibrated 128K placement for a 12 GB/16 GB head and a 6 GB/16 GB tail. Replace `<TAIL_USER>`, then check these paths:

| Key | Value in the example | Where it comes from |
|---|---|---|
| `head.engine` | `build/strata.exe` | 2.2 |
| `head.bridge` | `build-bridge/strata_bridge.exe` | 2.2 |
| `head.runtime_dir` | `C:/CUDA-12.9/bin` | 2.1 |
| `head.model_root` | `D:/Models/Qwen3.8-Flash-Next-Gyro-S` | 5 |
| `tail_engine_file`, `tail_bridge_file` | `artifacts/linux-tail/strata`, `artifacts/linux-tail/strata_bridge` | 3 |
| `tail.python` | `/usr/bin/python3.10` | 1.1 (the tail stage uses only the standard library) |
| `tail.runtime_dir` | `/usr/local/cuda-12.2/lib64` | 1.1 |
| `tail.remote_dir` | `/home/<TAIL_USER>/strata-tunnel-run` | 1.3; must be writable by the tail user |
| `tail.model_root` | `/models/Qwen3.8-Flash-Next-Gyro-S` | 5 |

Relative paths are relative to the checkout, so run every command from `%USERPROFILE%\Strata-Tunnel`.

```bat
:: [head]
copy examples\gyro-s-linux-tail.example.json .local\tunnel.json
notepad .local\tunnel.json
```

### Placement rules learned on this hardware

- **`cut`: more layers on the faster card helps until its RAM runs out.** The 3060 holding 28 of 48 layers was the fastest that fit, at both 64K and 128K.
- **The Windows head is limited by commit, not only VRAM.** WDDM charges host commit for VRAM allocations, and pinned RAM is capped at available RAM minus `ram_headroom_gib`. With 16 GB:
  - cut 26 with 7500 head VRAM experts exhausted commit;
  - `ram_headroom_gib` 3 left the stages a few experts short;
  - use `ram_headroom_gib` 2. Don't try to fix this with the page file: it needs a reboot and doesn't add pinnable RAM.
- **Tail VRAM shrinks as context grows** because the KV cache takes more of it.
  - 64K: 2400 VRAM experts work and 2700 fail.
  - 128K: 1900 work and 2200 fail.
  - A failure shows as `Bridge exited during inference ... TCP peer closed`.
- **`prefill_batch` 512 is the ceiling on a 6 GB tail.** At 1024 the engine allocates 512-row prompt buffers, and the worker exits with `allocated prompt buffers are smaller than the requested tunnel batch`. Below 64 rows the prompt kernels aren't used at all.
- **`*_ram_gib` must be whole GiB.** Round the pinned need up, at ≈1,049,600 bytes per Gyro-S expert. The engine clamps a budget above what's available, so rounding up is safe.
- **Keep `drafting` off** (there is no Gyro-S DFlash2 draft model). Keep `adapt_every` 0: nothing is swapped when everything is resident.

## 7. Verify, benchmark, calibrate

**Run head commands in your own Windows session**, in a normal window (or through the scheduled task in section 8), not over SSH: the head pins several GiB of expert RAM, which failed from an OpenSSH session.

First, the bridge byte check. `check-mixed-bridge.py` drives both PCs over SSH from any third machine with SSH access to both (or from the head). It sends 200 activation rows plus 16 warm-ups through the real Windows and Linux bridges and checks every byte.

```bash
# [any machine with SSH to both PCs]
python3 check-mixed-bridge.py --head <HEAD_SSH_HOST> --tail <TAIL_SSH_HOST> --tail-ip <TAIL_IP> \
  --head-bin '$env:USERPROFILE\Strata-Tunnel\build-bridge' --tail-bin '~/Strata-Tunnel/build-linux'
```

Then a short benchmark. The first run deploys the tail stage and loads both halves of the model, which takes about 30 s on the tested PCs.

```bat
:: [head, your own session] in %USERPROFILE%\Strata-Tunnel
.venv\Scripts\python -u bench-tunnel.py --config .local\tunnel.json --sizes 512,2048 --gen 64
```

**A healthy run looks like:**
- `BENCH ctx=131072 prompt=2099 prefill=~170 tok/s ... decode=~13–16 tok/s ... file_bytes=0` (a one-sentence answer; long answers run at about 12 tok/s). `file_bytes=0` means every expert is resident.
- A one-sentence summary after `TEXT:`.

**On the tail,** the newest `~/strata-tunnel-run/resident-runs/*/tail/worker.log`:
- **must not** contain `every chunk runs 48 of 48 layers on the FP16 path`. That line means the worker was built without external MMQ.
- `SHM_CACHE <vram> 0 <ram> 0 <bytes>` shows the VRAM and pinned-RAM expert counts.

**If your hardware differs** (other VRAM or RAM sizes), calibrate. `calibrate-tunnel.py` restarts the cluster for each candidate and times a warm-up plus N requests. A placement that doesn't fit is recorded as a failure rather than crashing the sweep. A candidate wins only if it is more than 3% faster than the current config; `--apply` writes it back with a backup. Strata's own `setup.py --calibrate` can't do this, because it times a single-host server.

```bat
:: [head, your own session]
.venv\Scripts\python test_calibrate_tunnel.py
echo [{}, {"cut": 27, "head_experts": 6700}, {"cut": 28, "head_experts": 6800}, {"tail_experts": 2200}] > .local\plan.json
.venv\Scripts\python -u calibrate-tunnel.py --config .local\tunnel.json --prompt 8192 --gen 128 --repeats 2 --plan .local\plan.json
:: add --apply to write the winner into .local\tunnel.json
```

## 8. Serve the OpenAI-compatible API

`scripts\install-head-service.ps1` registers a scheduled task that runs `serve-qwen-dual.py --host 0.0.0.0 --port 8080 --api-key-file .local\api-key.txt`:
- **Session:** it runs as you in your own session (*Interactive*, not elevated).
- **Start:** 1 minute after you log on. An Interactive task can't start at boot, before anyone logs on.
- **Retries:** up to 5 restarts, in case the tail isn't up yet.
- **API key:** on first install it creates a random key in `.local\api-key.txt`.
- **Firewall:** run it elevated once and it also allows TCP 8080 on private networks.

`-Stop` stops the server cleanly through the stop marker, which also releases the tail's GPU. Killing the process can leave the tail worker holding VRAM. `-Remove` deletes the task.

```powershell
# [head] in $env:USERPROFILE\Strata-Tunnel
powershell -ExecutionPolicy Bypass -File scripts\install-head-service.ps1 -Python .venv\Scripts\python.exe
Get-Content .local\serve.log -Tail 5        # wait for: Dual API ready at http://0.0.0.0:8080/v1
Get-Content .local\api-key.txt              # give this key to your clients
```

```bash
# [any client on the LAN]
KEY=<API_KEY>
curl -s http://<HEAD_IP>:8080/v1/models -H "Authorization: Bearer $KEY"
curl -s http://<HEAD_IP>:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next-gyro-s","messages":[{"role":"user","content":"Reverse a string in Python."}],"max_tokens":300}'
```

Any OpenAI-compatible client works with base URL `http://<HEAD_IP>:8080/v1`, model `qwen3.8-flash-next-gyro-s`, and the key as the API key. Context is 131,072 tokens; set the client's maximum output to 8192 or less.

## Benchmarks

Hardware as above, 16 GB RAM on each PC, greedy decoding, `kv_format` int8, every expert resident (`file_bytes=0`). The prompts are the Strata README repeated to length, followed by a one-sentence summary request.

**Tail prompt path** (4K context, cut 24, 2,080-token prompt):

| Tail worker | `prefill_batch` | Prefill | Tail prefill time |
|---|---|---|---|
| v0.2.24, FP16 fallback | 32 | 17.6 tok/s | 109.5 s |
| v0.2.24, FP16 fallback | 512 | 53.9 tok/s | 29.7 s |
| **v0.2.24 + external v0.2.15 MMQ** | 512 | **105.7 tok/s** | **10.9 s** |

The MMQ build's outputs were word-for-word identical to the FP16 build's on the same prompts.

**Network** (same config, MMQ tail, cut 24, 4K context):

| Prompt | Degraded link (faulty cable, ≈8 MB/s) | Gigabit |
|---|---|---|
| 543 tokens | 84.5 tok/s prefill, 13.4 tok/s decode | 116.0 / 15.3 |
| 2,080 tokens | 105.7 / 13.2 | 156.0 / 15.0 |
| 3,932 tokens | 109.1 / 5.1 | 164.6 / 12.3 |

Raw TCP on gigabit: 120 MB/s head → tail, 80 MB/s tail → head, 0.24 ms median round trip.

**Calibration on gigabit** (8K-token prompt + 128 generated tokens, 2 timed runs, `ram_headroom_gib` 2):

| Layers on the 3060 | 64K: prefill / decode | 128K: prefill / decode |
|---|---|---|
| 24 | 160.3 / 13.1 | 162.3 / 12.0 |
| 25 | 166.0 / 14.5 | 167.9 / 13.6 |
| 26 | 174.1 / 15.7 | 170.9 / 14.2 |
| 27 | 180.9 / 14.1 | 179.6 / 14.9 |
| **28** | **189.3 / 17.2** | **190.3 / 15.5** ¹ |

¹ From a follow-up 128K run in which 27 layers measured 181.7 / 14.8. Where two head VRAM sizes were tried for one layer count, the faster result is shown.

**Final config** (`examples/gyro-s-linux-tail.example.json`: 128K context, cut 28, 6800/1900 VRAM experts), short answers (43–64 generated tokens):

| Prompt | Prefill | Decode |
|---|---|---|
| 2,099 tokens | 173.1 tok/s (12 s) | 15.9 tok/s |
| 125,053 tokens | **180.4 tok/s (11.6 min)** | **14.9 tok/s** |

The model loads in about 28 s.

**Generation speed on long answers and in real use** (same config). Generation slows over a long reply, and the API server costs about 15% more:

| Test | Generation |
|---|---|
| `bench-tunnel.py` path, 1,024-token answer, 74-token prompt | 12.4 tok/s |
| Same prompt and length through the OpenAI-compatible API | 10.5 tok/s |
| Pi coding-agent session, 7K–46K context, 30,811 tokens over 23 requests | 9.5–10.5 tok/s |

In that session 96–99% of each prompt came from the server's prompt cache, and new prompt tokens were prefilled at 185–195 tok/s. The short-answer benchmark also varies between runs: the same 2,099-token test gave 15.9 tok/s on one day and 13.1 tok/s on another.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Resident expert layout failed: SHM_CACHE ... expected N GPU and M total` | Pinned RAM budget too small, or commit/available RAM too low | Raise `*_ram_gib` (whole GiB), lower `ram_headroom_gib` to 2, or move layers to the other stage |
| `Bridge exited during inference: TCP peer closed before a complete frame` | The tail ran out of VRAM (too many `tail_experts` for the context, or too many tail layers) | Lower `tail_experts` or raise `cut` |
| `allocated prompt buffers are smaller than the requested tunnel batch` | `prefill_batch` above what the tail's VRAM allows | `prefill_batch` 512 |
| `Expected a nonnegative integer` from the worker | Empty stop-token set | Pass the tokenizer's `<\|im_end\|>`/`<\|endoftext\|>` IDs |
| `tail_ram_gib must be a positive integer` | Fractional GiB | Round up |
| Tail log shows `... on the FP16 path` | Worker built without `STRATA_EXTERNAL_MMQ_LIBS` | Re-run `scripts/build-linux-tail.sh` (1.2) and copy the worker again (3) |
| Prefill far below the tables, `dmesg` shows `Downshift occurred` | Bad cable: the link fell back to 10/100 Mbit/s | Replace the cable; check `ethtool` shows 1000Mb/s |
| CMake error on the tail about the minimum version | Ubuntu 20.04's CMake 3.16 | `pip install --user cmake`, put `~/.local/bin` first in `PATH` |
| Head can't pin RAM / CUDA host allocation fails when started over SSH | OpenSSH session on Windows | Start from the interactive session (`scripts\install-head-service.ps1`, section 8) |
| `git apply` fails on Windows with whitespace or corrupt-patch errors | `upstream\` was cloned with line-ending conversion | Delete `upstream\` and let `scripts\build-windows-head.cmd` clone it (it disables conversion) |
| `Linux tail bridge is not an ELF binary` | `tail_bridge_file` points at the Windows bridge or a damaged copy | Copy `build-linux/strata_bridge` from the tail again (3) |
| SSH asks for a password or host-key confirmation | Key not in the tail's `authorized_keys`, or `known_hosts` missing | Section 4; the test command there must run without prompts |
| `nvcc fatal: Unsupported gpu architecture 'compute_61'` | CUDA 13 or newer on the tail (it dropped Pascal) | Use CUDA 12.2 (`CUDA_HOME=/usr/local/cuda-12.2`) |
| Linux build is killed or the laptop freezes | Out of RAM compiling `iq_kernels.cu` | `JOBS=2 scripts/build-linux-tail.sh` |
