# Strata Tunnel

Strata Tunnel runs one Qwen3.8-Flash-Next model across two Windows CUDA hosts.
Each worker holds a contiguous range of layers, including its own KV and
expert cache. The patched Strata engine exchanges data over local shared
memory with the bridge, which sends the activations and verification results
over direct TCP. The [resident vision API](#dual-host-vision-api) serves
Q4_K_XL with a fixed 31/17 split and a separate monitoring endpoint. In the
DFlash2 benchmark, the 5070 runs DFlash2 and layers 0–23. The 3060 verifies
the result through layers 24–47 and returns the target token IDs and the
accepted rows' DFlash2 features.

The runnable preset covers one greedy request using the Flash-Next
UD-IQ3_XXS-v31 snapshot, the default 24/24 cut, and the Qwen CUDA engine from
Strata v0.2.22. It has been tested with 1,024 context cells and k8v4 KV.
Using the bridge with another inference engine requires an adapter for that
engine's layer boundary, activation layout, and state commit logic.

## Build and run the DFlash2 preset

Build with Windows x64, Visual Studio 2022 C++ Build Tools, CUDA 13, Git,
CMake, and Ninja. The stage script uses Python 3.11 or newer. Both hosts
need the CUDA runtime DLLs, the same model revision and pack receipt, and the
same expert profile. The profile in `upstream/terminal/data/expert-profile.bin`
matches the tested profile. Put the DFlash2 selector pack and its draft
vocabulary on the 5070.

```powershell
git clone --branch v0.2.22 https://github.com/Niko1221/Strata.git upstream
git -C upstream checkout --detach b28ca95e3e6847f2d5e317994f253b66716deeaa
.\build-shm-engine.cmd
.\build-shm-engine.cmd sm86
```

Set `CUDA_PATH` to the toolkit directory before building if it is installed
outside the normal CUDA search path. Copy the corresponding engine and
`strata_bridge.exe` to each host. The launcher expects the model pack at
`MODEL_ROOT/pack`, GGUF shards at `MODEL_ROOT/gguf`, and
`MODEL_ROOT/pack-receipt.json`. See the
[bundled numeric parity reference](references/iq3-xxs-v31-greedy.json) for the
model revision, generation input, and expected output.

Use the same run ID, TCP port, and tail IP on both hosts. Start the
3060 command first, then start the 5070 command after `BRIDGE_LISTENING`.
Set the executable and data paths in the following arguments separately on
each host.

```powershell
$common = @('--preset', 'iq3-dflash2', '--run-id', $runId, '--ip', $tailIp, '--port', '49324',
            '--engine', $engineExe, '--bridge', $bridgeExe, '--model-root', $modelRoot,
            '--runtime-dir', $cudaDllDirectory, '--profile', $expertProfile)
# On the 3060
python .\run-qwen-tcp-stage.py tail @common
# On the 5070
python .\run-qwen-tcp-stage.py head @common --draft-model $draftPack --draft-vocab $draftVocab
```

Generate `$runId` once with `[guid]::NewGuid().ToString('N')`. Copy that
value to both hosts. Add `--spec-width 1` on both sides and omit the draft
files for the serial control. The preset uses a two-position verification
window with separate groups, checks the output IDs, and requires all target
experts to be resident in VRAM or RAM during inference.

For other Flash-Next placements, pass the same `--cut` to both workers and
set each host's `--resident-gib` separately. A different quantization needs
its own model receipt and matching `--reference`. The bundled IQ3 reference
covers the tested IQ3 weights.

The UD-Q4_K_XL-v31 snapshot `f5d175de2cf7f720d45d6064019a81fcf056e986`
passed a full-model 32/16 test at 1,024 context cells and k8v4, with drafting
disabled. Both hosts used `--expert-slots 1700`, with RAM budgets of 44 GiB
on the head and 22 GiB on the tail. The 32 output IDs matched the unsplit
5070 reference. Decode measured 23.55 tok/s across the two hosts and
7.41 tok/s on the single 5070. Both workers reported zero expert file reads
during the request. The test used the existing file-backed PLE configuration.
[TCP report](artifacts/qwen-tcp-relay/19b242f86d2744d6ac83210b24686a34/relay.json).

### Direct Ethernet

For a dedicated cable, assign the 5070 `10.77.0.1/30` and the 3060
`10.77.0.2/30`. Leave the gateway empty on the dedicated interfaces.
Allow the selected inbound TCP port on the 3060 from `10.77.0.1`, and set
`$tailIp = '10.77.0.2'` for both commands. The bridge uses one direct IPv4
TCP connection with the same process layout at 1 or 2.5 Gbps. Start each
stage locally to run without SSH or a remote job dispatcher.

### Monitor both hosts

The read-only monitor shows GPU load, VRAM, system RAM, stage layers, request
state, head throughput, and the completed expert file-read counters. It
listens separately from the inference bridge. Start it on the tail and
point the head's dashboard at the tail monitor.

```powershell
# On the 3060, using the actual addresses of the two hosts
python .\monitor.py --name 3060 --bind $tailIp --allow-client $headIp

# On the 5070
python .\monitor.py --name 5070 --peer "3060=http://$($tailIp):8765"
```

Open `http://127.0.0.1:8765` on the 5070. The monitor reads the latest
head and tail stage states for the current Windows account. Pass
`--monitor-state-dir` to the stage launcher and `--state-dir` to the monitor
if they need to share another directory.

To view the same dashboard from a management PC, start the head monitor with
`--bind $headIp --allow-client $viewerIp` as well, then open
`http://HEAD_IP:8765` on that PC. For JSON use `GET /api/cluster` or
`GET /api/node`. On either LAN listener allow inbound TCP 8765 from the
configured client address if the firewall requires it. Use the monitor on
the private management network.

A separate management host can run its own dashboard with
`--viewer-only --peer "5070=http://HEAD_IP:8765" --peer "3060=http://TAIL_IP:8765"`.
In that mode allow the management host's address on both node monitors.

For a resident pair, the head can also collect tail telemetry over the same
SSH connection used to start it. Open `http://HEAD_IP:8765/` from the client
and use `/api/cluster` for the JSON snapshot.

```powershell
python .\monitor.py --name 'RTX 5070' --bind $headIp --allow-client $viewerIp --ssh-connection .\.local\connection.json
```

### Longer requests

Use `--workload FILE --spec-width 1` on both hosts to measure a real prompt
whose exact output is unknown. The JSON uses the same model revision,
engine arguments, environment, prompt IDs, and requested token count as a
reference. Supply `eos_ids` and, if the rendered prompt starts inside a
thinking block, `reasoning_budget_tokens` and `reasoning_close_token`. The
head enforces that budget and reports the actual generated and thinking token
counts. The token limit includes thinking. `--request-timeout` sets the
wall-clock limit in seconds. Prompt ingestion in this path is still one
position per round trip.

With UD-Q4_K_XL-v31 at a 31/17 cut, a 131,072-cell k8v4 context with a
32,768-cell VRAM window loaded all target experts into VRAM and RAM.
An 8,192-token chat prompt using medium effort and a 3,072-token thinking
budget reached the first token in 301.75 seconds. It generated 14,844
tokens, including 437 thinking tokens, and stopped at EOS before the
16,384-token cap. Decode averaged 29.21 tok/s, and both workers reported
zero expert file reads during the request.
[Long-request report](artifacts/qwen-tcp-relay/bccf7235eafc4efa825b9c47b335f21b/relay.json).

Pass `--ple-table PATH` to each stage to use a standalone Engram from the same
model revision. Both hosts must use the same table variant. The launcher still
uses the original model receipt and source shards for the other weights.

`run-qwen-dual.py` is the launcher for the 5070/3060 installation with Q4_K_XL
v31 and the verified Q8_0 Engram. It submits the tail through the registered
3060 queue and starts the head after the tail confirms expert residency. The
launcher pins the expert ranking and writes an independent ranked profile for
each stage. The 5070 holds 1,880 GPU experts from layers 0–30, and the 3060
holds 2,150 GPU experts from layers 31–47. Each stage requires all of its
remaining experts in RAM and checks the layout before generation. The LocalLlama
launcher reads the local installation settings from
`runtime/strata-launcher/tunnel.json`. Each launch runs one text request. Use
`--prompt-file` for multiline input or `--smoke` for the short startup check.

### Dual-host vision API

The API loads both Qwen stages at startup and reuses the same processes for
successive requests. It uses the Q4_K_XL v31 model revision above, a verified
Q8_0 Engram, 131,072 context cells, the fixed 31/17 split, and greedy
generation. Each request resets KV, recurrent and Engram history before
processing the supplied conversation. The v31 BF16 projector encodes images
on the head host's CPU. The tail receives the position grid and boundary
activations.

1. Build both engines using the commands above and install the Python
   dependencies with `python -m pip install -r upstream/terminal/requirements.txt`
   on the head. The tail needs Python on its SSH account's PATH, CUDA runtime
   DLLs, and a Windows OpenSSH server with SFTP and a trusted ED25519 host key.
   Allow the layer bridge port on the tail from the head's address.
2. Prepare the matching model pack, shards and receipt on both hosts. Put the
   Q8_0 Engram on each host and the v31 vision encoder files on the head.
   The Engram is 54,400,261,312 bytes. Its expected SHA-256 is
   `e3d76a2747c1fe53e3420d1bb7fd9593aafd03035fee4926317db80ad5c5296a`.
   After verifying the size and hash on each host, write a `<table>.verified.json`
   containing `bytes`, `sha256` in lowercase, and the verified file's modification
   time. Use `mtime_ns` from Python's `Path.stat().st_mtime_ns` on the head and
   `mtime_ticks` from PowerShell's `LastWriteTimeUtc.Ticks` on the tail.
3. Copy [the tunnel config](examples/tunnel.example.json) and
   [the SSH config](examples/connection.example.json) into `.local/` as
   `tunnel.json` and `connection.json`. Replace the example addresses and paths.
   The head deploys the tail engine, bridge and profile over SSH. Keep the
   tail's model files in place before starting the API.

```powershell
python .\serve-qwen-dual.py --config .\.local\tunnel.json
Invoke-RestMethod http://127.0.0.1:8080/v1/models
```

The API listens on loopback and provides OpenAI-compatible chat completions,
including SSE, tool calls, and `image_url` data URLs. The model ID is
`qwen3.8-flash-next-q4-k-xl-v31-q8-0-dual-vision`. A LAN client such as OMP
can connect through a LAN relay on the head. Keep the monitor on its own port
using the command above. In a LocalLlama installation with the companion
launcher integration, select **LAN 转发 → 双机视觉 API（固定档）** on the head.

### Repository contents

Publish the bridge, worker headers, build files, upstream patches, stage
launcher, monitor, parity reference, documentation, and the upstream
[MIT notice](licenses/Strata-MIT.txt). Fetch the pinned upstream source
separately. Keep model and drafter weights, CUDA DLLs, local settings, build
outputs, and raw run logs outside Git. The sections below retain the local
experiment history and link to raw logs under the ignored `artifacts/` folder.

## Historical baselines

For the exact single-GPU setup, process roles, parameters and timing method, see
the [RTX 5070 test protocol in Chinese](SINGLE-GPU-TEST.zh-CN.md).

Open PowerShell in `D:\Strata-Tunnel`. VS Code tasks in this folder use the
same working directory. None of these tests starts an HTTP or TCP listener.

```powershell
.\run-inkling-baseline.ps1
.\run-shm-benchmark.ps1
.\run-qwen-split-parity.ps1
```

- **Model:** Strata v0.2.22, CUDA 13 Inkling engine 0.1.69. The first script
  verifies a 419 MB engine archive and a 7.76 GB Inkling-2-Mini UD-IQ1_S GGUF
  by SHA-256. It uses fixed input IDs, one GPU, one slot, greedy sampling and
  no drafting. Two independent engine runs must return the same token IDs.
  Results: [artifacts/inkling-baseline.json](artifacts/inkling-baseline.json).
- **Transport:** Requires CMake, a Windows C++17 compiler and Windows SDK.
  Two mock workers and a local forwarding process exchange random data through
  four named single-producer/single-consumer mappings. QPC measures from the
  first worker's send to receipt of its echo; payload generation and comparison
  are outside the timing. Per size: 256 warmups, then 10,000 measured and
  byte-checked round trips. Results: [artifacts/shm-baseline.json](artifacts/shm-baseline.json).

## Flash-Next same-card check

The third script uses the local IQ3_XXS v3.1 resident preset only to locate
the engine and weights and reuse its runtime settings. It does not edit the
preset. It runs CUDA engine 0.1.69 twice in sequence on GPU 0, with a 32 GiB
host expert budget (at least 40 GiB free RAM required). The second run adds
only `--layer-split 24 --split-device 0`. Both get the same raw token IDs via
stdin, with `temperature=0`. The native IQ pack requires `--spec 2` or larger;
neither run loads a drafter, and suffix and lookup proposals are disabled.

On 2026-11-27 on the RTX 5070, 14 input tokens produced **32/32 identical
output token IDs**. Each `DONE` reported zero proposed or accepted drafts. The
split engine confirmed layers 0-23 and 24-47 both ran on CUDA0. The
[parity report](artifacts/qwen-iq3-parity/20261127-061619-274/parity.json)
contains the exact inputs, both outputs and settings. Each rerun writes a new
timestamped directory with stdout and stderr from each arm.

This is a short-prompt decode check, not a speed measurement or two separate
workers. The split run reported `prefill_stages=1` and `chunk=0`; it did not
exercise a multi-stage batched prefill. See [the upstream split guide](https://github.com/Niko1221/Strata/blob/v0.2.22/docs/MULTI_GPU.md).

## Two real workers on local SHM

In `D:\Strata-Tunnel`, with the pinned `upstream` checkout and the IQ3
same-card reference above:

```powershell
.\build-shm-engine.cmd
.\run-qwen-shm-relay.ps1
```

The build needs MSVC x64, CMake/Ninja and CUDA with SM120 support. It uses
`CUDA_PATH` or the local portable CUDA 13.0.1 toolkit, applies the checked-in
[worker](patches/strata-v0.2.22-shm.patch), [cache](patches/strata-v0.2.22-shm-cache.patch),
[memory](patches/strata-v0.2.22-shm-memory.patch) and
[LAN experts](patches/strata-v0.2.22-lan-experts.patch) patches to the pinned local checkout,
and writes the engine and bridge under `artifacts`. It does not replace the
installed Strata engine. Subsequent runs only need the PowerShell command.

The launcher opens a per-run `Local\StrataTunnel-v1-<id>` namespace with four
TX/RX mappings, starts two independent `strata.exe` processes on GPU 0, and
sends one fixed-length greedy request to the head. The bridge copies frames;
it never evaluates layers. For each prompt or decode position, the head runs
layers 0-23; the tail runs 24-47, selects the next token, and returns its ID.
Both commit their local session state. The launcher checks both PIDs, the
distinct layers observed in each expert callback, the frame counts and the
output IDs against the unsplit reference. All three processes exit after the
request. Each run keeps its own stdout, stderr and report.

**Measured on 2026-11-27:** RTX 5070 12 GB, 14 prompt IDs, 32 generated IDs,
**32/32 matched**. Head PID 4560 and tail PID 15036 each observed exactly 24
layers, with 45 consecutive positions each. Bridge PID 24564 forwarded
2,304,720 activation bytes (45 x 51,216), plus one 4-byte token per position
in the reverse direction, excluding headers. See the [relay report](artifacts/qwen-shm-relay/20261127-070108-024/relay.json).

This is a serial, one-row relay, not a persistent chat service. The default
launcher keeps the original settings for comparison: global expert ranking,
full projections and full session allocation. Each worker has a 10 GiB host
expert budget; the launcher requires 28 GiB free RAM. Both still open the same
GGUF pack even when residency is limited to owned layers. No downloads,
batched worker prefill, speculative decoding or network traffic are involved.

## Optimized 5070 relay

```powershell
.\run-qwen-shm-relay.ps1 -CacheScope stage -MemoryScope stage -ExpertCacheSlots 640
```

`-CacheScope stage` restricts the existing expert ranking to the owned layers
before both VRAM fill and budgeted host residency. It does not change MoE
routing. `-MemoryScope stage` loads the range's block projections and carves
only its QSA/GDN session state; shared tensors and fixed scratch still cost
memory. The GPU slot option is a byte budget in largest-blob equivalents,
not a promise that every expert has the same size. These are opt-in settings.

Two **separate controlled experiments**, RTX 5070 only, 24/24 split, 10 GiB
expert RAM and two CPU pool workers per process, 1024 context. Each row is
the median of three fresh runs with alternating or rotated order, 14 input
IDs and 32 greedy outputs. Decode excludes load and TTFT (31 output intervals).
File MB/token is the sum of both engines' expert file-read byte counters over
those intervals, not a drive-wide I/O measurement. All outputs matched.

| Experiment and treatment | tok/s | TTFT (s) | File MB/token | Both ready, added VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Cache: global rank, 128 | 4.83 | 3.18 | 708.7 | not sampled |
| Cache: stage rank, 128 | 7.40 | 1.76 | 368.7 | not sampled |
| Memory: stage rank, full allocations, 128 | 7.46 | 1.81 | 368.7 | 10,277 |
| Memory: stage rank, trimmed allocations, 128 | 7.42 | 1.80 | 368.7 | 6,574 |
| Memory: stage rank, trimmed allocations, 640 | 9.15 | 1.54 | 256.9 | 9,169 |

In the [cache A/B](artifacts/qwen-cache-ab/20261127-081902-393/speed.json),
the combined outside-layer counts fell from 164 GPU and 5,258 host-resident
expert entries to zero. In the [allocation A/B](artifacts/qwen-memory-ab/20261127-083517-036/speed.json),
each worker held 6 QSA and 18 GDN layers instead of 12 and 36. The two workers'
canonical arenas, allocated projections and session buffers together fell by
3,707 MiB. The driver snapshot difference was 3,703 MiB; with 640 slots the
workers still used 1,108 MiB less than the full-allocation control. The file
counts and token checks run in both arms; the unused batched prefill path is
skipped in all workers in the allocation experiment.

In the separate [310-input token check](artifacts/qwen-shm-relay/20261127-085941-145/relay.json),
the optimized relay matched all 32 outputs of the [unsplit release engine](artifacts/qwen-iq3-long-parity/20261127-082315-262/parity.json)
across 341 handoffs; TTFT was 43.87 s and decode 6.31 tok/s in this single
run. Worker prompt processing is still one position at a time. These are not
two-host or long-context throughput claims.

```powershell
.\measure-qwen-speed.ps1 -CompareCacheScopes
.\measure-qwen-speed.ps1 -CompareMemoryScopes
$reference = .\run-qwen-split-parity.ps1 -LongPrompt -PassThru
.\run-qwen-shm-relay.ps1 -ReferencePath $reference -CacheScope stage -MemoryScope stage -ExpertCacheSlots 640
```

## TCP layer bridge

Build the bridge and verify both real Qwen workers over TCP on the 5070:

```powershell
.\build-shm-engine.cmd bridge-check
.\run-qwen-shm-relay.ps1 -Transport tcp-loopback -CacheScope stage -MemoryScope stage -ExpertCacheSlots 640
```

The head bridge forwards its worker's 51,216-byte activation to the tail
bridge. The tail bridge returns the tail worker's token ID. Both endpoints
check the run ID, layer boundary, position, reply type and finish handshake.
Each worker still opens only its local shared memory. Tail and head must
each run their bridge and worker in the same Windows session.

For a 5070/3060 run, `build-shm-engine.cmd sm86` builds the Ampere worker
into `artifacts/shm-engine-sm86`. Use the usual `artifacts/shm-engine`
build on the 5070. Put the same IQ3_XXS model pack, four GGUF shards and
`pack-receipt.json` on each host. Use the same expert profile and the same
unsplit parity report. The stage launcher checks the model revision and
shard sizes against that report and receipt.

Start `run-qwen-tcp-stage.py tail` on the 3060, then
`run-qwen-tcp-stage.py head` on the 5070 with the same 32-digit hex
`--run-id`. Both take `--engine`, `--bridge`, `--model-root`,
`--runtime-dir` (the CUDA DLL directory), `--profile` and `--reference`.
Set `--ip` to the tail's specific LAN IPv4 address on both ends for direct
TCP, and use the tail's printed `BRIDGE_LISTENING` port for the head's
`--port`. The default IPv4 is loopback, which can be connected using an
SSH forward. The head sends the fixed greedy request and compares token IDs
with the unsplit reference. The two stage reports record each host's GPU,
layer bounds, frame counts and byte counts.

To measure just the transport, run `strata_bridge_probe.exe tail RUN_ID`
beside a tail bridge and `strata_bridge_probe.exe head RUN_ID ROUNDS`
beside the matching head bridge. The probe checks a checksum for each
activation and prints mean, P50, P95 and P99 worker-to-worker RTT in µs.

On 2026-11-29, the direct 1 Gbps LAN run split layers 0–23 onto the 5070
and 24–47 onto the 3060. Both ends recorded 45 handoffs and 2,304,720
activation bytes. The 32 greedy outputs matched the unsplit single-GPU
reference, with 3.13 s TTFT and 7.07 tok/s in this one short run.
The separate 128-sample transport probe measured 0.629 ms P50 and
0.662 ms P95. [Generation report](artifacts/qwen-tcp-relay/e359c49062f74ee3956ebf7ed3c9fc02/relay.json)
· [Transport report](artifacts/tcp-bridge-probe/284378d7b19d43aab3852e3ce6339793/probe.json).

For full expert residency, pass `--expert-slots 2400 --resident-gib 25
--require-resident-experts` to both stages. The launcher checks the sum of
GPU and RAM expert slots against the worker's layer range and checks every
position for expert file reads. PLE keeps its file-backed configuration.
On the same 14-token input and 32-token output test, both stages read zero
expert bytes from their files and matched all 32 output IDs. The 5070 held
5.95 GiB of experts in VRAM and 16.54 GiB in RAM. The 3060 held 5.95 GiB in
VRAM and 18.40 GiB in RAM. TTFT was 6.85 s and decode was 17.85 tok/s.
[Full-residency report](artifacts/qwen-tcp-relay/8187665b9d2e4239b8d26af5a4519470/relay.json).

### Speculative decode over TCP

Use bridges and engines from the same build on both hosts. For the
Qwen3.8 Flash-Next DFlash2 Q4_0 selector pack, add
`--drafter dflash2 --spec-width 2 --draft-taps 5,15,25,35,45 --draft-conf 0.7`
to both stages and `--draft-model PACK --draft-vocab FILE` on the 5070.
For MTP, use `--drafter mtp --spec-width 2 --draft-conf 0.7` on both stages
and `--mtp-runtime DIR` on the 5070. Omit these options for the one-token
control.

The launcher enables `--spec-split` at width 2, which verifies the two
positions as separate groups. DFlash2 and MTP both matched all 128 output
IDs from the serial target on a 308-token code prompt, with zero expert
file reads on either host. The joint two-row verifier diverged at token 97
with either drafter. In one run per mode, decode measured
[18.21 tok/s without drafting](artifacts/qwen-tcp-relay/c4e21a3936834c55b1b308cc58ba5488/relay.json),
[21.78 tok/s with DFlash2](artifacts/qwen-tcp-relay/9e328b6c262846e6b390178bcd85ac26/relay.json), and
[22.10 tok/s with MTP](artifacts/qwen-tcp-relay/002a44e0db6240e0b68730d4c12b9d81/relay.json).

The 5070 runs the drafter and the first 24 target layers. It sends a window
of activations and token IDs to the 3060, which runs the final 24 target
layers and verifies the candidates against the target's greedy picks.
The two hosts commit the same prefix to their own layers' state. The 3060
returns the accepted rows' three DFlash2 taps or the MTP final residuals so
the 5070 can draft the next window. The reports include offered and accepted
draft counts, payload bytes in each direction, expert file reads, and free
VRAM at startup. Prompt ingestion still sends one position per request.

## Cold expert pool over LAN

The [expert worker](run-lan-expert-worker.py) uses the existing native CUDA
evaluator from the earlier SSH experiment. It loads the selected raw GGUF
expert slices from the 3060's local model into one CUDA allocation before
serving activations. With a LAN ownership manifest, the patched 5070 engine
excludes those experts from its RAM copy, checks that each expert has one
owner, and sends the selected entries in each routed layer to the 3060.
Results return to their original routing slots for combination on the 5070.

The v0.2.22 short serial test assigned the 5,246 lowest-ranked IQ3_XXS
experts to the 3060 (9.999 GiB). The 5070 retained 2,583 GPU slots and
reduced its pinned expert RAM from 41.88 to 31.88 GiB. Expert file reads
were zero in both treatments and PLE remained file-backed. For the
one-token input and 32 output IDs, the fully resident 5070 ran at 18.90
tok/s and the LAN pool at 5.20 tok/s. The generated IDs first differed
at position 2. [Cold-pool report](artifacts/qwen-lan-cold-experts/021709fc12774eb7b4547f2b87a8e2ab/verified.json).

## Qwen 0.1.70 primary-only check

This separate experiment uses the **installed** Windows CUDA 13 Qwen 0.1.70
from release v0.2.23 and the verified shared E: Engram. The local v0.2.22
layer-worker checkout, production preset and remote machine are not changed.
Only GPU 0 is visible. There is no HTTP listener or second GPU involved.

```powershell
.\run-qwen-split-parity.ps1 -PrimaryBaseline -PrimaryContext 8192
.\measure-qwen-speed.ps1 -ComparePrimaryKv
.\measure-qwen-speed.ps1 -ComparePrimaryKv -BeyondKvWindow
```

The 32K-context tests compare `--kv k8v4 --kv-resident 0` (all attention KV
in primary VRAM) with `--kv-resident 20480` (a GPU window and primary-host
pinned RAM). Both use the same local IQ3_XXS v3.1 model, private copy of the
expert profile, 32 GiB host expert budget, `--expert-cache 1500`, 1 GiB VRAM
reserve and 5 CPU pool workers, with drafting off. Check the `effective` fields
of each arm and the engine log; configuration alone does not establish placement.

The [310-input comparison](artifacts/qwen-primary-kv-ab-0170/20261128-190235-471/speed.json)
uses three alternating pairs, not a 32K-token prompt. The separate
[24,576-input comparison](artifacts/qwen-primary-kv-ab-0170/20261128-192146-330/speed.json)
uses one pair to exercise history beyond 20,480 positions. Only 32 greedy IDs
are generated per request. Cold starts, prefill/TTFT and decode are distinct.
None of these runs measures expert offload to a second machine.

On 2026-11-28 the 310-ID medians were 10.70 tok/s (all-VRAM KV) and 11.04
tok/s (GPU window); their ranges overlapped. On the 24,576-ID input the one
pair gave 11.96 / 13.61 tok/s and 205.44 / 202.49 s to first token, respectively.
All 32 output IDs matched within each comparison. The long windowed run logged
82.2 MiB of KV block reads from local RAM. Both arms held 1,934 primary GPU
expert slots. The local physical Ethernet adapter reported 1 Gbps; neither
end-to-end bandwidth nor RTT to the other PC was tested.

The [upstream expert-cache helper](https://github.com/Niko1221/Strata/blob/v0.2.23/docs/SECOND_GPU.md)
uses another **locally enumerated CUDA device**. The separate v0.2.22
[cold-pool experiment](#cold-expert-pool-over-lan) uses a worker on the
3060 and sends expert activations and results over TCP.

## Larger payloads

The [Qwen verifier](https://github.com/Niko1221/Strata/blob/v0.2.22/engine/include/strata/core/verify.hpp)
passes `(hc * n_embd + n_embd + hc)` floats per row. For `hc=4`, `n_embd=2560`,
this is 51,216 bytes. Two rows already exceed a 64 KiB message. The benchmark
also measures 8,192 bytes and 102,432 bytes; its 128 KiB slot is a benchmark
limit, not a proposed limit on prompt chunks or verification windows.

Longer prompts still need a batched prefill path across workers. The TCP
bridge uses one-row activation frames for serial generation and window frames
up to 1 MiB for speculative decode.
