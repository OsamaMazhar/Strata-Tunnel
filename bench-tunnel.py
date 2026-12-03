"""Time prefill and decode of a resident two-host split at several prompt lengths.

  python bench-tunnel.py --sizes 2048,125000 --set '{"context": 131072}'

Each prompt is the upstream README repeated to the requested length, followed by a one-sentence summary request.
On a Windows head run it in the logged-on user's session (e.g. a scheduled task), like the server.
"""
from pathlib import Path
import argparse, json, time
import tunnel_config as tc
from resident_cluster import Cluster, DUAL

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--config', default='.local/tunnel.json')
ap.add_argument('--set', default='{}', help='JSON overrides applied to the config')
ap.add_argument('--sizes', default='512,2048,3900', help='comma-separated prompt lengths in tokens')
ap.add_argument('--gen', type=int, default=64, help='tokens to generate per prompt')
args = ap.parse_args()

root = Path.cwd()
raw = tc.read_json(root / args.config)
raw.update(json.loads(args.set))
configuration = tc.resolve_tunnel_config(raw)
tokenizer, vocab, template = DUAL['load_tokenizer'](configuration['head']['model_root'])
base = tokenizer.encode((root / 'upstream' / 'README.md').read_text(encoding='utf-8', errors='ignore'), parse_special=False)
stop = {vocab['<|im_end|>'], vocab['<|endoftext|>']}   # an empty stop set is rejected by the worker
print('context', configuration['context'], 'cut', configuration['cut'], 'prefill_batch', configuration['prefill_batch'],
      'head_experts', configuration['head_experts'], 'tail_experts', configuration['tail_experts'], flush=True)
cluster = Cluster(configuration)
print('Run logs:', cluster.folder, flush=True)
try:
    t0 = time.time(); cluster.start(); print(f'load {time.time() - t0:.0f}s', flush=True)
    for n in [int(x) for x in args.sizes.split(',')]:
        body = (base * (n // len(base) + 1))[:n]
        text = f'[run {n} {time.time()}] ' + tokenizer.decode(body) + '\n\nSummarize the text above in one sentence.'
        ids = tokenizer.encode(template.render([{'role': 'user', 'content': text}], enable_thinking=False,
                                               reasoning_effort='medium'), parse_special=True)
        tokens = []
        r = cluster.generate(DUAL['make_workload'](configuration, ids, args.gen, stop), tokens.append)
        pp = r['prompt_tokens'] / (r['prompt_ms'] / 1000); tg = r['generated'] / (r['decode_ms'] / 1000)
        print(f"BENCH ctx={configuration['context']} prompt={r['prompt_tokens']} prefill={pp:.1f} tok/s "
              f"({r['prompt_ms'] / 1000:.1f}s) gen={r['generated']} decode={tg:.2f} tok/s "
              f"head_pf_ms={r['head_prefill_compute_ms']} tail_pf_ms={r['tail_prefill_compute_ms']} "
              f"file_bytes={r['expert_file_bytes']} batches={r['prefill_batches']}", flush=True)
        print('TEXT:', tokenizer.decode(tokens)[:300].replace('\n', ' '), flush=True)
finally:
    cluster.close()
