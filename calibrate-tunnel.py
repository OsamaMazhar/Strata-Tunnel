"""Calibrate a resident two-host Strata-Tunnel split (any head/tail OS), Strata --calibrate style.

Strata's own setup.py --calibrate times a single-host server, so it cannot see the tunnel. This script restarts the
resident cluster once per candidate placement, times one fixed request (a prompt of --prompt tokens plus --gen generated
tokens), and keeps a candidate only when it is more than --min-gain faster than the current config. With --apply the winner's
keys are written back to the tunnel config, with a backup.

Knobs swept (the ones that matter with every expert resident, deterministic mode and drafting off):
  cut            layers on the head; more layers on the faster card helps until its RAM / Windows commit runs out
  prefill_batch  prompt rows per tunnel handoff; must fit the tail's VRAM (the engine falls back and the worker exits if not)
  head_experts / tail_experts   VRAM cache slots; the rest of each stage's experts go to pinned RAM
Not swept: pool workers, pcie-frac, adapt-* (inactive when every expert is resident), drafting (no Gyro DFlash2 draft model).

Run from the Strata-Tunnel checkout on the head (it needs resident_cluster.py). On a Windows head run it the same way
as the server: in the logged-on user's session (e.g. a scheduled task), not over an OpenSSH session. Examples:
  python calibrate-tunnel.py                      # default candidate list around the current config, report only
  python calibrate-tunnel.py --apply              # ... and write the winner
  python calibrate-tunnel.py --plan plan.json     # your own list: [{"cut": 25, "head_experts": 6800}, ...]
  python calibrate-tunnel.py --set '{"context": 131072, "tail_experts": 1900}' --prompt 8192 --repeats 2
"""
from pathlib import Path
import argparse, datetime, json, math, shutil, time, traceback

import tunnel_config as tc
from resident_cluster import Cluster, DUAL

EXPERT_BYTES = 1_049_600          # one expert's bytes (--expert-bytes); default: Gyro-S TQK6 gate/up + TQK7 down
RAM_MARGIN_GIB = 0.15             # slack on top of the exact pinned need


def ram_gib(owned, vram_slots):
    """Pinned RAM (whole GiB: tunnel_config only takes integers) for the experts a stage owns but does not keep in VRAM.
    The engine clamps a budget above the host's available RAM, so rounding up never over-commits."""
    return math.ceil(max(0, owned - vram_slots) * EXPERT_BYTES / 2**30 + RAM_MARGIN_GIB)


def placed(base, cand):
    """base config + candidate keys, with head_ram_gib / tail_ram_gib derived from the cut and the VRAM slots."""
    c = {**base, **cand}
    layers, per = c['model']['layers'], c['model']['experts_per_layer']
    if 'head_ram_gib' not in cand:
        c['head_ram_gib'] = ram_gib(c['cut'] * per, c['head_experts'])
    if 'tail_ram_gib' not in cand:
        c['tail_ram_gib'] = ram_gib((layers - c['cut']) * per, c['tail_experts'])
    return c


def default_plan(base):
    cut, he, te = base['cut'], base['head_experts'], base['tail_experts']
    return [
        {},                                                   # the current config (the baseline every gain is measured against)
        {'prefill_batch': 256},
        {'prefill_batch': 384},
        {'cut': cut + 1, 'head_experts': he + 300},           # one layer to the faster head card
        {'cut': cut + 2, 'head_experts': he + 600},
        {'cut': cut - 1},                                     # control: one layer to the tail
        {'tail_experts': te - 300},                           # VRAM headroom on the tail (prefill buffers) vs. its hit path
    ]


def measure(cfg, args, tokenizer, vocab, template, base_ids):
    configuration = tc.resolve_tunnel_config(cfg)
    cluster = Cluster(configuration)
    t0 = time.time()
    try:
        cluster.start()
        load_s = time.time() - t0
        runs = []
        for i in range(args.repeats + 1):                    # the first request (short) warms the engines and is not scored
            n = args.prompt if i else args.warmup_prompt
            body = (base_ids * (n // len(base_ids) + 1))[:n]
            text = f'[cal {i} {time.time()}] ' + tokenizer.decode(body) + '\n\nSummarize the text above in one sentence.'
            ids = tokenizer.encode(template.render([{'role': 'user', 'content': text}], enable_thinking=False,
                                                   reasoning_effort='medium'), parse_special=True)
            # (an empty stop set is rejected by the worker: "Expected a nonnegative integer"; decode speed is per generated token anyway)
            work = DUAL['make_workload'](configuration, ids, args.gen, {vocab['<|im_end|>'], vocab['<|endoftext|>']})
            tokens = []
            r = cluster.generate(work, tokens.append)
            if i:
                runs.append(r)
        pf = sum(r['prompt_ms'] for r in runs) / len(runs) / 1000
        dc = sum(r['decode_ms'] for r in runs) / len(runs) / 1000
        n_gen = sum(r['generated'] for r in runs) / len(runs)
        return {'ok': True, 'load_s': round(load_s, 1), 'prefill_tok_s': round(args.prompt / pf, 1),
                'decode_tok_s': round(n_gen / dc, 2), 'request_s': round(pf + dc, 2),
                'file_bytes': max(r['expert_file_bytes'] for r in runs), 'logs': str(cluster.folder)}
    except Exception as e:                                     # a placement that does not fit is a result, not a crash
        return {'ok': False, 'error': f'{type(e).__name__}: {str(e)[-400:]}', 'logs': str(cluster.folder)}
    finally:
        cluster.close()


def main():
    global EXPERT_BYTES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='.local/tunnel.json')
    ap.add_argument('--expert-bytes', type=int, default=EXPERT_BYTES,
                    help='bytes of one expert (gate+up+down); sizes the pinned-RAM budgets')
    ap.add_argument('--plan', help='JSON list of candidate overrides (default: a list around the current config)')
    ap.add_argument('--set', default='{}', help='JSON overrides applied to the config before anything else (e.g. a 64K '
                    'context with its KV-sized expert split); the baseline candidate {} is this config')
    ap.add_argument('--label', default='', help='added to the results file name')
    ap.add_argument('--prompt', type=int, default=2048, help='prompt tokens per timed request')
    ap.add_argument('--warmup-prompt', type=int, default=512, help='prompt tokens of the unscored warm-up request')
    ap.add_argument('--gen', type=int, default=128, help='generated tokens per timed request')
    ap.add_argument('--repeats', type=int, default=1, help='timed requests per candidate (after one warm-up)')
    ap.add_argument('--min-gain', type=float, default=0.03, help='a candidate must beat the baseline by this much')
    ap.add_argument('--apply', action='store_true', help='write the winner into --config (backup kept)')
    args = ap.parse_args()
    EXPERT_BYTES = args.expert_bytes

    root = Path.cwd()
    cfg_path = root / args.config
    base = tc.read_json(cfg_path)
    base.update(json.loads(args.set))
    plan = json.loads(Path(args.plan).read_text()) if args.plan else default_plan(base)
    if plan[0] != {}:
        plan.insert(0, {})                                    # always measure the baseline first
    configuration = tc.resolve_tunnel_config(base)
    tokenizer, vocab, template = DUAL['load_tokenizer'](configuration['head']['model_root'])
    base_ids = tokenizer.encode((root / 'upstream' / 'README.md').read_text(encoding='utf-8', errors='ignore'),
                                parse_special=False)

    results = []
    for cand in plan:
        cfg = placed(base, cand)
        keys = {k: cfg[k] for k in ('context', 'cut', 'prefill_batch', 'head_experts', 'tail_experts', 'head_ram_gib',
                                    'tail_ram_gib', 'ram_headroom_gib')}
        print('CANDIDATE', json.dumps(cand), '->', json.dumps(keys), flush=True)
        m = measure(cfg, args, tokenizer, vocab, template, base_ids)
        results.append({'candidate': cand, 'placement': keys, **m})
        print('RESULT', json.dumps(results[-1]), flush=True)

    baseline = results[0]
    if not baseline['ok']:
        raise SystemExit('the current config did not run; fix it before calibrating: ' + baseline['error'])
    best = baseline
    for r in results[1:]:
        if r['ok'] and r['request_s'] < best['request_s'] * (1 - args.min_gain):
            best = r
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    out = cfg_path.parent / f'calibration-{args.label + "-" if args.label else ""}{stamp}.json'
    out.write_text(json.dumps({'set': json.loads(args.set), 'prompt': args.prompt, 'gen': args.gen, 'repeats': args.repeats,
                               'results': results, 'best': best}, indent=2))
    print(f"BEST {json.dumps(best['placement'])}: {best['request_s']} s per request "
          f"(baseline {baseline['request_s']} s), prefill {best['prefill_tok_s']} tok/s, decode {best['decode_tok_s']} tok/s", flush=True)
    print('results:', out, flush=True)
    if args.apply and best is not baseline:
        shutil.copy2(cfg_path, cfg_path.with_name(cfg_path.name + f'.pre-calibration-{stamp}'))
        tc_cfg = {**base, **best['placement']}
        cfg_path.write_text(json.dumps(tc_cfg, indent=4))
        print('applied to', cfg_path, flush=True)
    elif args.apply:
        print('the current config is already the fastest (within --min-gain); nothing changed', flush=True)


if __name__ == '__main__':
    main()
