#!/usr/bin/env python3
"""Evaluate the current hand-adapted scripts on a held-out seed range.

Usage:
  .runtime/venv/bin/python runtime/eval_holdout.py --start 845358 --count 128
  .runtime/venv/bin/python runtime/eval_holdout.py --start 845486 --count 128 --pre-fine-dir /tmp/penopt/backup_ckpt

The official `data/` matrix is tuned on seeds 845230-845357 (SEEDS).  This
script feeds new seeds (default 845358-845485) through the same generated
scripts / EvalPool (drop / 50 Hz / 60 s pass rule identical to run_drop) to
measure held-out generalization.  `--pre-fine-dir` optionally evaluates
pre-fine scripts (before _FINE_PHASE) from a backup directory for comparison.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import generate_hand_policies as G

CELLS = [('base', 'hand-2'), ('base', 'hand-4'), ('base', 'hand-5'),
         ('thick-base', 'hand-1'), ('thick-base', 'hand-2'), ('thick-base', 'hand-4'), ('thick-base', 'hand-5'),
         ('thick-adj', 'hand-1'), ('thick-adj', 'hand-2'), ('thick-adj', 'hand-4'), ('thick-adj', 'hand-5')]


def load_factors():
    rob = json.loads((ROOT / 'data' / 'robustness.json').read_text())
    return {h['id']: [float(f['factor']) for f in h['factors']] for h in rob['hands']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', type=int, default=845358)
    ap.add_argument('--count', type=int, default=128)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--pre-fine-dir', default='', help='optional directory with pre-fine scripts for comparison')
    ap.add_argument('--scripts-dir', default='runtime/policies', help='directory containing the scripts to evaluate (default runtime/policies)')
    ap.add_argument('--cells', default='', help='comma list config:hand; default all 11 adapted cells')
    ap.add_argument('--json', default='', help='write per-cell results JSON here')
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.count))
    F = load_factors()
    cells = [tuple(x.split(':')) for x in args.cells.split(',')] if args.cells else CELLS
    print(f'held-out seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})', flush=True)
    out = {}
    t0 = time.time()
    for cfg, hid in cells:
        name = G.script_name(cfg, hid)
        cur_dir = Path(args.scripts_dir)
        cur_dir = cur_dir if cur_dir.is_absolute() else ROOT / cur_dir
        cur_p = G.params_from_script(cur_dir / name)
        pre_path = Path(args.pre_fine_dir) / name if args.pre_fine_dir else None
        pre_p = G.params_from_script(pre_path) if pre_path and pre_path.exists() else None
        res = {}
        with G.EvalPool(cfg, hid, F[hid], workers=args.workers) as pool:
            cur = pool.eval([cur_p], seeds=seeds)[0]
            res['current'] = sum(1 for r in cur if r[1])
            if pre_p is not None:
                pre = pool.eval([pre_p], seeds=seeds)[0]
                res['pre_fine'] = sum(1 for r in pre if r[1])
        out[f'{cfg}:{hid}'] = res
        extra = f" | pre-fine {res['pre_fine']}/{len(seeds)} ({res['pre_fine']/len(seeds)*100:.1f}%)" if 'pre_fine' in res else ''
        print(f'{cfg}:{hid} held-out {res["current"]}/{len(seeds)} ({res["current"]/len(seeds)*100:.1f}%)' + extra, flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(f'done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
