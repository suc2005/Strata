"""One local --serve child per arm. Only synthetic IDs from inputs.jsonl."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

SHA = '450a89bbbab37c8b8b5226a4cf14dbdebc90e70d98a08eeb6ea8fe9f422c2b06'


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def schedule(legacy):
    if legacy:
        return ['survey%02d' % i for i in range(10)]
    return ['warm'] + ['survey%02d' % j for i in range(3)
                       for j in (2+3*i, 3+3*i, 10+i, 1+3*i)]


def read(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError('unexpected engine EOF')
    fields = line.split()
    if fields[:1] == ['ERR']:
        raise RuntimeError('engine error, check local stderr')
    return fields


def request(proc, row, limit):
    csv = ','.join(map(str, row['ids']))
    cmd = f'GEN {limit} temp=0 seed=42 {csv}\n'
    output = []
    start = time.perf_counter()
    proc.stdin.write(cmd)
    proc.stdin.flush()
    while True:
        f = read(proc)
        if f[:1] == ['T']:
            if not output:
                ttft = 1000 * (time.perf_counter() - start)
            output.append(int(f[1]))
        if f[:1] == ['DONE']:
            break
    if not output or len(f) < 9 or len(output) != int(f[1]):
        raise ValueError('empty generation or incompatible DONE record')
    n, pp, tg, reused = int(f[2]), float(f[3]), float(f[4]), int(f[8])
    if not all(math.isfinite(t) and t >= 0 for t in (pp, tg)):
        raise ValueError('invalid timing')
    valid = n == row['n'] and reused == 0 and len(output) == limit and pp > 0 and tg > 0
    digest = hashlib.sha256(','.join(map(str, output)).encode()).hexdigest()
    return dict(name=row['name'], n=n, out=len(output), finish=f[5], reused=reused,
                accepted=int(f[6]), drafted=int(f[7]), pp_ms=pp, tg_ms=tg, ttft_ms=ttft,
                pp_tps=1000*(n-reused)/pp if pp else None,
                tg_tps=1000*(len(output)-1)/tg if tg else None, valid=valid,
                output_sha256=digest, wall_ms=1000*(time.perf_counter()-start))


def run(args, inputs):
    info = {}
    with subprocess.Popen(args.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf-8', errors='replace') as proc:
        try:
            while True:
                f = read(proc)
                if f[:1] == ['INFO']:
                    info.update(x.split('=', 1) for x in f[1:] if '=' in x)
                if f[:1] == ['READY']:
                    ctx = int(f[1])
                    break
            fields = ('gpus', 'chunk', 'expert_slots', 'expert_cache_mib', 'mtp', 'images')
            emit(kind='arm', label=args.label, sha256=SHA, legacy=args.legacy,
                 ctx=ctx, depth=args.depth, info={k: info.get(k) for k in fields})
            names = schedule(args.legacy)
            limit = 96 if args.legacy else 128
            if max(inputs[k]['n'] for k in names) + limit > ctx:
                raise ValueError('insufficient context')
            if info.get('mtp') != str(int(args.depth == 2)):
                raise ValueError('check MTP status')
            rows = []
            for i, name in enumerate(names):
                result = request(proc, inputs[name], limit)
                emit(kind='request', warmup=i == 0, **result)
                if i:
                    rows.append(result)
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            if proc.wait(timeout=120):
                raise RuntimeError('nonzero engine exit')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    if not all(r['valid'] for r in rows):
        raise ValueError('incomplete generation, reuse or invalid timing, no summary')
    for n in sorted({r['n'] for r in rows}):
        stats = {}
        for metric in ['pp_tps', 'tg_tps', 'ttft_ms']:
            vals = [r[metric] for r in rows if r['n'] == n]
            if len(vals) != 3:
                raise ValueError('expected three samples')
            stats[metric] = dict(median=statistics.median(vals), low=min(vals), high=max(vals))
        emit(kind='summary', n=n, **stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--depth', required=True, type=int, choices=(0, 2))
    p.add_argument('--legacy', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.command[:1] == ['--']:
        args.command.pop(0)
    if not args.command or '--serve' not in args.command:
        p.error('supply a local --serve command after --')
    if args.legacy and args.depth:
        p.error('legacy sequence requires MTP off')
    if args.depth:
        for flag, val in [('--mtp-depth', '2'), ('--mtp-adaptive', '0')]:
            if [v for k, v in zip(args.command, args.command[1:]) if k == flag] != [val]:
                p.error(f'use {flag} {val}')
    raw = Path(__file__).with_name('inputs.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('input checksum mismatch')
    run(args, {r['name']: r for r in map(json.loads, raw.splitlines())})
