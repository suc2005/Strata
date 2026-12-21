"""Regenerate only synthetic inputs. Requires Python 3.10+ and the CPU helper."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


def prompts(encode):
    def fit(s, tail, n):
        def length(text):
            return len(encode(text)) - 5

        for _ in range(10):
            diff = n - length(s + tail)
            if diff == 0:
                return s + tail
            if diff < 0:
                s = s[:int(len(s) * (n - length(tail)) / max(1, length(s))) - 30]
            else:
                s += ' x' * diff
        raise ValueError('fit')

    # The first ten match the archived HTTP generator, including its fit rule.
    lengths = [256, 512, 4096, 8192, 512, 4096, 8192, 512, 4096, 8192]
    for i, n in enumerate(lengths + [32768] * 3):
        rng = random.Random(41 + i)
        text = f'Batch {i}.\n' + ''.join(
            f'Record {j}: area {rng.randrange(9999)}, level {rng.randrange(999)}. A daily measurement.\n'
            for j in range(n // 24))
        tail = ('\nList one hundred improvements to the collection of geological and '
                'meteorological survey records. Use complete sentences.')
        yield f'survey{i:02}', n, fit(text, tail, n - 5)
    arithmetic = ''.join(f'Problem {j}: {j} + 17\n' for j in range(600))
    yield 'warm', 4224, fit(arithmetic, '\nSolve the first 100 problems in order.', 4219)


def generate(helper, model, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([helper, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def encode(text):
            data = text.encode('utf-8')
            proc.stdin.write(str(len(data)).encode() + b'\n' + data)
            proc.stdin.flush()
            ids = list(map(int, proc.stdout.readline().split()))
            if not ids:
                raise RuntimeError('tokenizer returned no IDs')
            return ids

        with (dest / 'inputs.jsonl').open('wb') as out:
            for name, n, text in prompts(encode):
                ids = encode(text)
                if len(ids) != n:
                    raise ValueError(name)
                row = dict(name=name, n=n, text_sha256=hashlib.sha256(text.encode()).hexdigest(), ids=ids)
                out.write((json.dumps(row, separators=(',', ':')) + '\n').encode())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('tokenizer failed')


if __name__ == '__main__':
    helper, model, directory = sys.argv[1:]
    generate(helper, model, Path(directory))
