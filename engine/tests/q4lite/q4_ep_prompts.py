"""Emit one OpenAI-compatible request per line for the exact-length EP benchmark."""
import argparse
import json
import sys
from pathlib import Path

terminal = Path(__file__).resolve().parents[3] / "terminal"
sys.path[:0] = [str(terminal), str(terminal / "tools")]
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer


def prompt(size, tokenizer, template):
    def build(repetitions, pad):
        content = (f"Archive case {size}.\n"
                   + " The archive contains reference material about clouds and rivers." * repetitions
                   + " oak" * pad
                   + "\nWrite the integers from 1 to 100 in ascending order separated by spaces. Begin immediately.")
        return [{"role": "user", "content": content}]

    def count(messages):
        text = template.render(messages, enable_thinking=False, reasoning_effort=None)
        return len(tokenizer.encode(text, parse_special=True))

    low, high = 0, size
    while low < high:
        mid = (low + high + 1) // 2
        if count(build(mid, 0)) <= size:
            low = mid
        else:
            high = mid - 1
    for pad in range(32):
        messages = build(low, pad)
        if count(messages) == size:
            return messages
    raise ValueError(f"could not construct a {size}-token chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_dir", type=Path)
    parser.add_argument("--model", default="qwen4-35b-a3b-ultra")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_hf(args.tokenizer_dir / "tokenizer.json", pre="qwen35")
    template = ChatTemplate(args.tokenizer_dir / "chat_template.jinja")
    for size in (128, 512, 2048, 4096, 8192, 16384, 32768):
        print(json.dumps({"model": args.model, "messages": prompt(size, tokenizer, template),
                          "temperature": 0, "reasoning_effort": "none", "max_tokens": 64, "stream": True}))


if __name__ == "__main__":
    main()
