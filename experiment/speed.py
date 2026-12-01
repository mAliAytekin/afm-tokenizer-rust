"""Single-thread encode timing on the same model/documents, excluding file I/O."""
import argparse
import json
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

from afm import AdaptiveFreqMorphTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("articles", type=Path)
    args = parser.parse_args()
    texts = [json.loads(line)["text"] for line in args.articles.open(encoding="utf8")]
    tok = AdaptiveFreqMorphTokenizer(args.model)
    seconds = []
    for run in range(6):
        start = perf_counter()
        count = sum(len(tok.encode(text, add_special=False)) for text in texts)
        elapsed = perf_counter() - start
        if run:
            seconds.append(elapsed)
    rust = json.loads(subprocess.check_output([
        "target/release/afm-tokenizer", "speed", args.model, args.articles,
    ]))
    if rust["tokens"] != count:
        raise ValueError("Token counts differ")
    report = {"documents":len(texts), "tokens":count, "warmups":1, "measured_passes":5}
    for name, times in (("python", seconds), ("rust", rust["seconds"])):
        median = statistics.median(times)
        report[name] = {"seconds": times, "median_seconds":median, "tokens_per_second":count/median}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
