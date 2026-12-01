"""Train Python independently and compare Rust artifacts and IDs, including BOS/EOS."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from afm import AdaptiveFreqMorphTokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work
    data = work / "data"
    texts = [json.loads(line)["text"] for line in (data / "train.jsonl").open(encoding="utf8")]
    start = perf_counter()
    tok = AdaptiveFreqMorphTokenizer.train(texts, work / "python")
    report = {"python_train_seconds": perf_counter()-start}
    for name in ("corpus.txt", "afm.vocab"):
        digest = sha(work / "python" / name)
        if digest != sha(work / "rust" / name):
            raise ValueError(f"Training artifact differs: {name}")
        report[name] = digest
    split_report = {}
    for name in ("train", "val", "test"):
        docs = tokens = 0
        with (data / f"{name}.jsonl").open(encoding="utf8") as raw, (work / f"{name}.ids").open(encoding="utf8") as encoded:
            for a, b in zip(raw, encoded, strict=True):
                row, saved = json.loads(a), json.loads(b)
                ids = tok.encode(row["text"])
                if (saved["row"],saved["label"],saved["ids"]) != (row["row"],row["label"],ids):
                    raise ValueError(f"Mismatch on {name}, row {row['row']}")
                docs += 1
                tokens += len(ids)-2
        split_report[name] = {"identical_documents":docs, "identical_token_ids_excluding_bos_eos":tokens}
    report["parity"] = split_report
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
