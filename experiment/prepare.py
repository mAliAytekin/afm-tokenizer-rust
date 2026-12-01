"""Prepare the exact notebook split from the original Hugging Face parquet."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = pq.read_table(args.parquet, columns=["text", "category"])
    rows = table.to_pylist()
    labels = [row["category"] for row in rows]
    if len(rows) != 4900 or len(set(labels)) != 7:
        raise ValueError("Expected TTC4900, 4900 articles in 7 classes")
    label_ids = {label: i for i, label in enumerate(sorted(set(labels)))}
    train, rest = train_test_split(range(len(rows)), test_size=0.3, random_state=42, stratify=labels)
    val, test = train_test_split(rest, test_size=0.5, random_state=42, stratify=[labels[i] for i in rest])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": 42, "parquet_sha256": hashlib.sha256(args.parquet.read_bytes()).hexdigest()}
    metadata = json.loads(table.schema.metadata[b"huggingface"])
    manifest["classes"] = metadata["info"]["features"]["category"]["names"]
    for name, indices in (("train", train), ("val", val), ("test", test)):
        path = args.output / f"{name}.jsonl"
        with path.open("w", encoding="utf8") as f:
            for i in indices:
                print(json.dumps(dict(row=i, label=label_ids[labels[i]], text=rows[i]["text"]),
                                 ensure_ascii=False), file=f)
        manifest[name] = {"rows": len(indices), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
