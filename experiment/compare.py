"""Check recorded test predictions and summarize the five repeated TTC4900 runs."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Thesis pp. 37, 39 (tables 4.1, 4.2). All rates are fractions.
THESIS = dict(vocab_size=16000, fertility=1.85, compression=3.70, unk_rate=0.0175,
              accuracy=0.8952, f1_macro=0.8951)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("test_jsonl", type=Path)
    args = parser.parse_args()
    test = [json.loads(line) for line in args.test_jsonl.open(encoding="utf8")]
    y = [r["label"] for r in test]
    runs = []
    for repetition in range(1, 6):
        run = args.results / f"run-{repetition}"
        report = load(run / "classifier.json")
        saved = load(run / "predictions.json")
        if len(test) != 735 or [r["row"] for r in saved] != [r["row"] for r in test]:
            raise ValueError(f"Unexpected test set in {run}")
        for checkpoint, key in (("stopping_epoch_test", "stopping"), ("best_validation_test", "best_validation")):
            pred = [r[key] for r in saved]
            measures = dict(accuracy=accuracy_score(y,pred), f1_macro=f1_score(y,pred,average="macro"),
                            f1_weighted=f1_score(y,pred,average="weighted"))
            for metric, value in measures.items():
                if not isclose(value, report[checkpoint][metric], abs_tol=1e-12):
                    raise ValueError(f"{run} {checkpoint} {metric} mismatch")
            if confusion_matrix(y, pred).tolist() != report[checkpoint]["confusion_matrix"]:
                raise ValueError(f"{run} {checkpoint} confusion matrix mismatch")
        runs.append(report)

    def summarize(values):
        return {"mean":mean(values), "sample_sd":stdev(values), "min":min(values), "max":max(values)}

    result = {"thesis":THESIS, "v8_saved":{**THESIS, "compression":3.98}, "runs":len(runs)}
    for ckpt in ("stopping_epoch_test", "best_validation_test"):
        result[ckpt] = {m:summarize([r[ckpt][m] for r in runs]) for m in ("accuracy","f1_macro","f1_weighted")}
    result["train_seconds"] = summarize([r["train_seconds"] for r in runs])
    tokenizer = load(args.results / "train-tokenizer.json")
    primary = {m:result["stopping_epoch_test"][m]["mean"] for m in ("accuracy","f1_macro")}
    result["rust_minus_thesis"] = {m:(primary[m] if m in primary else tokenizer[m])-ref for m,ref in THESIS.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
