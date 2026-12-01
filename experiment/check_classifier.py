"""Score saved Rust checkpoints with the v8 PyTorch architecture on CPU."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn


class ReferenceClassifier(nn.Module):
    """The notebook's inference path, using PyTorch's own multi-head attention."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16_000, 256, padding_idx=0)
        self.lstm = nn.LSTM(256, 128, num_layers=2, bidirectional=True,
                            dropout=0.35, batch_first=True)
        self.attention = nn.MultiheadAttention(256, 8, dropout=0.35, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.35), nn.Linear(64, 7),
        )

    def forward(self, ids):
        mask = ids.ne(0)
        h, _ = self.lstm(self.embedding(ids))
        attn, _ = self.attention(h, h, h, key_padding_mask=~mask)
        pooled = (self.norm1(h + attn) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.classifier(self.norm2(pooled))

    def load_rust_weights(self, path):
        names = {"attention_out":"attention.out_proj", "head0":"classifier.0",
                 "head1":"classifier.3", "head2":"classifier.6"}
        weights = {}
        for key, tensor in torch.jit.load(str(path), map_location="cpu").state_dict().items():
            layer, param = key.split("|")
            weights[f"{names.get(layer, layer)}.{param}"] = tensor
        self.load_state_dict(weights, strict=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_ids", type=Path)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("checkpoints", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.test_ids.open(encoding="utf8")]
    saved = json.loads((args.run_directory / "predictions.json").read_text())
    if [r["row"] for r in rows] != [r["row"] for r in saved]:
        raise ValueError("Test rows do not match")
    ids = torch.tensor([(r["ids"][:512] + [0]*512)[:512] for r in rows])
    torch.set_num_threads(3)
    model = ReferenceClassifier().eval()
    report = {"documents":len(rows), "parameters":sum(p.numel() for p in model.parameters())}
    for name, key in (("stopping","stopping"), ("best","best_validation")):
        model.load_rust_weights(args.checkpoints / f"{name}.ot")
        predictions = torch.cat([model(batch).argmax(-1) for batch in ids.split(16)]).tolist()
        matches = sum(pred == row[key] for pred, row in zip(predictions,saved,strict=True))
        report[f"{key}_same_predictions"] = matches
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
