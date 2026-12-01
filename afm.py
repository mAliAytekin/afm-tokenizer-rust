"""Turkish AFM v8. Morphological boundaries supervise SentencePiece training."""
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import sentencepiece as spm

SUFFIX_FILE = Path(__file__).resolve().parent / "data" / "suffixes.txt"
VOWELS = frozenset("aeıioöuüAEIİOÖUÜ")
WORD = re.compile(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ]+\b")


@dataclass(frozen=True)
class Config:
    vocab_size: int = 16_000
    model_type: str = "bpe"
    character_coverage: float = 0.995
    preserve_top_n: int = 500
    min_frequency: int = 75
    min_word: int = 3
    min_root: int = 3
    max_suffixes: int = 4
    min_syllabify: int = 4
    merge_limit: int = 3
    merge_shorter_than: int = 5


def clean(text: str) -> str:
    return "".join(c for c in text if (ord(c) >= 32 or c in "\n\t") and c != "\x7f")


class Morphology:
    def __init__(
        self,
        preserved: Iterable[str],
        config: Config = Config(),
        suffixes: Iterable[str] | None = None,
    ):
        self.config = config
        self.preserved = frozenset(preserved)
        if suffixes is None:
            suffixes = SUFFIX_FILE.read_text(encoding="utf8").splitlines()
        self.suffixes = frozenset(suffixes)
        if "" in self.suffixes:
            raise ValueError("Empty suffix")
        self.suffix_lengths = sorted({len(s) for s in self.suffixes}, reverse=True)

    @classmethod
    def learn(
        cls,
        texts: Iterable[str],
        config: Config = Config(),
        suffixes: Iterable[str] | None = None,
    ) -> "Morphology":
        counts = Counter()
        for text in texts:
            counts.update(WORD.findall(clean(text).lower()))
        preserved = [
            word for word, count in counts.most_common(config.preserve_top_n)
            if count >= config.min_frequency
        ]
        return cls(preserved, config, suffixes)

    def split_root(self, root: str) -> list[str]:
        cfg = self.config
        vowels = [i for i, c in enumerate(root) if c in VOWELS]
        if len(root) < cfg.min_syllabify or len(vowels) < 2:
            return [root]
        cuts = [0]
        for left, right in zip(vowels, vowels[1:]):
            consonants = right - left - 1
            cuts.append(left + max(1, min(3, consonants)))
        cuts.append(len(root))

        merged = []
        count = 0
        for start, end in zip(cuts, cuts[1:]):
            segment = root[start:end]
            can_merge = len(segment) < cfg.merge_shorter_than or segment in self.suffixes
            if 0 < count < cfg.merge_limit and can_merge:
                merged[-1] += segment
                count += 1
            else:
                merged.append(segment)
                count = 1
        return merged

    def split_core(self, core: str) -> list[str]:
        cfg = self.config
        root = core.lower()
        if len(core) < cfg.min_word or root in self.preserved or any(c.isdigit() for c in core):
            return [core]
        removed = []
        for _ in range(cfg.max_suffixes):
            for size in self.suffix_lengths:
                if len(root) - size >= cfg.min_root and root[-size:] in self.suffixes:
                    removed.append(root[-size:])
                    root = root[:-size]
                    break
            else:
                break
        return self.split_root(root) + removed[::-1]

    def split_word(self, word: str) -> list[str]:
        start, end = 0, len(word)
        while start < end and not word[start].isalnum():
            start += 1
        if start == end:
            return [word]
        while not word[end - 1].isalnum():
            end -= 1
        parts = [word[:start]] if start else []
        parts.extend(self.split_core(word[start:end]))
        if end < len(word):
            parts.append(word[end:])
        return parts


class AdaptiveFreqMorphTokenizer:
    pad_id, unk_id, sos_id, eos_id = range(4)

    def __init__(self, model_file: str | Path):
        self.model = spm.SentencePieceProcessor(model_file=str(model_file))

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        directory: str | Path,
        config: Config = Config(),
        suffixes: Iterable[str] | None = None,
        threads: int = 1,
    ) -> "AdaptiveFreqMorphTokenizer":
        texts = list(texts)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        morphology = Morphology.learn(texts, config, suffixes)
        split = lru_cache(maxsize=131072)(morphology.split_word)
        corpus = directory / "corpus.txt"
        with corpus.open("w", encoding="utf8") as out:
            for text in texts:
                pieces = (p for word in clean(text).split() for p in split(word))
                out.write(" ".join(pieces) + "\n")
        prefix = directory / "afm"
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(prefix),
            vocab_size=config.vocab_size,
            model_type=config.model_type,
            character_coverage=config.character_coverage,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            split_by_whitespace=True,
            byte_fallback=False,
            shuffle_input_sentence=False,
            num_threads=threads,
        )
        return cls(prefix.with_suffix(".model"))

    def tokenize(self, text: str) -> list[str]:
        return self.model.encode(clean(text).strip(), out_type=str)

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        ids = self.model.encode(clean(text).strip())
        return [self.sos_id, *ids, self.eos_id] if add_special else ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        ids = [i for i in ids if i not in (0, 1, 2, 3)] if skip_special else list(ids)
        return " ".join(self.model.decode(ids).split())

    def get_vocab_size(self) -> int:
        return len(self.model)
