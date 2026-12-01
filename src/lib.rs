//! AFM v8: morphology shapes the training corpus. Inference uses ordinary SentencePiece.
mod bpe;
mod unicode;
use sentencepiece_rs::SentencePieceProcessor;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Command;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SUFFIXES: &str = include_str!("../data/suffixes.txt");
const VOWELS: &str = "aeıioöuüAEIİOÖUÜ";

#[derive(Clone)]
pub struct Config {
    pub vocab_size: usize,
    pub model_type: String,
    pub character_coverage: f64,
    pub preserve_top_n: usize,
    pub min_frequency: usize,
    pub min_word: usize,
    pub min_root: usize,
    pub max_suffixes: usize,
    pub min_syllabify: usize,
    pub merge_limit: usize,
    pub merge_shorter_than: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vocab_size: 16000,
            model_type: "bpe".into(),
            character_coverage: 0.995,
            preserve_top_n: 500,
            min_frequency: 75,
            min_word: 3,
            min_root: 3,
            max_suffixes: 4,
            min_syllabify: 4,
            merge_limit: 3,
            merge_shorter_than: 5,
        }
    }
}

pub fn clean(text: &str) -> String {
    text.chars()
        .filter(|&c| (c >= ' ' || c == '\n' || c == '\t') && c != '\u{7f}')
        .collect()
}

pub struct Morphology {
    config: Config,
    preserved: HashSet<String>,
    suffixes: HashSet<&'static str>,
    suffix_sizes: Vec<usize>,
}

impl Morphology {
    pub fn learn<'a>(texts: impl Iterator<Item = &'a str>, config: Config) -> Self {
        // Counter.most_common breaks frequency ties in first-occurrence order.
        let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
        for text in texts {
            let lower = clean(text).to_lowercase();
            for word in lower.split(|c: char| !unicode::is_alnum(c) && c != '_') {
                if word.is_empty()
                    || !word
                        .chars()
                        .all(|c| c.is_ascii_alphabetic() || "çğıöşü".contains(c))
                {
                    continue;
                }
                let order = counts.len();
                counts.entry(word.to_owned()).or_insert((0, order)).0 += 1;
            }
        }
        let mut words: Vec<_> = counts.into_iter().collect();
        words.sort_unstable_by_key(|(_, (count, first))| (std::cmp::Reverse(*count), *first));
        let preserved = words
            .into_iter()
            .take(config.preserve_top_n)
            .filter(|(_, (n, _))| *n >= config.min_frequency)
            .map(|(w, _)| w)
            .collect();
        let suffixes: HashSet<_> = SUFFIXES.lines().collect();
        let mut suffix_sizes: Vec<_> = suffixes.iter().map(|s| s.chars().count()).collect();
        suffix_sizes.sort_unstable_by(|a, b| b.cmp(a));
        suffix_sizes.dedup();
        Self {
            config,
            preserved,
            suffixes,
            suffix_sizes,
        }
    }

    fn split_root(&self, root: &str) -> Vec<String> {
        let letters: Vec<_> = root.chars().collect();
        let vowels: Vec<_> = letters
            .iter()
            .enumerate()
            .filter(|(_, c)| VOWELS.contains(**c))
            .map(|(i, _)| i)
            .collect();
        if letters.len() < self.config.min_syllabify || vowels.len() < 2 {
            return vec![root.to_owned()];
        }
        let cuts = vowels
            .windows(2)
            .map(|v| v[0] + (v[1] - v[0] - 1).clamp(1, 3));
        let mut result: Vec<String> = Vec::new();
        let (mut start, mut count) = (0, 0);
        for end in cuts.chain(std::iter::once(letters.len())) {
            let seg: String = letters[start..end].iter().collect();
            if count > 0
                && count < self.config.merge_limit
                && (end - start < self.config.merge_shorter_than
                    || self.suffixes.contains(seg.as_str()))
            {
                result.last_mut().unwrap().push_str(&seg);
                count += 1;
            } else {
                result.push(seg);
                count = 1;
            }
            start = end;
        }
        result
    }

    pub fn split_word(&self, word: &str) -> Vec<String> {
        let Some(start) = word.find(unicode::is_alnum) else {
            return vec![word.to_owned()];
        };
        let core = word[start..].trim_end_matches(|c: char| !unicode::is_alnum(c));
        let mut parts = Vec::new();
        if start > 0 {
            parts.push(word[..start].to_owned());
        }
        let lower = core.to_lowercase();
        if core.chars().count() < self.config.min_word
            || self.preserved.contains(&lower)
            || core.chars().any(unicode::is_digit)
        {
            parts.push(core.to_owned());
        } else {
            let bounds: Vec<_> = lower
                .char_indices()
                .map(|(i, _)| i)
                .chain(std::iter::once(lower.len()))
                .collect();
            let mut end = bounds.len() - 1;
            let mut removed = Vec::new();
            for _ in 0..self.config.max_suffixes {
                let Some(&size) = self.suffix_sizes.iter().find(|&&size| {
                    end >= self.config.min_root + size
                        && self
                            .suffixes
                            .contains(&lower[bounds[end - size]..bounds[end]])
                }) else {
                    break;
                };
                removed.push(lower[bounds[end - size]..bounds[end]].to_owned());
                end -= size;
            }
            parts.extend(self.split_root(&lower[..bounds[end]]));
            parts.extend(removed.into_iter().rev());
        }
        let tail = &word[start + core.len()..];
        if !tail.is_empty() {
            parts.push(tail.to_owned());
        }
        parts
    }
}

pub struct Tokenizer {
    processor: SentencePieceProcessor,
    ranked_bpe: bool,
}
impl Tokenizer {
    pub fn train(texts: &[String], directory: &Path, cfg: Config, threads: usize) -> Result<Self> {
        fs::create_dir_all(directory)?;
        let morph = Morphology::learn(texts.iter().map(String::as_str), cfg.clone());
        let corpus = directory.join("corpus.txt");
        let mut writer = BufWriter::new(File::create(&corpus)?);
        let mut cache = HashMap::<String, String>::new();
        for text in texts {
            let cleaned = clean(text);
            for (i, word) in cleaned.split_whitespace().enumerate() {
                if i != 0 {
                    write!(writer, " ")?;
                }
                let parts = cache
                    .entry(word.to_owned())
                    .or_insert_with(|| morph.split_word(word).join(" "));
                write!(writer, "{parts}")?;
            }
            writeln!(writer)?;
        }
        writer.flush()?;
        let status = Command::new("spm_train")
            .arg(format!("--input={}", corpus.display()))
            .arg(format!(
                "--model_prefix={}",
                directory.join("afm").display()
            ))
            .arg(format!("--vocab_size={}", cfg.vocab_size))
            .arg(format!("--model_type={}", cfg.model_type))
            .arg(format!("--character_coverage={}", cfg.character_coverage))
            .args([
                "--pad_id=0",
                "--unk_id=1",
                "--bos_id=2",
                "--eos_id=3",
                "--split_by_whitespace=true",
                "--byte_fallback=false",
                "--shuffle_input_sentence=false",
            ])
            .arg(format!("--num_threads={threads}"))
            .status()?;
        if !status.success() {
            return Err(format!("spm_train: {status}").into());
        }
        Self::open(&directory.join("afm.model"))
    }
    pub fn open(path: &Path) -> Result<Self> {
        let processor = SentencePieceProcessor::open(path)?;
        if (
            processor.pad_id(),
            processor.unk_id(),
            processor.bos_id(),
            processor.eos_id(),
        ) != (Some(0), 1, Some(2), Some(3))
        {
            return Err("Expected AFM special IDs 0,1,2,3".into());
        }
        let ranked_bpe = bpe::has_ranked_vocabulary(processor.model());
        Ok(Self {
            processor,
            ranked_bpe,
        })
    }
    pub fn vocab_size(&self) -> usize {
        self.processor.model().vocab_size()
    }
    pub fn pieces(&self, text: &str) -> Result<Vec<String>> {
        let cleaned = clean(text);
        let input = cleaned.trim();
        if input.is_empty() {
            return Ok(Vec::new());
        }
        if self.ranked_bpe {
            let normalized = self.processor.normalize(input)?;
            return Ok(bpe::encode(self.processor.model(), &normalized)
                .into_iter()
                .map(|(_, s)| s.to_owned())
                .collect());
        }
        Ok(self.processor.encode(input)?)
    }
    pub fn encode(&self, text: &str, special: bool) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        if special {
            ids.push(2);
        }
        let cleaned = clean(text);
        if self.ranked_bpe {
            let normalized = self.processor.normalize(cleaned.trim())?;
            ids.extend(
                bpe::encode(self.processor.model(), &normalized)
                    .into_iter()
                    .map(|(id, _)| id),
            );
        } else {
            ids.extend(self.processor.encode_to_ids(cleaned.trim())?);
        }
        if special {
            ids.push(3);
        }
        Ok(ids)
    }
    pub fn decode(&self, ids: &[usize], skip_special: bool) -> Result<String> {
        let ids: Vec<_> = ids
            .iter()
            .copied()
            .filter(|i| !skip_special || *i > 3)
            .collect();
        if ids.is_empty() {
            return Ok(String::new());
        }
        Ok(self
            .processor
            .decode_ids(&ids)?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "))
    }
}
