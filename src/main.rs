use afm_tokenizer::{Config, Result, Tokenizer};
use serde::Deserialize;
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Article {
    text: String,
    row: usize,
    label: usize,
}

fn articles(path: &str) -> Result<Vec<Article>> {
    BufReader::new(File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 {
        0.0
    } else {
        a as f64 / b as f64
    }
}

fn export(tok: &Tokenizer, articles: &[Article], output: &Path) -> Result<()> {
    let mut writer = BufWriter::new(File::create(output)?);
    let (mut chars, mut words, mut tokens, mut unknown) = (0, 0, 0, 0);
    let measured = articles.len().min(3000);
    for (i, article) in articles.iter().enumerate() {
        let ids = tok.encode(&article.text, true)?;
        if i < measured {
            chars += article.text.chars().count();
            // Python str.split includes these four additional C0 separators.
            words += article
                .text
                .split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
                .filter(|s| !s.is_empty())
                .count();
            tokens += ids.len() - 2;
            unknown += ids.iter().filter(|&&id| id == 1).count();
        }
        let row = json!({"row": article.row, "label": article.label, "ids": ids});
        serde_json::to_writer(&mut writer, &row)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    let metrics = json!({
        "documents": measured, "vocab_size": tok.vocab_size(), "chars": chars,
        "words": words, "tokens": tokens, "unknown": unknown,
        "fertility": ratio(tokens, words), "compression": ratio(chars, tokens),
        "unk_rate": ratio(unknown, tokens),
    });
    println!("{metrics}");
    Ok(())
}

// Time the public encode API after JSON parsing and model loading.
fn speed(tok: &Tokenizer, articles: &[Article]) -> Result<()> {
    let mut seconds = Vec::new();
    let mut tokens = 0;
    for pass in 0..6 {
        let start = std::time::Instant::now();
        tokens = 0;
        for article in articles {
            tokens += tok.encode(&article.text, false)?.len();
        }
        let elapsed = start.elapsed().as_secs_f64();
        if pass > 0 {
            seconds.push(elapsed);
        }
    }
    println!("{}", json!({"tokens": tokens, "seconds": seconds}));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, input, dir] if cmd == "train" => {
            let texts = articles(input)?
                .into_iter()
                .map(|r| r.text)
                .collect::<Vec<_>>();
            Tokenizer::train(&texts, Path::new(dir), Config::default(), 1)?;
        }
        [cmd, model, text] if cmd == "tokenize" => {
            let tok = Tokenizer::open(Path::new(model))?;
            let ids = tok.encode(text, true)?;
            let output = json!({
                "pieces": tok.pieces(text)?,
                "decoded": tok.decode(&ids, true)?,
                "ids": ids,
            });
            println!("{output}");
        }
        [cmd, model, input] if cmd == "speed" => {
            speed(&Tokenizer::open(Path::new(model))?, &articles(input)?)?;
        }
        [cmd, model, input, out] if cmd == "export" => {
            export(
                &Tokenizer::open(Path::new(model))?,
                &articles(input)?,
                Path::new(out),
            )?;
        }
        _ => {
            return Err("Usage: afm-tokenizer train SPLIT.jsonl DIRECTORY | tokenize MODEL TEXT | export MODEL SPLIT.jsonl IDS.jsonl | speed MODEL SPLIT.jsonl".into());
        }
    }
    Ok(())
}
