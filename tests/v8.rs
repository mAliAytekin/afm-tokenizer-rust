use afm_tokenizer::{clean, Config, Morphology, Tokenizer};
use serde_json::Value;
use std::path::Path;

#[test]
fn training_morphology_handles_case_punctuation_digits_and_chains() {
    let cfg = Config {
        preserve_top_n: 1,
        min_frequency: 1,
        ..Default::default()
    };
    let m = Morphology::learn(["ankara mücadele"].into_iter(), cfg);
    for (word, expected) in [
        ("“ANKARA!”", vec!["“", "ANKARA", "!”"]),
        ("A²LER", vec!["A²LER"]),
        ("İSTANBUL", vec!["i\u{307}stanbul"]),
        ("AⅣLER", vec!["aⅳl", "er"]),
        ("\u{345}ANKARA", vec!["\u{345}", "ANKARA"]),
        ("..", vec![".."]),
        ("", vec![""]),
        ("mücadele", vec!["müca", "de", "le"]),
        ("kitaplarımızdan", vec!["kitap", "larımız", "dan"]),
        (
            "merhabalaştıklarımızdanmışlar",
            vec!["merhaba", "laştık", "larımız", "dan", "mış", "lar"],
        ),
    ] {
        assert_eq!(m.split_word(word), expected, "{word}");
    }
    assert_eq!(clean("a\r\0b\nc\td\x7f"), "ab\nc\td");
}

#[test]
fn trained_model_reproduces_saved_notebook_examples() {
    let model = Tokenizer::open(Path::new("models/afm.model")).unwrap();
    let examples: Vec<Value> =
        serde_json::from_str(include_str!("../results/notebook-examples.json")).unwrap();
    for sample in examples {
        let text = sample["text"].as_str().unwrap();
        assert_eq!(
            serde_json::json!(model.pieces(text).unwrap()),
            sample["pieces"]
        );
    }
    assert_eq!(model.encode("\t", true).unwrap(), vec![2, 3]);
    assert_eq!(model.encode("🌍🌎", false).unwrap().last(), Some(&1));
    assert_eq!(model.decode(&[2, 1, 3], true).unwrap(), "");
}
