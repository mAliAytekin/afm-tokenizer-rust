//! Ranked BPE over normalized UTF-8 spans. Only the two neighbors of a merge
//! can introduce a new candidate. Stale heap entries are discarded on pop.
use sentencepiece_rs::{ModelType, PieceType, SentencePieceModel};
use std::{cmp::Reverse, collections::BinaryHeap};

pub fn has_ranked_vocabulary(model: &SentencePieceModel) -> bool {
    let pieces = model.pieces();
    model.model_type() == ModelType::Bpe
        && pieces.len() >= 4
        && pieces[..4]
            .iter()
            .all(|p| matches!(p.kind, PieceType::Unknown | PieceType::Control))
        && pieces[4..].iter().all(|p| p.kind == PieceType::Normal)
        && pieces[4..]
            .windows(2)
            .all(|pair| pair[0].score > pair[1].score)
}

struct Span {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// For this vocabulary, lower normal-piece ID means higher merge priority.
pub fn encode<'a>(model: &SentencePieceModel, text: &'a str) -> Vec<(usize, &'a str)> {
    let mut spans: Vec<_> = text
        .char_indices()
        .enumerate()
        .map(|(i, (start, c))| Span {
            start,
            end: start + c.len_utf8(),
            prev: i.checked_sub(1),
            next: Some(i + 1),
        })
        .collect();
    let Some(last) = spans.last_mut() else {
        return Vec::new();
    };
    last.next = None;
    let candidate = |spans: &[Span], left: usize| {
        let right = spans[left].next?;
        let end = spans[right].end;
        let id = model.try_piece_to_id(&text[spans[left].start..end])?;
        (id >= 4).then_some(Reverse((id, left, right, end)))
    };
    let mut queue: BinaryHeap<_> = (0..spans.len())
        .filter_map(|i| candidate(&spans, i))
        .collect();
    while let Some(Reverse((_, left, right, end))) = queue.pop() {
        if spans[left].next != Some(right) || spans[right].end != end {
            continue;
        }
        let next = spans[right].next;
        spans[left].next = next;
        spans[left].end = end;
        spans[right].next = None;
        if let Some(next) = next {
            spans[next].prev = Some(left);
        }
        if let Some(prev) = spans[left].prev {
            queue.extend(candidate(&spans, prev));
        }
        queue.extend(candidate(&spans, left));
    }
    let mut output = Vec::new();
    let mut current = Some(0);
    while let Some(i) = current {
        let s = &spans[i];
        let token = &text[s.start..s.end];
        let id = model.piece_to_id(token);
        if id == model.unk_id() && output.last().is_some_and(|(prev, _)| *prev == id) {
            let (_, piece): &mut (usize, &str) = output.last_mut().unwrap();
            *piece = &text[s.start - piece.len()..s.end];
        } else {
            output.push((id, token));
        }
        current = s.next;
    }
    output
}
