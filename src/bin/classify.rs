//! TTC4900 BiLSTM + eight-head attention benchmark, using LibTorch from Rust.
use afm_tokenizer::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::Path,
    time::Instant,
};
use tch::{
    nn::{self, Init, OptimizerConfig},
    no_grad, Device, Kind, Tensor,
};

const LENGTH: usize = 512;
const BATCH: usize = 16;
const EPOCHS: usize = 15;
const DROPOUT: f64 = 0.35;
const CLASSES: usize = 7;

#[derive(Deserialize)]
struct Example {
    row: usize,
    label: i64,
    ids: Vec<i64>,
}

struct Data {
    ids: Tensor,
    labels: Tensor,
    rows: Vec<usize>,
    counts: [usize; CLASSES],
}
impl Data {
    fn load(path: &Path, device: Device) -> Result<Self> {
        let (mut ids, mut labels, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        let mut counts = [0; CLASSES];
        for line in BufReader::new(File::open(path)?).lines() {
            let mut r: Example = serde_json::from_str(&line?)?;
            if !(0..CLASSES as i64).contains(&r.label) || r.ids.first() != Some(&2) {
                return Err("Invalid TTC4900 example".into());
            }
            r.ids.resize(LENGTH, 0);
            ids.extend(r.ids);
            labels.push(r.label);
            counts[r.label as usize] += 1;
            rows.push(r.row);
        }
        Ok(Self {
            ids: Tensor::from_slice(&ids)
                .view([-1, LENGTH as i64])
                .to(device),
            labels: Tensor::from_slice(&labels).to(device),
            rows,
            counts,
        })
    }
}

fn uniform(bound: f64) -> Init {
    Init::Uniform {
        lo: -bound,
        up: bound,
    }
}
fn linear(p: nn::Path, input: i64, output: i64) -> nn::Linear {
    let init = uniform(1.0 / (input as f64).sqrt());
    let ws = p.var("weight", &[output, input], init);
    let bs = p.var("bias", &[output], init);
    nn::Linear { ws, bs: Some(bs) }
}
struct Network {
    embed: nn::Embedding,
    recurrent: Vec<Tensor>,
    qkv: nn::Linear,
    projection: nn::Linear,
    norm: nn::LayerNorm,
    pooled_norm: nn::LayerNorm,
    head: Vec<nn::Linear>,
}
impl Network {
    fn new(p: nn::Path) -> Self {
        let embed = nn::embedding(
            &p / "embedding",
            16000,
            256,
            nn::EmbeddingConfig {
                padding_idx: 0,
                ..Default::default()
            },
        );
        no_grad(|| {
            let _ = embed.ws.get(0).zero_();
        });
        let mut recurrent = Vec::new();
        let lstm = &p / "lstm";
        for layer in 0..2 {
            for direction in ["", "_reverse"] {
                for (name, shape) in [
                    ("weight_ih", vec![512, 256]),
                    ("weight_hh", vec![512, 128]),
                    ("bias_ih", vec![512]),
                    ("bias_hh", vec![512]),
                ] {
                    recurrent.push(lstm.var(
                        &format!("{name}_l{layer}{direction}"),
                        &shape,
                        uniform(1.0 / 128.0_f64.sqrt()),
                    ));
                }
            }
        }
        let mut projection = linear(&p / "attention_out", 256, 256);
        let attn = &p / "attention";
        let qkv = nn::Linear {
            ws: attn.var(
                "in_proj_weight",
                &[768, 256],
                uniform((6.0_f64 / 1024.).sqrt()),
            ),
            bs: Some(attn.zeros("in_proj_bias", &[768])),
        };
        no_grad(|| {
            let _ = projection.bs.as_mut().unwrap().zero_();
        });
        Self {
            embed,
            recurrent,
            qkv,
            projection,
            norm: nn::layer_norm(&p / "norm1", vec![256], Default::default()),
            pooled_norm: nn::layer_norm(&p / "norm2", vec![256], Default::default()),
            head: vec![
                linear(&p / "head0", 256, 128),
                linear(&p / "head1", 128, 64),
                linear(&p / "head2", 64, 7),
            ],
        }
    }
    fn forward(&self, ids: &Tensor, train: bool) -> Tensor {
        let (batch, len) = ids.size2().unwrap();
        let x = ids.apply(&self.embed).dropout(DROPOUT, train);
        let zeros = Tensor::zeros([4, batch, 128], (Kind::Float, ids.device()));
        let weights: Vec<_> = self.recurrent.iter().collect();
        // LibTorch 2.7 MPS includes the dropout rate in its graph cache key,
        // but omits the train flag. Give inference its own dropout-free graph.
        let lstm_dropout = if train { DROPOUT } else { 0.0 };
        let (h, _, _) = x.lstm(
            &[&zeros, &zeros],
            &weights,
            true,
            2,
            lstm_dropout,
            train,
            true,
            true,
        );
        let qkv: Vec<_> = h
            .apply(&self.qkv)
            .chunk(3, -1)
            .into_iter()
            .map(|x| x.reshape([batch, len, 8, 32]).transpose(1, 2))
            .collect();
        let logits = (&qkv[0] / 32.0_f64.sqrt()).matmul(&qkv[1].transpose(-2, -1));
        let padding = ids.eq(0).unsqueeze(1).unsqueeze(1);
        let attention = logits
            .masked_fill(&padding, f64::NEG_INFINITY)
            .softmax(-1, Kind::Float)
            .dropout(DROPOUT, train);
        let ctx = attention
            .matmul(&qkv[2])
            .transpose(1, 2)
            .reshape([batch, len, 256])
            .apply(&self.projection);
        let mask = ids.ne(0).to_kind(Kind::Float).unsqueeze(-1);
        let pooled = ((h + ctx).apply(&self.norm) * &mask).sum_dim_intlist(1, false, Kind::Float)
            / mask.sum_dim_intlist(1, false, Kind::Float);
        pooled
            .apply(&self.pooled_norm)
            .apply(&self.head[0])
            .relu()
            .dropout(DROPOUT, train)
            .apply(&self.head[1])
            .relu()
            .dropout(DROPOUT, train)
            .apply(&self.head[2])
    }
}

fn focal(logits: &Tensor, labels: &Tensor, alpha: &Tensor) -> Tensor {
    let ce = -logits
        .log_softmax(-1, Kind::Float)
        .gather(1, &labels.unsqueeze(-1), false)
        .squeeze_dim(-1);
    let discount = Tensor::ones_like(&ce) - (-&ce).exp();
    (alpha.index_select(0, labels) * discount.square() * ce).mean(Kind::Float)
}

fn evaluate(net: &Network, data: &Data, alpha: &Tensor) -> Result<(Value, Vec<i64>)> {
    let _guard = tch::no_grad_guard();
    let mut losses = Vec::new();
    let mut preds = Vec::new();
    for start in (0..data.rows.len()).step_by(BATCH) {
        let len = BATCH.min(data.rows.len() - start) as i64;
        let logits = net.forward(&data.ids.narrow(0, start as i64, len), false);
        losses.push(
            focal(&logits, &data.labels.narrow(0, start as i64, len), alpha).double_value(&[]),
        );
        preds.extend(Vec::<i64>::try_from(
            logits.argmax(-1, false).to(Device::Cpu),
        )?);
    }
    let labels = Vec::<i64>::try_from(data.labels.to(Device::Cpu))?;
    let mut cm = [[0; CLASSES]; CLASSES];
    for (&gold, &pred) in labels.iter().zip(&preds) {
        cm[gold as usize][pred as usize] += 1usize;
    }
    let mut correct = 0;
    let (mut macro_f1, mut weighted_f1) = (0., 0.);
    for i in 0..CLASSES {
        let support = data.counts[i];
        let n_pred: usize = cm.iter().map(|r| r[i]).sum();
        let f1 = 2. * cm[i][i] as f64 / (support + n_pred).max(1) as f64;
        macro_f1 += f1 / CLASSES as f64;
        weighted_f1 += f1 * support as f64 / labels.len() as f64;
        correct += cm[i][i];
    }
    Ok((
        json!({"loss":losses.iter().sum::<f64>()/losses.len() as f64,"accuracy":correct as f64/labels.len() as f64,
        "correct":correct,"n":labels.len(),"f1_macro":macro_f1,"f1_weighted":weighted_f1,"confusion_matrix":cm}),
        preds,
    ))
}

fn one_cycle(opt: &mut nn::Optimizer, step: usize, steps: usize) {
    let peak = 0.3 * steps as f64 - 1.;
    let max_lr = 5e-4;
    let start_lr = max_lr / 25.;
    let (phase, lr0, lr1, b0, b1) = if step as f64 <= peak {
        (step as f64 / peak, start_lr, max_lr, 0.95, 0.85)
    } else {
        (
            (step as f64 - peak) / (steps as f64 - 1. - peak),
            max_lr,
            start_lr / 1e4,
            0.85,
            0.95,
        )
    };
    let t = (1. - (std::f64::consts::PI * phase).cos()) / 2.;
    opt.set_lr(lr0 + (lr1 - lr0) * t);
    opt.set_momentum(b0 + (b1 - b0) * t);
}

fn parse_device(name: &str) -> Result<Device> {
    match name {
        "mps" => Ok(Device::Mps),
        "cuda" => Ok(Device::Cuda(0)),
        "cpu" => Ok(Device::Cpu),
        _ => Err("Unknown device".into()),
    }
}

fn score_checkpoint(model: &str, ids: &str, device: Device) -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    let net = Network::new(vs.root());
    vs.load(model)?;
    vs.set_device(device);
    let data = Data::load(Path::new(ids), device)?;
    let alpha = Tensor::from_slice(&[1.0f32, 1.2, 1.3, 1.1, 0.9, 0.8, 1.1]).to(device);
    let (scores, preds) = evaluate(&net, &data, &alpha)?;
    println!("{}", json!({"scores":scores,"preds":preds}));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    if let [_, cmd, model, ids, device] = args.as_slice() {
        if cmd == "score" {
            return score_checkpoint(model, ids, parse_device(device)?);
        }
    }
    if !(4..=5).contains(&args.len()) {
        return Err(
            "Usage: classify IDS_DIRECTORY OUTPUT_DIRECTORY mps|cuda|cpu [CHECKPOINT_DIRECTORY]"
                .into(),
        );
    }
    let device = parse_device(&args[3])?;
    let dir = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    fs::create_dir_all(out)?;
    tch::manual_seed(42);
    let mut vs = nn::VarStore::new(Device::Cpu);
    let net = Network::new(vs.root());
    vs.set_device(device);
    let train = Data::load(&dir.join("train.ids"), device)?;
    let val = Data::load(&dir.join("val.ids"), device)?;
    let test = Data::load(&dir.join("test.ids"), device)?;
    let n = train.rows.len();
    let sample_weights: Vec<_> = Vec::<i64>::try_from(train.labels.to(Device::Cpu))?
        .iter()
        .map(|&y| 1. / train.counts[y as usize] as f64)
        .collect();
    let weights = Tensor::from_slice(&sample_weights);
    let alpha = Tensor::from_slice(&[1.0f32, 1.2, 1.3, 1.1, 0.9, 0.8, 1.1]).to(device);
    let mut opt = nn::AdamW {
        wd: 0.3,
        ..Default::default()
    }
    .build(&vs, 8e-4)?;
    let steps = n.div_ceil(BATCH) * EPOCHS;
    let (mut step, mut best_epoch, mut stale, mut best_loss) = (0, 0, 0, f64::INFINITY);
    let mut history = Vec::new();
    let mut checkpoint = Vec::new();
    let timer = Instant::now();
    for epoch in 1..=EPOCHS {
        let samples = weights.multinomial(n as i64, true).to(device);
        let mut train_loss = 0.;
        for start in (0..n).step_by(BATCH) {
            one_cycle(&mut opt, step, steps);
            let idx = samples.narrow(0, start as i64, BATCH.min(n - start) as i64);
            let logits = net.forward(&train.ids.index_select(0, &idx), true);
            let loss = focal(&logits, &train.labels.index_select(0, &idx), &alpha);
            opt.backward_step_clip_norm(&loss, 1.0);
            train_loss += loss.double_value(&[]);
            step += 1;
            if step == 1 || step % 100 == 0 {
                eprintln!(
                    "batch {step}/{steps}, elapsed {:.1}s",
                    timer.elapsed().as_secs_f64()
                );
            }
        }
        // DataLoader draws a CPU base seed when opening the validation iterator.
        // WeightedRandomSampler uses this same default generator next epoch.
        let _ = Tensor::empty([], (Kind::Int64, Device::Cpu)).random_();
        let (scores, _) = evaluate(&net, &val, &alpha)?;
        let loss = scores["loss"].as_f64().unwrap();
        if loss < best_loss - 0.005 {
            best_loss = loss;
            best_epoch = epoch;
            stale = 0;
            checkpoint.clear();
            vs.save_to_stream(&mut checkpoint)?;
        } else {
            stale += 1;
        }
        eprintln!("epoch {epoch}: validation {scores}");
        history.push(json!({"epoch":epoch,"train_loss":train_loss/n.div_ceil(BATCH) as f64,"validation":scores}));
        if stale >= 4 {
            break;
        }
    }
    let train_seconds = timer.elapsed().as_secs_f64();
    // The notebook's shallow state_dict copy evaluates the stopping epoch.
    if let Some(directory) = args.get(4) {
        let path = Path::new(directory);
        fs::create_dir_all(path)?;
        vs.save(path.join("stopping.ot"))?;
        fs::write(path.join("best.ot"), &checkpoint)?;
    }
    let (last, preds) = evaluate(&net, &test, &alpha)?;
    vs.load_from_stream(std::io::Cursor::new(checkpoint))?;
    let (best, best_preds) = evaluate(&net, &test, &alpha)?;
    let predictions: Vec<_> = test
        .rows
        .iter()
        .zip(preds)
        .zip(best_preds)
        .map(|((&row, last), best)| json!({"row":row,"stopping":last,"best_validation":best}))
        .collect();
    fs::write(
        out.join("predictions.json"),
        serde_json::to_vec(&predictions)?,
    )?;
    let result = json!({"seed":42,"device":args[3],"train_seconds":train_seconds,"stopping_epoch":history.len(),
        "best_epoch":best_epoch,"stopping_epoch_test":last,"best_validation_test":best,"history":history});
    fs::write(
        out.join("classifier.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn evaluation_after_training_disables_recurrent_dropout() {
        tch::manual_seed(42);
        let mut vs = nn::VarStore::new(Device::Cpu);
        let net = Network::new(vs.root());
        let ids = Tensor::randint(16000, [16, 32], (Kind::Int64, Device::Cpu));
        let reference = no_grad(|| net.forward(&ids, false));
        vs.set_device(Device::Mps);
        let ids = ids.to(Device::Mps);
        let _ = net.forward(&ids, true);
        let eval = no_grad(|| net.forward(&ids, false));
        let repeat = no_grad(|| net.forward(&ids, false));
        assert!(eval.equal(&repeat));
        assert!(reference.allclose(&eval.to(Device::Cpu), 1e-3, 1e-4, false));
    }
}
