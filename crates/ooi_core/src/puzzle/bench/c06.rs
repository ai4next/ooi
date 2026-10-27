//! 第 6 章新增关卡（syllabus.md §3）：泛化。薄荷的诊所：
//! 背答案的网络（6-4 故障）、把数据变多（6-6）、翻过来的风（6-7 故障）、三十位病人（6-8 委托）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::{Dense, Fx, Loss, Opt, Out, Row, Trainer};
use super::fit::field;
use super::{BenchState, Cache, Curve, Dial, Eval, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c06-memo", "c06-augment", "c06-flip", "c06-forge"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c06-memo" => &MEMO,
        "c06-augment" => &AUGMENT,
        "c06-flip" => &FLIP,
        "c06-forge" => &FORGE,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// Mint's return-visit records on a 2-D map (−1..1²): a patient comes back above a
/// wavy line. `noise` of the labels are written down wrong; `shift` moves every patient.
pub(super) fn clinic(seed: u64, n: usize, noise: f64, shift: f32) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32 + shift, rng.range(-1.0, 1.0) as f32 + shift);
            let back = v + 0.45 * (2.4 * u).sin() - 0.1 > 0.0;
            Row::class(vec![u, v], back != rng.chance(noise))
        })
        .collect()
}

/// A net with `depth` hidden layers of `width` tanh units.
pub(super) fn mlp(width: usize, depth: usize, seed: u64) -> Dense {
    let mut sizes = vec![2];
    sizes.extend(std::iter::repeat_n(width, depth));
    sizes.push(1);
    Dense::new(&sizes, Fx::Tanh, Out::Sigmoid, 1.0, seed)
}

/// Full-batch Adam with L2; returns the net and (train, val) loss every `every` steps.
fn train_watch(mut net: Dense, train: &[Row], val: &[Row], lr: f32, l2: f32, steps: usize, every: usize) -> (Dense, Vec<f32>, Vec<f32>) {
    let mut tr = Trainer::new(&net, Opt::Adam, lr);
    let (mut a, mut b) = (vec![net.loss(train, Loss::Xent)], vec![net.loss(val, Loss::Xent)]);
    for k in 0..steps {
        let g = net.grads(train, Loss::Xent, false);
        tr.apply(&mut net, &g, l2);
        if (k + 1) % every == 0 {
            a.push(net.loss(train, Loss::Xent));
            b.push(net.loss(val, Loss::Xent));
        }
    }
    (net, a, b)
}

/// Draws a loss curve on the plot, scaled so `top` sits near the top.
fn plot_curve(c: &[f32], top: f32) -> Vec<(f32, f32)> {
    let n = (c.len() - 1).max(1) as f32;
    c.iter().enumerate().map(|(i, v)| (i as f32 / n, 0.05 + 0.9 * (v / top).min(1.0))).collect()
}

// ---------------------------------------------------------------- 6-4 背答案的网络（故障）

/// A clinic year: (seed, training patients, mislabelled share).
type Year = (u64, usize, f64);
const MEMO_YEAR: Year = (0x641, 60, 1.0 / 7.0);
const MEMO_HIDDEN: [Year; 3] = [(0x642, 60, 0.2), (0x643, 40, 1.0 / 7.0), (0x644, 40, 0.2)];
const MEMO_STEPS: usize = 400;
const MEMO_EVERY: usize = 10;
const MEMO_TARGET: f32 = 0.88;
const MEMO_HIDDEN_TARGET: f32 = 0.85;
const WIDTHS: [usize; 5] = [2, 6, 12, 24, 64];
const L2S: [f32; 5] = [0.0, 0.001, 0.003, 0.01, 0.03];

#[derive(Clone)]
struct MemoRun {
    train: Vec<f32>,
    val: Vec<f32>,
    acc_train: f32,
    acc_test: f32,
    net: Dense,
}

fn memo_run((seed, n, noise): Year, width: usize, depth: usize, l2: usize) -> MemoRun {
    static CACHE: Cache<(u64, usize, usize, usize, usize), MemoRun> = Cache::new(Default::default);
    memo(&CACHE, (seed, n, width, depth, l2), || {
        let train = clinic(seed, n, noise, 0.0);
        let val = clinic(seed ^ 0x11, 60, noise, 0.0);
        let test = clinic(seed ^ 0x22, 300, 0.0, 0.0);
        let (net, a, b) = train_watch(mlp(WIDTHS[width], depth, seed ^ 5), &train, &val, 0.003, L2S[l2], MEMO_STEPS, MEMO_EVERY);
        MemoRun { acc_train: net.accuracy(&train), acc_test: net.accuracy(&test), train: a, val: b, net }
    })
}

fn memo_dials(s: &BenchState) -> (usize, usize, usize) {
    (s.dials[0].clamp(0, 4) as usize, s.dials[1].clamp(1, 3) as usize, s.dials[2].clamp(0, 4) as usize)
}

/// Evaluations from the validation minimum to three after it count as "where it turns up".
fn memo_turn(val: &[f32]) -> (usize, usize) {
    let m = val.iter().enumerate().fold((0, f32::MAX), |b, (i, &v)| if v < b.1 { (i, v) } else { b }).0;
    (m, (m + 3).min(val.len() - 1))
}

fn memo_top(r: &MemoRun) -> f32 {
    r.val.iter().chain(&r.train).copied().fold(0.1f32, f32::max) * 1.05
}

fn memo_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (w, d, l) = memo_dials(s);
    let r = memo_run(MEMO_YEAR, w, d, l);
    let top = memo_top(&r);
    plot_curve(&r.val, top)
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| Target::at(x, y, if s.picks.contains(&i) { Mark::Done } else { Mark::Neg }))
        .collect()
}

fn memo_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let r = memo_run(MEMO_YEAR, 4, 2, 0);
    let (a, b) = memo_turn(&r.val);
    if (a..=b).contains(&i) {
        s.evidence = true;
        s.picks = vec![i];
    } else {
        s.wrong += 1;
    }
}

fn memo_eval(s: &BenchState, lang: Lang) -> Eval {
    let (w, d, l) = memo_dials(s);
    let r = memo_run(MEMO_YEAR, w, d, l);
    let top = memo_top(&r);
    let mut e = Eval::default();
    e.curves.push(Curve::new(t(lang, "training loss", "训练损失"), plot_curve(&r.train, top), Mark::Pos));
    e.curves.push(Curve::new(t(lang, "validation loss", "验证损失"), plot_curve(&r.val, top), Mark::Neg));
    let net = &r.net;
    let mut map = field(24, |x, y| net.p(&[x * 2.0 - 1.0, y * 2.0 - 1.0]));
    map.label = t(lang, "Return visits (bright) on new patients", "新病人的回访判断（亮 = 回访）").into();
    e.images.push(map);
    let best = memo_turn(&r.val).0;
    e.info(t(lang, "Lowest validation loss at step", "验证损失最低的那一步"), (best * MEMO_EVERY).to_string());
    e.info(t(lang, "Training accuracy", "训练准确率"), pct(r.acc_train));
    e.info(t(lang, "Parameters", "参数量"), net.params().to_string());
    e.check(t(lang, "Test accuracy (300 new patients)", "测试准确率（300 位新病人）"), format!("{} ≥ {}", pct(r.acc_test), pct(MEMO_TARGET)), r.acc_test >= MEMO_TARGET);
    let hidden = MEMO_HIDDEN.iter().filter(|&&y| memo_run(y, w, d, l).acc_test >= MEMO_HIDDEN_TARGET).count();
    e.check(
        t(lang, "Other years: fewer patients, more mistakes (hidden)", "别的年份：病人更少、错标更多（隐藏）"),
        format!("{hidden} / 3 ≥ {}", pct(MEMO_HIDDEN_TARGET)),
        hidden == 3,
    );
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && r.acc_test >= MEMO_TARGET && hidden == 3;
    e
}

fn memo_solve(s: &mut BenchState) {
    let r = memo_run(MEMO_YEAR, 4, 2, 0);
    memo_click(s, memo_turn(&r.val).0);
    s.dials = vec![1, 1, 3];
}

static WIDTH_NAMES: [Tr; 5] = [Tr::new("2", "2"), Tr::new("6", "6"), Tr::new("12", "12"), Tr::new("24", "24"), Tr::new("64", "64")];
static L2_NAMES: [Tr; 5] = [Tr::new("0", "0"), Tr::new("0.001", "0.001"), Tr::new("0.003", "0.003"), Tr::new("0.01", "0.01"), Tr::new("0.03", "0.03")];
static MEMO_DIALS: [Dial; 3] = [
    Dial::named(Tr::new("Units per layer", "每层单元数"), 4, &WIDTH_NAMES),
    Dial::num(Tr::new("Hidden layers", "隐藏层数"), 1, 3, 2, 1.0, 0),
    Dial::named(Tr::new("L2 strength", "L2 强度"), 0, &L2_NAMES),
];

pub static MEMO: Spec = Spec {
    layout: Layout::Plot,
    dials: &MEMO_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Two layers of 64 units have thousands of weights for 60 patients. After the first few steps the net learns the mislabelled records one by one, and new patients pay for it.",
        "两层各 64 个单元，几千个权重对付 60 位病人。开头几步之后，网络就一条条背下记错的病历，代价落在新病人身上。",
    )),
    init: no_init,
    targets: memo_targets,
    click: memo_click,
    eval: memo_eval,
    solve: memo_solve,
};

// ---------------------------------------------------------------- 6-6 把数据变多

/// Two interleaved spirals of `n` points, `turns` turns each; `flip` of the labels wrong.
fn spiral(seed: u64, n: usize, turns: f32, jitter: f32, flip: f64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let k = i % 2 == 0;
            let r = rng.range(0.2, 1.0) as f32;
            let a = r * turns * std::f32::consts::TAU + if k { 0.0 } else { std::f32::consts::PI };
            let x = vec![r * a.cos() + rng.normal() as f32 * jitter, r * a.sin() + rng.normal() as f32 * jitter];
            Row::class(x, k != rng.chance(flip))
        })
        .collect()
}

/// Each training point plus `copies` jittered copies of it.
fn augment(rows: &[Row], sigma: f32, copies: usize, seed: u64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    let mut out = rows.to_vec();
    for r in rows {
        for _ in 0..copies {
            let x = r.x.iter().map(|v| v + rng.normal() as f32 * sigma).collect();
            out.push(Row { x, ..r.clone() });
        }
    }
    out
}

/// A spiral task: (seed, training points, turns, mislabelled share).
type Swirl = (u64, usize, f32, f64);
const AUG_CASE: Swirl = (0x669, 40, 1.5, 0.0);
/// Hidden: another seed, thirty points with 5% wrong labels, a two-turn spiral.
const AUG_HIDDEN: [Swirl; 3] = [(0x664, 40, 1.5, 0.0), (0x666, 30, 1.5, 0.05), (0x668, 60, 2.0, 0.0)];
const AUG_STEPS: usize = 300;
const AUG_TARGET: f32 = 0.92;
const AUG_HIDDEN_TARGET: f32 = 0.9;
const SIGMA_STEP: f32 = 0.01;
/// Spiral points span about ±1.1; the plot shows ±1.2.
const AUG_SPAN: f32 = 1.2;

fn aug_run((seed, n, turns, flip): Swirl, sigma: i32, copies: usize) -> (f32, Dense) {
    static CACHE: Cache<(u64, i32, usize), (f32, Dense)> = Cache::new(Default::default);
    memo(&CACHE, (seed, sigma, copies), || {
        let train = spiral(seed, n, turns, 0.05, flip);
        let test = spiral(seed ^ 0x22, 400, turns, 0.0, 0.0);
        let rows = augment(&train, sigma as f32 * SIGMA_STEP, copies, seed ^ 7);
        let mut net = mlp(64, 2, seed ^ 5);
        let mut tr = Trainer::new(&net, Opt::Adam, 0.01);
        for _ in 0..AUG_STEPS {
            tr.step(&mut net, &rows, Loss::Xent);
        }
        (net.accuracy(&test), net)
    })
}

fn aug_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (seed, n, turns, flip) = AUG_CASE;
    spiral(seed, n, turns, 0.05, flip)
        .iter()
        .map(|r| Target::at((r.x[0] / AUG_SPAN + 1.0) / 2.0, (r.x[1] / AUG_SPAN + 1.0) / 2.0, if r.label() { Mark::Pos } else { Mark::Neg }))
        .collect()
}

fn aug_eval(s: &BenchState, lang: Lang) -> Eval {
    let (sigma, copies) = (s.dials[0], s.dials[1].clamp(0, 8) as usize);
    let (acc, net) = aug_run(AUG_CASE, sigma, copies);
    let mut e = Eval { field: Some(field(32, |x, y| net.p(&[(x * 2.0 - 1.0) * AUG_SPAN, (y * 2.0 - 1.0) * AUG_SPAN]))), ..Eval::default() };
    // Rings of radius σ and 2σ around one point show how far the copies wander.
    if sigma > 0 && copies > 0 {
        let (seed, n, turns, flip) = AUG_CASE;
        let p = spiral(seed, n, turns, 0.05, flip)[0].x.clone();
        for k in [1.0f32, 2.0] {
            let r = k * sigma as f32 * SIGMA_STEP / AUG_SPAN / 2.0;
            let c = ((p[0] / AUG_SPAN + 1.0) / 2.0, (p[1] / AUG_SPAN + 1.0) / 2.0);
            let pts = (0..=24).map(|i| { let a = i as f32 / 24.0 * std::f32::consts::TAU; (c.0 + r * a.cos(), c.1 + r * a.sin()) }).collect();
            e.curves.push(Curve::new("", pts, Mark::Neutral).dashed());
        }
    }
    e.info(t(lang, "Training points", "训练点数"), format!("{} + {} {}", AUG_CASE.1, AUG_CASE.1 * copies, t(lang, "copies", "个副本")));
    e.check(t(lang, "Test accuracy (400 clean points)", "测试准确率（400 个干净点）"), format!("{} ≥ {}", pct(acc), pct(AUG_TARGET)), acc >= AUG_TARGET);
    let hidden = AUG_HIDDEN.iter().filter(|&&c| aug_run(c, sigma, copies).0 >= AUG_HIDDEN_TARGET).count();
    e.check(
        t(lang, "Fewer points, wrong labels, two turns (hidden)", "点更少、有错标、两圈（隐藏）"),
        format!("{hidden} / 3 ≥ {}", pct(AUG_HIDDEN_TARGET)),
        hidden == 3,
    );
    e.solved = acc >= AUG_TARGET && hidden == 3;
    e
}

fn aug_solve(s: &mut BenchState) {
    s.dials = vec![8, 8];
}

static AUG_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Jitter σ", "抖动幅度 σ"), 0, 30, 0, SIGMA_STEP, 2),
    Dial::num(Tr::new("Copies per point", "每点副本数"), 0, 8, 0, 1.0, 0),
];

pub static AUGMENT: Spec = Spec {
    layout: Layout::Plot,
    dials: &AUG_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: aug_targets,
    click: no_click,
    eval: aug_eval,
    solve: aug_solve,
};

// ---------------------------------------------------------------- 6-7 翻过来的风（故障）

/// Wind records: u = how far the wind leans right, v = gustiness. A patient is called
/// back when the wind leans left of a curve that is the same for v and −v.
fn winds(seed: u64, n: usize, cut: f32, low: f64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(low, 1.0) as f32);
            Row::class(vec![u, v], wind_rule(u, v, cut))
        })
        .collect()
}

fn wind_rule(u: f32, v: f32, cut: f32) -> bool {
    u < cut + 0.5 * v * v - 0.25
}

/// Training rows plus mirrored and jittered copies; labels are copied unchanged.
fn wind_aug(rows: &[Row], h: bool, v: bool, jitter: bool, seed: u64) -> Vec<Row> {
    let mut out = rows.to_vec();
    let mirror = |sx: f32, sy: f32| rows.iter().map(move |r| Row { x: vec![r.x[0] * sx, r.x[1] * sy], ..r.clone() });
    if h {
        out.extend(mirror(-1.0, 1.0));
    }
    if v {
        out.extend(mirror(1.0, -1.0));
    }
    if jitter {
        let mut rng = Rng::new(seed);
        let base = out.clone();
        for r in &base {
            for _ in 0..2 {
                out.push(Row { x: r.x.iter().map(|x| x + rng.normal() as f32 * 0.08).collect(), ..r.clone() });
            }
        }
    }
    out
}

/// A wind year: (seed, training records, where the curve sits).
type Wind = (u64, usize, f32);
const FLIP_CASE: Wind = (0x671, 24, 0.0);
/// Hidden: another seed, only fourteen records, a curve shifted left.
const FLIP_HIDDEN: [Wind; 3] = [(0x672, 24, 0.0), (0x673, 14, 0.0), (0x675, 14, -0.2)];
const FLIP_STEPS: usize = 300;
const FLIP_TARGET: f32 = 0.92;

fn flip_rows((seed, n, cut): Wind, s: &BenchState) -> (Vec<Row>, Vec<Row>) {
    let train = winds(seed, n, cut, 0.0);
    let shown = wind_aug(&train, s.toggles[0], s.toggles[1], false, seed ^ 7);
    (train, shown)
}

fn flip_run((seed, n, cut): Wind, h: bool, v: bool, j: bool) -> (f32, usize, Dense) {
    static CACHE: Cache<(u64, bool, bool, bool), (f32, usize, Dense)> = Cache::new(Default::default);
    memo(&CACHE, (seed, h, v, j), || {
        let rows = wind_aug(&winds(seed, n, cut, 0.0), h, v, j, seed ^ 7);
        let test = winds(seed ^ 0x22, 400, cut, -1.0);
        let mut net = mlp(16, 2, seed ^ 5);
        let mut tr = Trainer::new(&net, Opt::Adam, 0.01);
        for _ in 0..FLIP_STEPS {
            tr.step(&mut net, &rows, Loss::Xent);
        }
        (net.accuracy(&test), rows.len(), net)
    })
}

/// A shown row whose copied label disagrees with the real rule.
fn flip_wrong(r: &Row, cut: f32) -> bool {
    r.label() != wind_rule(r.x[0], r.x[1], cut)
}

fn flip_init(s: &mut BenchState) {
    s.toggles = vec![true, false, false];
}

fn flip_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (_, shown) = flip_rows(FLIP_CASE, s);
    shown
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mark = if s.picks.contains(&i) { Mark::Done } else if r.label() { Mark::Pos } else { Mark::Neg };
            Target::at((r.x[0] + 1.0) / 2.0, (r.x[1] + 1.0) / 2.0, mark)
        })
        .collect()
}

fn flip_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let (_, shown) = flip_rows(FLIP_CASE, s);
    let Some(r) = shown.get(i) else { return };
    if flip_wrong(r, FLIP_CASE.2) {
        s.evidence = true;
        s.picks = vec![i];
    } else {
        s.wrong += 1;
    }
}

fn flip_eval(s: &BenchState, lang: Lang) -> Eval {
    let (h, v, j) = (s.toggles[0], s.toggles[1], s.toggles[2]);
    let (acc, size, net) = flip_run(FLIP_CASE, h, v, j);
    let mut e = Eval { field: Some(field(24, |x, y| net.p(&[x * 2.0 - 1.0, y * 2.0 - 1.0]))), ..Eval::default() };
    let cut = FLIP_CASE.2;
    let edge = (0..=24).map(|k| { let y = k as f32 / 12.0 - 1.0; ((cut + 0.5 * y * y - 0.25 + 1.0) / 2.0, (y + 1.0) / 2.0) }).collect();
    e.curves.push(Curve::new(t(lang, "real rule", "真实规则"), edge, Mark::Neutral).dashed());
    let (train, shown) = flip_rows(FLIP_CASE, s);
    let bad = shown.iter().filter(|r| flip_wrong(r, cut)).count();
    e.info(t(lang, "Records / after augmenting", "原始记录 / 增强后"), format!("{} / {size}", train.len()));
    e.info(t(lang, "Copies with a label the rule contradicts", "标签与规则矛盾的副本"), bad.to_string());
    e.check(t(lang, "Test accuracy (winds from every side)", "测试准确率（各方向的风）"), format!("{} ≥ {}", pct(acc), pct(FLIP_TARGET)), acc >= FLIP_TARGET);
    let hidden = FLIP_HIDDEN.iter().filter(|&&c| flip_run(c, h, v, j).0 >= FLIP_TARGET).count();
    e.check(t(lang, "Other years, fewer records (hidden)", "别的年份、记录更少（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && acc >= FLIP_TARGET && hidden == 3;
    e
}

fn flip_solve(s: &mut BenchState) {
    let (_, shown) = flip_rows(FLIP_CASE, s);
    if let Some(i) = shown.iter().position(|r| flip_wrong(r, FLIP_CASE.2)) {
        flip_click(s, i);
    }
    s.toggles = vec![false, true, false];
}

static FLIP_TOGGLES: [Tr; 3] = [
    Tr::new("mirror left ↔ right", "左右镜像"),
    Tr::new("mirror north ↔ south", "南北镜像"),
    Tr::new("jitter (2 copies, σ 0.08)", "抖动（2 个副本，σ 0.08）"),
];

pub static FLIP: Spec = Spec {
    layout: Layout::Plot,
    dials: &[],
    toggles: &FLIP_TOGGLES,
    fault: Some(Tr::new(
        "Mirroring left and right keeps each record's label, but the label depends on whether the wind leans left. Every mirrored record now says the opposite of the truth.",
        "左右镜像保留了每条记录的标签，可标签恰恰取决于风是否偏左。每一条镜像出来的记录，说的都和事实相反。",
    )),
    init: flip_init,
    targets: flip_targets,
    click: flip_click,
    eval: flip_eval,
    solve: flip_solve,
};

// ---------------------------------------------------------------- 6-8 三十位病人（委托）

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Recipe {
    width: usize,
    depth: usize,
    l2: usize,
    early: bool,
    jitter: bool,
    mirror: bool,
}

/// (test accuracy, accuracy on the thirty records, the trained net).
fn forge_run(year: (u64, f64, f32), r: Recipe) -> (f32, f32, Dense) {
    static CACHE: Cache<(u64, Recipe), (f32, f32, Dense)> = Cache::new(Default::default);
    memo(&CACHE, (year.0, r), || {
        let (seed, noise, shift) = year;
        let all = clinic(seed, 30, noise, shift);
        let test = clinic(seed ^ 0x22, 300, 0.0, shift);
        let (fit_rows, val): (Vec<Row>, Vec<Row>) = if r.early {
            let (a, b): (Vec<_>, Vec<_>) = all.iter().cloned().enumerate().partition(|(i, _)| i % 4 != 3);
            (a.into_iter().map(|p| p.1).collect(), b.into_iter().map(|p| p.1).collect())
        } else {
            (all.clone(), Vec::new())
        };
        let mut rows = fit_rows.clone();
        if r.mirror {
            rows.extend(fit_rows.iter().map(|q| Row { x: vec![-q.x[0], q.x[1]], ..q.clone() }));
        }
        if r.jitter {
            let mut rng = Rng::new(seed ^ 9);
            let base = rows.clone();
            for q in &base {
                for _ in 0..3 {
                    rows.push(Row { x: q.x.iter().map(|x| x + rng.normal() as f32 * 0.08).collect(), ..q.clone() });
                }
            }
        }
        let mut net = mlp(FORGE_WIDTHS[r.width], r.depth, seed ^ 5);
        let mut tr = Trainer::new(&net, Opt::Adam, 0.003);
        let (mut best, mut best_loss) = (net.clone(), f32::MAX);
        for k in 0..FORGE_STEPS {
            let g = net.grads(&rows, Loss::Xent, false);
            tr.apply(&mut net, &g, L2S[r.l2]);
            if r.early && (k + 1) % 10 == 0 {
                let v = net.loss(&val, Loss::Xent);
                if v < best_loss {
                    (best, best_loss) = (net.clone(), v);
                }
            }
        }
        let net = if r.early { best } else { net };
        (net.accuracy(&test), net.accuracy(&all), net)
    })
}

const FORGE_WIDTHS: [usize; 4] = [2, 6, 24, 64];
const FORGE_STEPS: usize = 400;
const FORGE_YEAR: (u64, f64, f32) = (0x681, 1.0 / 7.0, 0.0);
const FORGE_HIDDEN: (u64, f64, f32) = (0x682, 0.2, 0.05);

const FORGE_TARGET: f32 = 0.9;
const FORGE_HIDDEN_TARGET: f32 = 0.88;
const FORGE_GAP: f32 = 0.05;
const FORGE_PARAMS: usize = 100;

fn recipe(s: &BenchState) -> Recipe {
    Recipe {
        width: s.dials[0].clamp(0, 3) as usize,
        depth: s.dials[1].clamp(1, 2) as usize,
        l2: s.dials[2].clamp(0, 4) as usize,
        early: s.toggles[0],
        jitter: s.toggles[1],
        mirror: s.toggles[2],
    }
}

fn forge_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (seed, noise, shift) = FORGE_YEAR;
    clinic(seed, 30, noise, shift)
        .iter()
        .map(|r| Target::at((r.x[0] + 1.0) / 2.0, (r.x[1] + 1.0) / 2.0, if r.label() { Mark::Pos } else { Mark::Neg }))
        .collect()
}

fn forge_eval(s: &BenchState, lang: Lang) -> Eval {
    let r = recipe(s);
    let (test, train, net) = forge_run(FORGE_YEAR, r);
    let mut e = Eval { field: Some(field(24, |x, y| net.p(&[x * 2.0 - 1.0, y * 2.0 - 1.0]))), ..Eval::default() };
    let edge = (0..=24).map(|k| { let x = k as f32 / 12.0 - 1.0; ((x + 1.0) / 2.0, (0.1 - 0.45 * (2.4 * x).sin() + 1.0) / 2.0) }).collect();
    e.curves.push(Curve::new(t(lang, "real rule", "真实规则"), edge, Mark::Neutral).dashed());
    let gap = train - test;
    let params = net.params();
    e.info(t(lang, "Accuracy on the thirty records", "三十份病历上的准确率"), pct(train));
    e.check(t(lang, "Test accuracy (300 new patients)", "测试准确率（300 位新病人）"), format!("{} ≥ {}", pct(test), pct(FORGE_TARGET)), test >= FORGE_TARGET);
    e.check(t(lang, "Records minus test", "病历减测试"), format!("{:+.0} ≤ {:.0} pt", gap * 100.0, FORGE_GAP * 100.0), gap <= FORGE_GAP);
    e.check(t(lang, "Parameters", "参数量"), format!("{params} ≤ {FORGE_PARAMS}"), params <= FORGE_PARAMS);
    let (ht, hr, _) = forge_run(FORGE_HIDDEN, r);
    let hidden = ht >= FORGE_HIDDEN_TARGET && hr - ht <= FORGE_GAP;
    e.check(
        t(lang, "Next year: more mistakes, patients shifted (hidden)", "明年：错标更多、病人整体偏移（隐藏）"),
        if hidden { t(lang, "holds", "站得住") } else { t(lang, "fails", "站不住") },
        hidden,
    );
    e.solved = test >= FORGE_TARGET && gap <= FORGE_GAP && params <= FORGE_PARAMS && hidden;
    e
}

fn forge_solve(s: &mut BenchState) {
    s.dials = vec![1, 2, 2];
    s.toggles = vec![false, true, false];
}

static FORGE_WIDTH_NAMES: [Tr; 4] = [Tr::new("2", "2"), Tr::new("6", "6"), Tr::new("24", "24"), Tr::new("64", "64")];
static FORGE_DIALS: [Dial; 3] = [
    Dial::named(Tr::new("Units per layer", "每层单元数"), 1, &FORGE_WIDTH_NAMES),
    Dial::num(Tr::new("Hidden layers", "隐藏层数"), 1, 2, 1, 1.0, 0),
    Dial::named(Tr::new("L2 strength", "L2 强度"), 0, &L2_NAMES),
];
static FORGE_TOGGLES: [Tr; 3] = [
    Tr::new("early stopping (hold out every 4th record)", "早停（每四份留一份作验证）"),
    Tr::new("jitter (3 copies, σ 0.08)", "抖动（3 个副本，σ 0.08）"),
    Tr::new("mirror left ↔ right", "左右镜像"),
];

pub static FORGE: Spec = Spec {
    layout: Layout::Plot,
    dials: &FORGE_DIALS,
    toggles: &FORGE_TOGGLES,
    fault: None,
    init: no_init,
    targets: forge_targets,
    click: no_click,
    eval: forge_eval,
    solve: forge_solve,
};
