//! 第 4 章新增关卡（syllabus.md §3）：下山。银婆的复刻机：
//! 数值梯度（4-3）、卡在半山（4-4 故障）、小批量（4-5）、动量（4-6）、省电的训练（4-8 委托）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::{Dense, Fx, Loss, Opt, Out, Row, Trainer, fit};
use super::fit::field;
use super::{Bar, BenchState, Cache, Chart, Curve, Dial, Eval, Image, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c04-numeric", "c04-stuck", "c04-minibatch", "c04-momentum", "c04-forge"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c04-numeric" => &NUMERIC,
        "c04-stuck" => &STUCK,
        "c04-minibatch" => &MINIBATCH,
        "c04-momentum" => &MOMENTUM,
        "c04-forge" => &NIGHT,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// An arrow from `p` along `d` (any length), `len` long in plot space.
fn arrow(p: (f32, f32), d: (f32, f32), len: f32, mark: Mark) -> Curve {
    let n = (d.0 * d.0 + d.1 * d.1).sqrt().max(1e-12);
    let (ux, uy) = (d.0 / n, d.1 / n);
    let tip = (p.0 + ux * len, p.1 + uy * len);
    let wing = |s: f32| (tip.0 - len * 0.3 * (ux - s * uy * 0.6), tip.1 - len * 0.3 * (uy + s * ux * 0.6));
    Curve::new("", vec![p, tip, wing(1.0), tip, wing(-1.0)], mark)
}

// ---------------------------------------------------------------- 4-3 用尺子量坡

/// A small net whose loss we may call but not read: two of its weights are exposed
/// as (a, b) in −3..3, mapped from the unit square.
struct BlackBox {
    net: Dense,
    rows: Vec<Row>,
}

fn black_box(seed: u64) -> BlackBox {
    let mut rng = Rng::new(seed);
    let rows = (0..40)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32);
            Row::class(vec![u * 10.0, v * 10.0], (u * 1.7).tanh() + 0.8 * (v * 2.0).sin() + rng.normal() as f32 * 0.3 > 0.2)
        })
        .collect();
    BlackBox { net: Dense::new(&[2, 3, 1], Fx::Tanh, Out::Sigmoid, 1.5, seed ^ 0xb0c5), rows }
}

/// Which weights are exposed: unit 0's first input and unit 1's second input.
const EXPOSED: [usize; 2] = [0, 3];

fn ab(x: f32, y: f32) -> (f32, f32) {
    (-3.0 + 6.0 * x, -3.0 + 6.0 * y)
}

impl BlackBox {
    fn at(&self, a: f32, b: f32) -> Dense {
        let mut net = self.net.clone();
        net.layers[0].0[EXPOSED[0]] = a;
        net.layers[0].0[EXPOSED[1]] = b;
        net
    }

    /// One call to the black box, computed in f32.
    fn loss(&self, a: f32, b: f32) -> f32 {
        self.at(a, b).loss(&self.rows, Loss::Xent)
    }

    /// The true gradient (back-propagation).
    fn grad(&self, a: f32, b: f32) -> (f32, f32) {
        let g = self.at(a, b).grads(&self.rows, Loss::Xent, false);
        (g[0].0[EXPOSED[0]], g[0].0[EXPOSED[1]])
    }

    /// Finite differences with step `h`.
    fn estimate(&self, a: f32, b: f32, h: f32, central: bool) -> (f32, f32) {
        if central {
            ((self.loss(a + h, b) - self.loss(a - h, b)) / (2.0 * h), (self.loss(a, b + h) - self.loss(a, b - h)) / (2.0 * h))
        } else {
            let f = self.loss(a, b);
            ((self.loss(a + h, b) - f) / h, (self.loss(a, b + h) - f) / h)
        }
    }
}

/// Angle between two directions, in degrees.
fn angle(p: (f32, f32), q: (f32, f32)) -> f32 {
    let c = (p.0 * q.0 + p.1 * q.1) / ((p.0.hypot(p.1) * q.0.hypot(q.1)).max(1e-20));
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

/// `n` sample points (unit square) spread out, each with a gradient big enough to point somewhere.
fn slope_points(bb: &BlackBox, seed: u64, n: usize) -> Vec<(f32, f32)> {
    let mut rng = Rng::new(seed);
    let mut pts: Vec<(f32, f32)> = Vec::new();
    while pts.len() < n {
        let p = (rng.range(0.08, 0.92) as f32, rng.range(0.08, 0.92) as f32);
        let (a, b) = ab(p.0, p.1);
        let g = bb.grad(a, b);
        if g.0.hypot(g.1) > 0.03 && pts.iter().all(|q| (q.0 - p.0).hypot(q.1 - p.1) > 0.22) {
            pts.push(p);
        }
    }
    pts
}

const NUM_SEED: u64 = 0x431;
const NUM_HIDDEN: u64 = 0x432;
pub const NUM_LIMIT: f32 = 15.0;
static STEPS_H: [Tr; 8] = [
    Tr::new("10⁻⁷", "10⁻⁷"),
    Tr::new("10⁻⁶", "10⁻⁶"),
    Tr::new("10⁻⁵", "10⁻⁵"),
    Tr::new("10⁻⁴", "10⁻⁴"),
    Tr::new("10⁻³", "10⁻³"),
    Tr::new("10⁻²", "10⁻²"),
    Tr::new("10⁻¹", "10⁻¹"),
    Tr::new("1", "1"),
];

fn num_h(s: &BenchState) -> f32 {
    10f32.powi(s.dials[1].clamp(0, 7) - 7)
}

/// Direction errors (degrees) at each point for this net, step and method.
fn num_errors(seed: u64, pts_seed: u64, n: usize, h: f32, central: bool) -> Vec<f32> {
    let bb = black_box(seed);
    slope_points(&bb, pts_seed, n)
        .iter()
        .map(|&(x, y)| {
            let (a, b) = ab(x, y);
            angle(bb.estimate(a, b, h, central), bb.grad(a, b))
        })
        .collect()
}

static NUM_CACHE: Cache<(u64, u32, bool), Vec<f32>> = Cache::new(Default::default);

fn num_cached(seed: u64, n: usize, h: f32, central: bool) -> Vec<f32> {
    memo(&NUM_CACHE, (seed, h.to_bits(), central), || num_errors(seed, seed ^ 0x9e3, n, h, central))
}

static SURFACE_CACHE: Cache<u64, Image> = Cache::new(Default::default);

/// The black box's loss over the square, low = bright.
fn surface(seed: u64) -> Image {
    memo(&SURFACE_CACHE, seed, || {
        let bb = black_box(seed);
        let n = 28;
        let mut v = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                let (a, b) = ab((c as f32 + 0.5) / n as f32, 1.0 - (r as f32 + 0.5) / n as f32);
                v.push(bb.loss(a, b));
            }
        }
        let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |m, &x| (m.0.min(x), m.1.max(x)));
        Image { label: String::new(), w: n, px: v.iter().map(|x| 1.0 - 2.0 * ((x - lo) / (hi - lo).max(1e-9)).sqrt()).collect() }
    })
}

fn numeric_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let bb = black_box(NUM_SEED);
    let err = num_cached(NUM_SEED, 6, num_h(s), s.dials[0] == 1);
    slope_points(&bb, NUM_SEED ^ 0x9e3, 6)
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let mark = if !s.picks.contains(&i) {
                Mark::Neutral
            } else if err[i] < NUM_LIMIT {
                Mark::Done
            } else {
                Mark::Hot
            };
            Target::at(x, y, mark)
        })
        .collect()
}

fn numeric_click(s: &mut BenchState, i: usize) {
    if i < 6 && !s.picks.contains(&i) {
        s.picks.push(i);
    }
}

fn numeric_eval(s: &BenchState, lang: Lang) -> Eval {
    let (h, central) = (num_h(s), s.dials[0] == 1);
    let bb = black_box(NUM_SEED);
    let pts = slope_points(&bb, NUM_SEED ^ 0x9e3, 6);
    let err = num_cached(NUM_SEED, 6, h, central);
    let mut e = Eval { field: Some(surface(NUM_SEED)), ..Eval::default() };
    for &i in &s.picks {
        let (x, y) = pts[i];
        let (a, b) = ab(x, y);
        let g = bb.grad(a, b);
        let est = bb.estimate(a, b, h, central);
        e.curves.push(arrow((x, y), (-g.0, -g.1), 0.09, Mark::Neutral).dashed());
        e.curves.push(arrow((x, y), (-est.0, -est.1), 0.09, if err[i] < NUM_LIMIT { Mark::Done } else { Mark::Hot }));
        e.bars.push(Bar {
            label: format!("{}", i + 1),
            value: (err[i] / 90.0).min(1.0),
            ghost: Some(NUM_LIMIT / 90.0),
            text: format!("{:.1}°", err[i]),
            mark: if err[i] < NUM_LIMIT { Mark::Done } else { Mark::Hot },
        });
    }
    e.bars_title = t(lang, "Direction error at each measured point", "各测量点的方向误差").into();
    let measured = s.picks.len();
    let worst = s.picks.iter().map(|&i| err[i]).fold(0.0f32, f32::max);
    let ok = measured == 6 && worst < NUM_LIMIT;
    e.check(t(lang, "Points measured", "已测的点"), format!("{measured} / 6"), measured == 6);
    e.check(
        t(lang, "Worst direction error", "最大方向误差"),
        if measured == 0 { "—".into() } else { format!("{worst:.1}° < {NUM_LIMIT:.0}°") },
        measured > 0 && worst < NUM_LIMIT,
    );
    e.info(t(lang, "Loss calls per point", "每点调用损失的次数"), if central { "4" } else { "3" });
    let hidden = num_cached(NUM_HIDDEN, 4, h, central).iter().filter(|&&v| v < NUM_LIMIT).count();
    e.check(t(lang, "Another net (4 hidden points)", "另一个网络（4 个隐藏点）"), format!("{hidden} / 4"), hidden == 4);
    e.solved = ok && hidden == 4;
    e
}

fn numeric_solve(s: &mut BenchState) {
    s.dials = vec![1, 4];
    s.picks = (0..6).collect();
}

static METHODS: [Tr; 2] = [Tr::new("forward difference", "前向差分"), Tr::new("central difference", "中心差分")];
static NUM_DIALS: [Dial; 2] = [Dial::named(Tr::new("Difference", "差分方式"), 0, &METHODS), Dial::named(Tr::new("Step h", "步宽 h"), 0, &STEPS_H)];

pub static NUMERIC: Spec = Spec {
    layout: Layout::Plot,
    dials: &NUM_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: numeric_targets,
    click: numeric_click,
    eval: numeric_eval,
    solve: numeric_solve,
};

// ---------------------------------------------------------------- 4-4 卡在半山

/// Sand days on a 2-D map (−1..1²): safe inside a tilted band, `noise` of labels flipped.
fn band(seed: u64, n: usize, tilt: f32, noise: f64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32);
            let inside = (u - tilt * v).abs() < 0.4;
            Row::class(vec![u, v], inside != rng.chance(noise))
        })
        .collect()
}

/// Starting points: 0 = both hidden units identical (a saddle gradient descent never
/// leaves), 1 = both units pushed far outside the data (a flat, saturated start),
/// 2 = a near-copy of the saddle. Anything else is an ordinary random start.
fn start_net(kind: u64, seed: u64) -> Dense {
    let mut net = Dense::new(&[2, 2, 1], Fx::Tanh, Out::Sigmoid, 1.0, seed);
    let mut rng = Rng::new(seed ^ 0x5add1e);
    match kind {
        0 | 2 => {
            let (a, b, c) = (rng.range(0.6, 1.2) as f32, rng.range(-0.4, 0.4) as f32, rng.range(-0.3, 0.3) as f32);
            let wobble = if kind == 2 { 1e-4 } else { 0.0 };
            net.layers[0].0 = vec![a, b, a + wobble, b];
            net.layers[0].1 = vec![c, c];
            let o = rng.range(0.3, 0.8) as f32;
            net.layers[1].0 = vec![o, o];
        }
        1 => {
            let k = rng.range(4.0, 6.0) as f32;
            net.layers[0].0 = vec![k, 0.2, k, -0.2];
            net.layers[0].1 = vec![k * 1.6, k * 1.7];
        }
        _ => {}
    }
    net
}

pub const STUCK_STEPS: usize = 400;
pub const STUCK_TARGET: f32 = 0.35;
const STUCK_SEED: u64 = 0x441;
const STUCK_HIDDEN: [u64; 3] = [0x442, 0x443, 0x444];
/// Restarts beyond this many are trying seeds one by one.
pub const STUCK_MAX_RESTARTS: i32 = 3;

#[derive(Clone)]
struct StuckRun {
    /// The best run's curve.
    curve: Vec<f32>,
    /// The starter's own curve.
    first: Vec<f32>,
    best: f32,
    net: Dense,
}

static STUCK_CACHE: Cache<(u64, u64, i32, u32), StuckRun> = Cache::new(Default::default);

/// The starter `kind` plus `restarts` random starts; keeps the lowest final loss.
fn stuck_run(seed: u64, kind: u64, restarts: i32, lr: f32) -> StuckRun {
    memo(&STUCK_CACHE, (seed, kind, restarts, lr.to_bits()), || {
        let rows = band(seed, 160, 0.3, 0.03);
        let runs: Vec<(Vec<f32>, Dense)> = (0..=restarts)
            .map(|k| {
                let mut net = if k == 0 { start_net(kind, seed ^ 0x40) } else { start_net(9, seed * 31 + k as u64) };
                (fit(&mut net, &rows, Loss::Xent, Opt::Sgd, lr, STUCK_STEPS), net)
            })
            .collect();
        let first = runs[0].0.clone();
        let (curve, net) = runs.into_iter().min_by(|a, b| a.0[STUCK_STEPS].total_cmp(&b.0[STUCK_STEPS])).unwrap();
        StuckRun { best: curve[STUCK_STEPS], first, curve, net }
    })
}

/// A stalled step: the loss is still well above the target and moves less than 0.003 over 10 steps.
fn stalled(curve: &[f32], k: usize) -> bool {
    k + 10 < curve.len() && curve[k] > 1.5 * STUCK_TARGET && curve[k] - curve[k + 10] < 0.003
}

/// Clickable points on the starter's loss curve, every 20 steps.
const STUCK_EVERY: usize = 20;
static STUCK_RATES: [f32; 3] = [1.0, 2.0, 4.0];

fn stuck_lr(s: &BenchState) -> f32 {
    STUCK_RATES[s.dials[1].clamp(0, 2) as usize]
}

fn stuck_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let c = stuck_run(STUCK_SEED, 0, 0, stuck_lr(s)).first;
    (0..=STUCK_STEPS / STUCK_EVERY)
        .map(|i| {
            let k = i * STUCK_EVERY;
            let mark = if s.picks.contains(&i) { Mark::Done } else if stalled(&c, k) { Mark::Hot } else { Mark::Pos };
            Target::at(k as f32 / STUCK_STEPS as f32, 0.05 + 0.9 * c[k] / c[0], mark)
        })
        .collect()
}

fn stuck_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let c = stuck_run(STUCK_SEED, 0, 0, stuck_lr(s)).first;
    if stalled(&c, i * STUCK_EVERY) {
        s.evidence = true;
        s.picks.push(i);
    } else {
        s.wrong += 1;
    }
}

fn stuck_eval(s: &BenchState, lang: Lang) -> Eval {
    let (restarts, lr) = (s.dials[0], stuck_lr(s));
    let r = stuck_run(STUCK_SEED, 0, restarts, lr);
    let mut e = Eval::default();
    let top = r.first[0];
    let line = |c: &[f32]| (0..=STUCK_STEPS / 4).map(|i| (i as f32 * 4.0 / STUCK_STEPS as f32, 0.05 + 0.9 * c[i * 4] / top)).collect();
    if restarts > 0 {
        e.curves.push(Curve::new(t(lang, "best restart", "最好的一次重启"), line(&r.curve), Mark::Done));
    }
    e.curves.push(Curve::new("", vec![(0.0, 0.05 + 0.9 * STUCK_TARGET / top), (1.0, 0.05 + 0.9 * STUCK_TARGET / top)], Mark::Neutral).dashed());
    let net = &r.net;
    let mut map = field(24, |x, y| net.p(&[x * 2.0 - 1.0, y * 2.0 - 1.0]));
    map.label = t(lang, "Best run: safe days (bright)", "最好的一次：安全日（亮）").into();
    e.images.push(map);
    let reach = r.curve.iter().position(|&v| v <= STUCK_TARGET);
    e.check(t(lang, "Loss after 400 steps", "400 步后的损失"), format!("{:.3} ≤ {STUCK_TARGET}", r.best), r.best <= STUCK_TARGET);
    e.info(t(lang, "Step reaching the target", "到达目标的那一步"), reach.map_or("—".into(), |k| k.to_string()));
    e.check(t(lang, "Restarts", "重启次数"), format!("{restarts} ≤ {STUCK_MAX_RESTARTS}"), restarts <= STUCK_MAX_RESTARTS);
    let mut ok = 0;
    for seed in STUCK_HIDDEN {
        for kind in 0..3 {
            ok += usize::from(stuck_run(seed, kind, restarts, lr).best <= STUCK_TARGET);
        }
    }
    e.check(t(lang, "Other days and starts (9 hidden runs)", "别的日子与起点（9 组隐藏训练）"), format!("{ok} / 9"), ok == 9);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && r.best <= STUCK_TARGET && restarts <= STUCK_MAX_RESTARTS && ok == 9;
    e
}

fn stuck_solve(s: &mut BenchState) {
    let c = stuck_run(STUCK_SEED, 0, 0, stuck_lr(s)).first;
    if let Some(i) = (0..=STUCK_STEPS / STUCK_EVERY).find(|&i| stalled(&c, i * STUCK_EVERY)) {
        stuck_click(s, i);
    }
    s.dials = vec![1, 1];
}

static RATES_124: [Tr; 3] = [Tr::new("1.0", "1.0"), Tr::new("2.0", "2.0"), Tr::new("4.0 (×2)", "4.0（×2）")];
static STUCK_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Random restarts", "随机重启次数"), 0, 8, 0, 1.0, 0),
    Dial::named(Tr::new("Learning rate", "学习率"), 1, &RATES_124),
];

pub static STUCK: Spec = Spec {
    layout: Layout::Plot,
    dials: &STUCK_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Both hidden neurons started as exact copies. Gradient descent moves copies the same way, so the net behaves like one neuron and stalls on a saddle.",
        "两个隐藏神经元起点一模一样。梯度下降让两份拷贝走同样的步子，网络只相当于一个神经元，停在鞍点上。",
    )),
    init: no_init,
    targets: stuck_targets,
    click: stuck_click,
    eval: stuck_eval,
    solve: stuck_solve,
};

// ---------------------------------------------------------------- 4-5 抓一把样本

/// `n` sand days in the unit square (wind →, sand ↑): danger above a tilted line, `noise` of labels flipped.
fn sand_days(seed: u64, n: usize, noise: f64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (x, y) = (rng.f32(), rng.f32());
            let z = 6.0 * (0.55 * x + 0.45 * y - 0.5) + rng.normal() as f32 * 0.8;
            Row::class(vec![x, y], (z > 0.0) != rng.chance(noise))
        })
        .collect()
}

/// Minibatch SGD with `budget` sample gradients: steps = budget / batch.
/// Returns (loss after each step sampled ~100 times, final net).
fn minibatch(rows: &[Row], batch: usize, lr: f32, budget: usize, seed: u64) -> (Vec<(usize, f32)>, Dense) {
    let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 0.1, seed);
    let mut tr = Trainer::new(&net, Opt::Sgd, lr);
    let mut rng = Rng::new(seed ^ 0xba7c);
    let steps = (budget / batch).max(1);
    let every = (steps / 100).max(1);
    let mut curve = vec![(0, net.loss(rows, Loss::Xent))];
    let mut pick = Vec::with_capacity(batch);
    for k in 1..=steps {
        pick.clear();
        if batch >= rows.len() {
            pick.extend_from_slice(rows);
        } else {
            pick.extend((0..batch).map(|_| rows[rng.below(rows.len() as u64) as usize].clone()));
        }
        let g = net.grads(&pick, Loss::Xent, false);
        tr.apply(&mut net, &g, 0.0);
        if k % every == 0 || k == steps {
            curve.push((k * batch.min(rows.len()), net.loss(rows, Loss::Xent)));
        }
    }
    (curve, net)
}

/// The best loss a line can reach on `rows` (long full-batch Adam).
fn floor_loss(rows: &[Row]) -> f32 {
    let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 0.1, 1);
    *fit(&mut net, rows, Loss::Xent, Opt::Adam, 0.1, 600).last().unwrap()
}

/// (data seed, days, label noise).
const BATCH_CASES: [(u64, usize, f64); 4] = [(0x451, 2000, 0.05), (0x452, 10000, 0.05), (0x453, 2000, 0.15), (0x454, 10000, 0.15)];
/// Sample gradients allowed, per day of data (three passes).
pub const BATCH_BUDGET: usize = 3;
pub const BATCH_LR: f32 = 2.0;
/// How far above the best line's loss the final loss may stay.
pub const BATCH_GAP: f32 = 0.025;
const BATCH_SIZES: [usize; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, usize::MAX];
static BATCH_NAMES: [Tr; 11] = [
    Tr::new("1", "1"),
    Tr::new("2", "2"),
    Tr::new("4", "4"),
    Tr::new("8", "8"),
    Tr::new("16", "16"),
    Tr::new("32", "32"),
    Tr::new("64", "64"),
    Tr::new("128", "128"),
    Tr::new("256", "256"),
    Tr::new("512", "512"),
    Tr::new("all (full batch)", "全部（全量批）"),
];

#[derive(Clone)]
struct BatchRun {
    curve: Vec<(usize, f32)>,
    net: Dense,
    floor: f32,
}

static BATCH_CACHE: Cache<(usize, usize), BatchRun> = Cache::new(Default::default);
static FLOOR_CACHE: Cache<usize, f32> = Cache::new(Default::default);

fn batch_run(case: usize, batch: usize) -> BatchRun {
    memo(&BATCH_CACHE, (case, batch), || {
        let (seed, n, noise) = BATCH_CASES[case];
        let rows = sand_days(seed, n, noise);
        let floor = memo(&FLOOR_CACHE, case, || floor_loss(&rows));
        let (curve, net) = minibatch(&rows, batch.min(n), BATCH_LR, BATCH_BUDGET * n, 7);
        BatchRun { curve, net, floor }
    })
}

fn batch_ok(r: &BatchRun) -> bool {
    r.curve.last().unwrap().1 <= r.floor + BATCH_GAP
}

fn batch_size(s: &BenchState) -> usize {
    BATCH_SIZES[s.dials[0].clamp(0, 10) as usize]
}

fn minibatch_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (seed, n, noise) = BATCH_CASES[0];
    sand_days(seed, n, noise).iter().take(160).map(|r| Target::at(r.x[0], r.x[1], if r.label() { Mark::Neg } else { Mark::Pos })).collect()
}

fn minibatch_eval(s: &BenchState, lang: Lang) -> Eval {
    let batch = batch_size(s);
    let n = BATCH_CASES[0].1;
    let r = batch_run(0, batch);
    let full = batch_run(0, usize::MAX);
    let (w, b) = (&r.net.layers[0].0, r.net.layers[0].1[0]);
    let mut e = Eval { line: Some([w[0], w[1], b]), ..Eval::default() };
    let budget = BATCH_BUDGET * n;
    let top = full.curve[0].1;
    let scale = |c: &[(usize, f32)]| c.iter().map(|&(k, v)| (k as f32 / budget as f32, 0.05 + 0.9 * ((v - r.floor) / (top - r.floor)).clamp(0.0, 1.0))).collect();
    e.chart = Some(Chart {
        title: t(lang, "Training loss against sample gradients spent", "训练损失 vs 已花的样本梯度").into(),
        x_label: t(lang, "sample gradients (budget = 1)", "样本梯度（预算 = 1）").into(),
        curves: vec![Curve::new(t(lang, "full batch", "全量批"), scale(&full.curve), Mark::Neutral).dashed(), Curve::new(t(lang, "this batch", "当前批大小"), scale(&r.curve), Mark::Pos)],
        cursor: None,
        limit: Some(0.05 + 0.9 * BATCH_GAP / (top - r.floor)),
    });
    let steps = budget / batch.min(n);
    let last = r.curve.last().unwrap().1;
    e.info(t(lang, "Steps within the budget", "预算内能走的步数"), format!("{steps} × {} = {}", batch.min(n), steps * batch.min(n)));
    e.check(
        t(lang, "Final training loss", "最终训练损失"),
        format!("{last:.3} ≤ {:.3}", r.floor + BATCH_GAP),
        batch_ok(&r),
    );
    let ok = (1..BATCH_CASES.len()).filter(|&c| batch_ok(&batch_run(c, batch))).count();
    e.check(t(lang, "Other logs (10000 days, 15% noise)", "别的记录（10000 日、15% 噪声）"), format!("{ok} / 3"), ok == 3);
    e.solved = batch_ok(&r) && ok == 3;
    e
}

fn minibatch_solve(s: &mut BenchState) {
    s.dials = vec![5];
}

static BATCH_DIALS: [Dial; 1] = [Dial::named(Tr::new("Batch size", "批大小"), 10, &BATCH_NAMES)];

pub static MINIBATCH: Spec = Spec {
    layout: Layout::Plot,
    dials: &BATCH_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: minibatch_targets,
    click: no_click,
    eval: minibatch_eval,
    solve: minibatch_solve,
};

// ---------------------------------------------------------------- 4-6 带着惯性

/// A long narrow valley: `ratio` = length : width, turned by `turn` degrees.
#[derive(Clone, Copy)]
struct Valley {
    ratio: f32,
    turn: f32,
    start: (f32, f32),
}

impl Valley {
    /// Valley coordinates (along, across) of a point.
    fn local(&self, x: f32, y: f32) -> (f32, f32) {
        let (s, c) = self.turn.to_radians().sin_cos();
        (c * x + s * y, -s * x + c * y)
    }

    fn loss(&self, x: f32, y: f32) -> f32 {
        let (p, q) = self.local(x, y);
        p * p + (self.ratio * q).powi(2)
    }

    fn grad(&self, x: f32, y: f32) -> (f32, f32) {
        let (p, q) = self.local(x, y);
        let (gp, gq) = (2.0 * p, 2.0 * self.ratio * self.ratio * q);
        let (s, c) = self.turn.to_radians().sin_cos();
        (c * gp - s * gq, s * gp + c * gq)
    }
}

/// Starts on the valley wall, given in valley coordinates (along, across in widths).
fn on_wall(ratio: f32, turn: f32, along: f32, across: f32) -> Valley {
    let q = across / ratio;
    let (s, c) = turn.to_radians().sin_cos();
    Valley { ratio, turn, start: (c * along - s * q, s * along + c * q) }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Optim {
    Sgd,
    Momentum(f32),
    Adam,
}

pub const VALLEY_STEPS: usize = 120;

/// The path of `steps` optimiser steps from the valley's start.
fn descend(v: Valley, opt: Optim, lr: f32) -> Vec<(f32, f32)> {
    let (mut x, mut y) = v.start;
    let (mut m, mut s2) = ((0.0f32, 0.0f32), (0.0f32, 0.0f32));
    let mut path = vec![(x, y)];
    for k in 1..=VALLEY_STEPS {
        let g = v.grad(x, y);
        let d = match opt {
            Optim::Sgd => g,
            Optim::Momentum(b) => {
                m = (b * m.0 + g.0, b * m.1 + g.1);
                m
            }
            Optim::Adam => {
                let (b1, b2) = (0.9f32, 0.999f32);
                m = (b1 * m.0 + (1.0 - b1) * g.0, b1 * m.1 + (1.0 - b1) * g.1);
                s2 = (b2 * s2.0 + (1.0 - b2) * g.0 * g.0, b2 * s2.1 + (1.0 - b2) * g.1 * g.1);
                let (c1, c2) = (1.0 - b1.powi(k as i32), 1.0 - b2.powi(k as i32));
                (m.0 / c1 / ((s2.0 / c2).sqrt() + 1e-8), m.1 / c1 / ((s2.1 / c2).sqrt() + 1e-8))
            }
        };
        x -= lr * d.0;
        y -= lr * d.1;
        if !(x.is_finite() && y.is_finite()) || x.abs() > 1e6 || y.abs() > 1e6 {
            x = f32::NAN;
            y = f32::NAN;
        }
        path.push((x, y));
    }
    path
}

fn final_loss(v: Valley, opt: Optim, lr: f32) -> f32 {
    let &(x, y) = descend(v, opt, lr).last().unwrap();
    let l = v.loss(x, y);
    if l.is_finite() { l } else { f32::INFINITY }
}

fn valleys() -> [Valley; 4] {
    [on_wall(20.0, 0.0, -0.9, 0.8), on_wall(50.0, 0.0, 0.85, -0.9), on_wall(20.0, 30.0, -0.8, -0.9), on_wall(50.0, 30.0, 0.9, 0.7)]
}

pub const VALLEY_TARGET: f32 = 0.01;

fn optim(s: &BenchState) -> (Optim, f32) {
    let lr = s.dials[1] as f32 * 1e-4;
    let opt = match s.dials[0] {
        1 => Optim::Momentum(s.dials[2] as f32 * 0.01),
        2 => Optim::Adam,
        _ => Optim::Sgd,
    };
    (opt, lr)
}

/// The public valley's loss over the plot (−1..1²), low = bright.
fn valley_map(v: Valley) -> Image {
    let n = 32;
    let top = v.loss(1.0, 1.0).max(v.loss(1.0, -1.0)).ln();
    let lo = (1e-3f32).ln();
    let mut px = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            let (x, y) = (2.0 * (c as f32 + 0.5) / n as f32 - 1.0, 1.0 - 2.0 * (r as f32 + 0.5) / n as f32);
            let u = ((v.loss(x, y).max(1e-3).ln() - lo) / (top - lo)).clamp(0.0, 1.0);
            px.push(1.0 - 2.0 * u.sqrt());
        }
    }
    Image { label: String::new(), w: n, px }
}

fn to_plot(p: (f32, f32)) -> (f32, f32) {
    ((p.0 + 1.0) / 2.0, (p.1 + 1.0) / 2.0)
}

fn momentum_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (x, y) = to_plot(valleys()[0].start);
    vec![Target::at(x, y, Mark::Hot), Target::at(0.5, 0.5, Mark::Done)]
}

fn momentum_eval(s: &BenchState, lang: Lang) -> Eval {
    let (opt, lr) = optim(s);
    let vs = valleys();
    let mut e = Eval { field: Some(valley_map(vs[0])), ..Eval::default() };
    let path = descend(vs[0], opt, lr);
    e.curves.push(Curve::new(t(lang, "path", "轨迹"), path.iter().take_while(|p| p.0.is_finite()).map(|&p| to_plot(p)).collect(), Mark::Pos));
    let names = [
        t(lang, "length 20", "长 20"),
        t(lang, "length 50", "长 50"),
        t(lang, "length 20, turned 30°", "长 20、转 30°"),
        t(lang, "length 50, turned 30°", "长 50、转 30°"),
    ];
    let mut curves = Vec::new();
    let mut ok = 0;
    for (i, &v) in vs.iter().enumerate() {
        let p = descend(v, opt, lr);
        let pts = p
            .iter()
            .enumerate()
            .map(|(k, &(x, y))| {
                let l = v.loss(x, y);
                let u = if l.is_finite() { ((l.max(1e-4).log10() + 4.0) / 5.0).clamp(0.0, 1.0) } else { 1.0 };
                (k as f32 / VALLEY_STEPS as f32, u)
            })
            .collect();
        let pass = final_loss(v, opt, lr) <= VALLEY_TARGET;
        ok += usize::from(pass);
        let c = Curve::new(names[i], pts, if pass { Mark::Done } else { Mark::Hot });
        curves.push(if i == 0 { c } else { c.dashed() });
    }
    e.chart = Some(Chart {
        title: t(lang, "Loss (log scale) in each valley", "各山谷的损失（对数刻度）").into(),
        x_label: t(lang, "step (120)", "步（120）").into(),
        curves,
        cursor: None,
        limit: Some((VALLEY_TARGET.log10() + 4.0) / 5.0),
    });
    let l = final_loss(vs[0], opt, lr);
    e.check(
        t(lang, "Loss after 120 steps", "120 步后的损失"),
        if l.is_finite() { format!("{l:.4} ≤ {VALLEY_TARGET}") } else { t(lang, "blew up", "冲出山谷").into() },
        l <= VALLEY_TARGET,
    );
    let rest = ok - usize::from(l <= VALLEY_TARGET);
    e.check(t(lang, "Longer and turned valleys (3 hidden)", "更长、转了角度的山谷（3 个隐藏）"), format!("{rest} / 3"), ok == 4);
    let width = (1..=100).filter(|&k| vs.iter().all(|&v| final_loss(v, opt, k as f32 * 1e-4) <= VALLEY_TARGET)).count();
    e.info(t(lang, "Learning rates that pass every valley", "在所有山谷都过关的学习率"), format!("{width} / 100"));
    e.solved = ok == 4;
    e
}

fn momentum_solve(s: &mut BenchState) {
    s.dials = vec![1, 5, 95];
}

static OPTIMS: [Tr; 3] = [Tr::new("plain descent", "普通下降"), Tr::new("momentum", "动量"), Tr::new("Adam", "Adam")];
static MOMENTUM_DIALS: [Dial; 3] = [
    Dial::named(Tr::new("Optimiser", "优化器"), 0, &OPTIMS),
    Dial::num(Tr::new("Learning rate", "学习率"), 1, 100, 20, 1e-4, 4),
    Dial::num(Tr::new("Momentum β", "动量 β"), 0, 99, 90, 0.01, 2),
];

pub static MOMENTUM: Spec = Spec {
    layout: Layout::Plot,
    dials: &MOMENTUM_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: momentum_targets,
    click: no_click,
    eval: momentum_eval,
    solve: momentum_solve,
};

// ---------------------------------------------------------------- 4-8 省电的训练

/// A season of Silver Gran's sand log.
#[derive(Clone, Copy)]
struct SandSeason {
    seed: u64,
    /// Units of each column this season.
    scale: [f32; 6],
    /// Share of days when sand rises.
    rise: f32,
}

const SAND_PUBLIC: SandSeason = SandSeason { seed: 0x481, scale: [1.0; 6], rise: 0.2 };
const SAND_HIDDEN: SandSeason = SandSeason { seed: 0x482, scale: [4.0, 0.25, 3.0, 1.0, 5.0, 0.3], rise: 0.1 };

/// (wind, sand, pressure fall, humidity, heat, gusts) → sand rises within two hours.
fn sand_log(z: SandSeason, n: usize, salt: u64) -> Vec<Row> {
    let mut rng = Rng::new(z.seed ^ salt);
    let raw: Vec<([f32; 6], f32)> = (0..n)
        .map(|_| {
            let f: [f32; 6] = std::array::from_fn(|_| rng.normal() as f32);
            let score = 1.4 * f[0] + 1.0 * f[1] + 0.8 * f[2] - 0.7 * f[3] + 0.9 * f[0] * f[1] + 0.5 * (f[5] * 1.5).tanh() + rng.normal() as f32 * 0.6;
            (f, score)
        })
        .collect();
    // Fixed cut per season so the share of rising days is `rise` in expectation.
    let cut = season_cut(z);
    raw.into_iter().map(|(f, sc)| Row::class(f.iter().zip(&z.scale).map(|(v, k)| v * k).collect(), sc > cut)).collect()
}

/// The score above which a share `rise` of days fall, estimated on a large fixed sample.
fn season_cut(z: SandSeason) -> f32 {
    let mut rng = Rng::new(0xc07);
    let mut v: Vec<f32> = (0..4000)
        .map(|_| {
            let f: [f32; 6] = std::array::from_fn(|_| rng.normal() as f32);
            1.4 * f[0] + 1.0 * f[1] + 0.8 * f[2] - 0.7 * f[3] + 0.9 * f[0] * f[1] + 0.5 * (f[5] * 1.5).tanh() + rng.normal() as f32 * 0.6
        })
        .collect();
    v.sort_by(f32::total_cmp);
    v[((1.0 - z.rise) * v.len() as f32) as usize]
}

pub const NIGHT_STEPS: usize = 300;

/// `NIGHT_STEPS` minibatch steps; returns the net and the test loss every 10 steps.
fn night(train: &[Row], test: &[Row], opt: Opt, lr: f32, batch: usize, seed: u64) -> (Dense, Vec<f32>) {
    let mut net = Dense::new(&[6, 8, 1], Fx::Tanh, Out::Sigmoid, 1.0, seed);
    let mut tr = Trainer::new(&net, opt, lr);
    let mut rng = Rng::new(seed ^ 0x2a);
    let mut curve = vec![net.loss(test, Loss::Xent)];
    let mut pick = Vec::new();
    for k in 1..=NIGHT_STEPS {
        let g = if batch >= train.len() {
            net.grads(train, Loss::Xent, false)
        } else {
            pick.clear();
            pick.extend((0..batch).map(|_| train[rng.below(train.len() as u64) as usize].clone()));
            net.grads(&pick, Loss::Xent, false)
        };
        tr.apply(&mut net, &g, 0.0);
        if k % 10 == 0 {
            let l = net.loss(test, Loss::Xent);
            curve.push(if l.is_finite() { l } else { 10.0 });
        }
    }
    (net, curve)
}

pub const NIGHT_BUDGET: usize = 300 * 128;
pub const NIGHT_TARGET: f32 = 0.15;
pub const NIGHT_HIDDEN_TARGET: f32 = 0.11;
static NIGHT_RATES: [f32; 6] = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0];
static NIGHT_RATE_NAMES: [Tr; 6] = [
    Tr::new("0.003", "0.003"),
    Tr::new("0.01", "0.01"),
    Tr::new("0.03", "0.03"),
    Tr::new("0.1", "0.1"),
    Tr::new("0.3", "0.3"),
    Tr::new("1.0", "1.0"),
];
const NIGHT_BATCHES: [usize; 7] = [8, 16, 32, 64, 128, 256, usize::MAX];
static NIGHT_BATCH_NAMES: [Tr; 7] = [
    Tr::new("8", "8"),
    Tr::new("16", "16"),
    Tr::new("32", "32"),
    Tr::new("64", "64"),
    Tr::new("128", "128"),
    Tr::new("256", "256"),
    Tr::new("all 3000", "全部 3000"),
];
static NIGHT_OPTS: [Tr; 3] = [Tr::new("plain descent", "普通下降"), Tr::new("momentum 0.9", "动量 0.9"), Tr::new("Adam", "Adam")];

#[derive(Clone)]
struct NightRun {
    net: Dense,
    curve: Vec<f32>,
}

static NIGHT_CACHE: Cache<(u64, i32, i32, i32), NightRun> = Cache::new(Default::default);

fn night_run(z: SandSeason, d: &[i32]) -> NightRun {
    memo(&NIGHT_CACHE, (z.seed, d[0], d[1], d[2]), || {
        let opt = [Opt::Sgd, Opt::Momentum(0.9), Opt::Adam][d[0].clamp(0, 2) as usize];
        let lr = NIGHT_RATES[d[1].clamp(0, 5) as usize];
        let batch = NIGHT_BATCHES[d[2].clamp(0, 6) as usize];
        let (net, curve) = night(&sand_log(z, 3000, 1), &sand_log(z, 1000, 2), opt, lr, batch, 5);
        NightRun { net, curve }
    })
}

/// Sample gradients one night of training spends.
fn night_spend(s: &BenchState) -> usize {
    NIGHT_STEPS * NIGHT_BATCHES[s.dials[2].clamp(0, 6) as usize].min(3000)
}

/// Normal-scale value → plot position.
fn spread01(v: f32) -> f32 {
    ((v + 2.5) / 5.0).clamp(0.0, 1.0)
}

fn night_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    sand_log(SAND_PUBLIC, 1000, 2).iter().take(150).map(|r| Target::at(spread01(r.x[0]), spread01(r.x[1]), if r.label() { Mark::Neg } else { Mark::Pos })).collect()
}

fn night_eval(s: &BenchState, lang: Lang) -> Eval {
    let spend = night_spend(s);
    let within = spend <= NIGHT_BUDGET;
    let r = night_run(SAND_PUBLIC, &s.dials);
    let net = &r.net;
    let mut e = Eval { field: Some(field(24, |x, y| net.p(&[x * 5.0 - 2.5, y * 5.0 - 2.5, 0.0, 0.0, 0.0, 0.0]))), ..Eval::default() };
    let test = *r.curve.last().unwrap();
    let h = night_run(SAND_HIDDEN, &s.dials);
    let hidden = *h.curve.last().unwrap();
    let y = |v: f32| (v / 0.6).clamp(0.0, 1.0);
    let pts = |c: &[f32]| c.iter().enumerate().map(|(i, &v)| (i as f32 / 30.0, y(v))).collect();
    e.chart = Some(Chart {
        title: t(lang, "Test loss through the night", "一晚上的测试损失").into(),
        x_label: t(lang, "step (300)", "步（300）").into(),
        curves: vec![Curve::new(t(lang, "this season", "当季"), pts(&r.curve), Mark::Pos)],
        cursor: None,
        limit: Some(y(NIGHT_TARGET)),
    });
    e.bars_title = t(lang, "Tonight's budget", "今晚的预算").into();
    e.bars.push(Bar {
        label: t(lang, "sample gradients", "样本梯度").into(),
        value: (spend as f32 / NIGHT_BUDGET as f32 / 2.0).min(1.0),
        ghost: Some(0.5),
        text: format!("{spend} / {NIGHT_BUDGET}"),
        mark: if within { Mark::Done } else { Mark::Hot },
    });
    e.check(t(lang, "Sample gradients", "样本梯度次数"), format!("{spend} ≤ {NIGHT_BUDGET}"), within);
    e.check(t(lang, "Test loss, this season", "当季测试损失"), format!("{test:.3} ≤ {NIGHT_TARGET}"), test <= NIGHT_TARGET);
    e.check(
        t(lang, "Test loss, next season (new units, fewer sand days)", "下一季测试损失（量纲变了，起沙日更少）"),
        format!("{hidden:.3} ≤ {NIGHT_HIDDEN_TARGET}"),
        hidden <= NIGHT_HIDDEN_TARGET,
    );
    e.info(t(lang, "Test accuracy", "测试准确率"), pct(net.accuracy(&sand_log(SAND_PUBLIC, 1000, 2))));
    e.solved = within && test <= NIGHT_TARGET && hidden <= NIGHT_HIDDEN_TARGET;
    e
}

fn night_solve(s: &mut BenchState) {
    s.dials = vec![2, 2, 4];
}

static NIGHT_DIALS: [Dial; 3] = [
    Dial::named(Tr::new("Optimiser", "优化器"), 0, &NIGHT_OPTS),
    Dial::named(Tr::new("Learning rate", "学习率"), 3, &NIGHT_RATE_NAMES),
    Dial::named(Tr::new("Batch size", "批大小"), 6, &NIGHT_BATCH_NAMES),
];

pub static NIGHT: Spec = Spec {
    layout: Layout::Plot,
    dials: &NIGHT_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: night_targets,
    click: no_click,
    eval: night_eval,
    solve: night_solve,
};
