//! 第 2 章新增关卡（syllabus.md §3）：数据与特征。全部跑在驼队旧记录上：
//! 缺漏（2-1）、卡死值（2-2）、尺度（2-3）、单位（2-4 故障）、角度（2-5）、
//! 区分度（2-6）、双胞胎列（2-7 故障）、整理日志（2-8 委托）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::{Dense, Fx, Loss, Opt, Out, Row, fit, stats};
use super::fit::field;
use super::{Bar, BenchState, Cache, Dial, Eval, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c02-missing", "c02-outlier", "c02-scale", "c02-units", "c02-angle", "c02-useful", "c02-twins", "c02-forge"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c02-missing" => &MISSING,
        "c02-outlier" => &OUTLIER,
        "c02-scale" => &SCALE,
        "c02-units" => &UNITS,
        "c02-angle" => &ANGLE,
        "c02-useful" => &USEFUL,
        "c02-twins" => &TWINS,
        "c02-forge" => &FORGE,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// Standardises `x` columns with `st` (always the training set's statistics).
fn scale_with(rows: &mut [Row], st: &[(f32, f32)]) {
    for r in rows {
        r.x.iter_mut().zip(st).for_each(|(v, (m, s))| *v = (*v - m) / s);
    }
}

/// Trains a neuron (`hidden` = 0) or a one-hidden-layer tanh net on
/// standardised inputs; returns the net and the statistics it expects.
fn learn(train: &[Row], hidden: usize, steps: usize, seed: u64) -> (Dense, Vec<(f32, f32)>) {
    let st = stats(train);
    let mut rows = train.to_vec();
    scale_with(&mut rows, &st);
    let k = rows[0].x.len();
    let sizes = if hidden == 0 { vec![k, 1] } else { vec![k, hidden, 1] };
    let mut net = Dense::new(&sizes, Fx::Tanh, Out::Sigmoid, 1.0, seed);
    fit(&mut net, &rows, Loss::Xent, Opt::Adam, 0.05, steps);
    (net, st)
}

fn scaled(rows: &[Row], st: &[(f32, f32)]) -> Vec<Row> {
    let mut rows = rows.to_vec();
    scale_with(&mut rows, st);
    rows
}

fn accuracy(m: &(Dense, Vec<(f32, f32)>), rows: &[Row]) -> f32 {
    m.0.accuracy(&scaled(rows, &m.1))
}

fn says(m: &(Dense, Vec<(f32, f32)>), x: &[f32]) -> f32 {
    let v: Vec<f32> = x.iter().zip(&m.1).map(|(v, (mu, s))| (v - mu) / s).collect();
    m.0.p(&v)
}

/// Plot marks: hot where the model is wrong, otherwise by label (stay = Neg).
fn verdict(m: &(Dense, Vec<(f32, f32)>), r: &Row, pos: (f32, f32)) -> Target {
    let stay = says(m, &r.x) > 0.5;
    let mark = if stay != r.label() {
        Mark::Hot
    } else if r.label() {
        Mark::Neg
    } else {
        Mark::Pos
    };
    Target::at(pos.0.clamp(0.0, 1.0), pos.1.clamp(0.0, 1.0), mark)
}

// ---------------------------------------------------------------- 2-1 缺漏的日子

/// One day of A-Li's old caravan log: wind (m/s, 0–12) and sand (g, 0–5000);
/// the caravan stays home when the two together are too much.
fn base_day(rng: &mut Rng) -> (f32, f32, bool) {
    let wind = rng.range(0.0, 12.0) as f32;
    let sand = rng.range(0.0, 5000.0) as f32;
    let stay = wind / 12.0 * 0.5 + sand / 5000.0 * 0.5 + rng.normal() as f32 * 0.03 > 0.5;
    (wind, sand, stay)
}

#[derive(Clone, Copy)]
struct Gap {
    seed: u64,
    /// Chance a heavy-sand (> 2500 g) day is missing, and a light one.
    p_heavy: f64,
    p_light: f64,
}

const GAP_PUBLIC: Gap = Gap { seed: 0x201, p_heavy: 0.45, p_light: 0.05 };
const GAP_HIDDEN: [Gap; 3] = [
    Gap { seed: 0x202, p_heavy: 0.45, p_light: 0.05 },
    Gap { seed: 0x203, p_heavy: 0.70, p_light: 0.10 },
    Gap { seed: 0x204, p_heavy: 0.05, p_light: 0.45 },
];

/// (wind, sand or None, stay) for `n` days.
fn gappy(g: Gap, n: usize, salt: u64) -> Vec<(f32, Option<f32>, bool)> {
    let mut rng = Rng::new(g.seed ^ salt);
    (0..n)
        .map(|_| {
            let (w, s, stay) = base_day(&mut rng);
            let miss = rng.chance(if s > 2500.0 { g.p_heavy } else { g.p_light });
            (w, (!miss).then_some(s), stay)
        })
        .collect()
}

/// Fills the sand column: 0 = zero, 1 = training mean, 2 = mean + a missing flag.
fn fill(days: &[(f32, Option<f32>, bool)], how: i32, mean: f32) -> Vec<Row> {
    days.iter()
        .map(|&(w, s, stay)| {
            let mut x = vec![w, s.unwrap_or(if how == 0 { 0.0 } else { mean })];
            if how == 2 {
                x.push(if s.is_none() { 1.0 } else { 0.0 });
            }
            Row::class(x, stay)
        })
        .collect()
}

fn observed_mean(days: &[(f32, Option<f32>, bool)]) -> f32 {
    let seen: Vec<f32> = days.iter().filter_map(|d| d.1).collect();
    seen.iter().sum::<f32>() / seen.len().max(1) as f32
}

#[derive(Clone)]
struct GapRun {
    model: (Dense, Vec<(f32, f32)>),
    train: Vec<Row>,
    test: f32,
}

static GAP_CACHE: Cache<(u64, i32), GapRun> = Cache::new(Default::default);

fn gap_run(g: Gap, how: i32) -> GapRun {
    memo(&GAP_CACHE, (g.seed ^ g.p_heavy.to_bits(), how), || {
        let days = gappy(g, 120, 0);
        let mean = observed_mean(&days);
        let train = fill(&days, how, mean);
        let model = learn(&train, 0, 300, 7);
        let test = accuracy(&model, &fill(&gappy(g, 400, 0x7e57), how, mean));
        GapRun { model, train, test }
    })
}

pub const GAP_TARGET: f32 = 0.9;


static FILLS: [Tr; 3] = [Tr::new("fill with 0", "填 0"), Tr::new("training mean", "训练集均值"), Tr::new("mean + missing flag", "均值 + 缺失标记")];
static MISSING_DIALS: [Dial; 1] = [Dial::named(Tr::new("Missing sand values", "缺漏的沙量"), 0, &FILLS)];

fn missing_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = gap_run(GAP_PUBLIC, s.dials[0]);
    r.train.iter().map(|row| verdict(&r.model, row, (row.x[0] / 12.0, row.x[1] / 5000.0))).collect()
}

fn missing_eval(s: &BenchState, lang: Lang) -> Eval {
    let how = s.dials[0];
    let r = gap_run(GAP_PUBLIC, how);
    let mut e = Eval::default();
    let days = gappy(GAP_PUBLIC, 120, 0);
    let gaps = days.iter().filter(|d| d.1.is_none()).count();
    e.info(t(lang, "Days with sand missing", "沙量缺漏的日子"), format!("{gaps} / 120"));
    e.info(t(lang, "Inputs", "输入列数"), r.train[0].x.len().to_string());
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(GAP_TARGET)), r.test >= GAP_TARGET);
    let hidden = GAP_HIDDEN.iter().filter(|&&g| gap_run(g, how).test >= GAP_TARGET).count();
    e.check(t(lang, "Other years (3 hidden logs)", "别的年份（3 份隐藏记录）"), format!("{hidden} / 3"), hidden == 3);
    let flag = if how == 2 { 0.0 } else { f32::NAN };
    let m = &r.model;
    e.field = Some(field(22, |x, y| {
        let mut v = vec![x * 12.0, y * 5000.0];
        if !flag.is_nan() {
            v.push(flag);
        }
        says(m, &v)
    }));
    e.solved = r.test >= GAP_TARGET && hidden == 3;
    e
}

fn missing_solve(s: &mut BenchState) {
    s.dials[0] = 2;
}

pub static MISSING: Spec = Spec {
    layout: Layout::Plot,
    dials: &MISSING_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: missing_targets,
    click: no_click,
    eval: missing_eval,
    solve: missing_solve,
};

// ---------------------------------------------------------------- 2-2 风速九九九

/// 120 days; `stuck` wind readings jammed at 999 (the real wind still set the label).
fn jammed(seed: u64, n: usize, stuck: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    let mut rows: Vec<Row> = (0..n)
        .map(|_| {
            let (w, s, stay) = base_day(&mut rng);
            Row::class(vec![w, s], stay)
        })
        .collect();
    let step = n / stuck.max(1);
    for k in 0..stuck {
        rows[k * step + step / 2].x[0] = 999.0;
    }
    rows
}

fn clip(rows: &[Row], cap: f32) -> Vec<Row> {
    rows.iter().map(|r| Row { x: vec![r.x[0].min(cap), r.x[1]], ..r.clone() }).collect()
}

fn cap_key(s: &BenchState) -> i32 {
    if s.toggles[0] { s.dials[0] } else { 0 }
}

#[derive(Clone)]
struct ClipRun {
    model: (Dense, Vec<(f32, f32)>),
    test: f32,
    cut: usize,
    weight: f32,
}

static CLIP_CACHE: Cache<(u64, usize, i32), ClipRun> = Cache::new(Default::default);

fn clip_run(seed: u64, stuck: usize, dial: i32) -> ClipRun {
    memo(&CLIP_CACHE, (seed, stuck, dial), || {
        let cap = if dial == 0 { f32::INFINITY } else { dial as f32 * 0.5 };
        let raw = jammed(seed, 120, stuck);
        let train = clip(&raw, cap);
        let model = learn(&train, 0, 300, 3);
        let test = accuracy(&model, &clip(&jammed(seed ^ 0x7e57, 400, 0), cap));
        let cut = raw.iter().filter(|r| r.x[0] > cap).count();
        ClipRun { weight: model.0.layers[0].0[0] / model.1[0].1, model, test, cut }
    })
}


const CLIP_SEED: u64 = 0x221;
const CLIP_HIDDEN: [(u64, usize); 3] = [(0x222, 4), (0x223, 10), (0x224, 10)];
pub const CLIP_TARGET: f32 = 0.92;
const CLIP_HIDDEN_TARGET: f32 = 0.9;

fn outlier_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = clip_run(CLIP_SEED, 4, cap_key(s));
    let cap = if s.toggles[0] { s.dials[0] as f32 * 0.5 } else { f32::INFINITY };
    // Jammed readings are drawn at the right edge.
    clip(&jammed(CLIP_SEED, 120, 4), cap)
        .iter()
        .map(|row| verdict(&r.model, row, ((row.x[0] / 12.0).min(0.99), row.x[1] / 5000.0)))
        .collect()
}

fn outlier_eval(s: &BenchState, lang: Lang) -> Eval {
    let key = cap_key(s);
    let r = clip_run(CLIP_SEED, 4, key);
    let mut e = Eval::default();
    e.info(t(lang, "Jammed readings (999)", "卡死读数（999）"), "4");
    e.info(t(lang, "Values clipped", "被截断的值"), r.cut.to_string());
    e.info(t(lang, "Wind weight (per m/s)", "风速权重（每 m/s）"), format!("{:.3}", r.weight));
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(CLIP_TARGET)), r.test >= CLIP_TARGET);
    let hidden = CLIP_HIDDEN.iter().filter(|&&(seed, k)| clip_run(seed, k, key).test >= CLIP_HIDDEN_TARGET).count();
    e.check(t(lang, "Other sensors (3 hidden logs)", "别的传感器（3 份隐藏记录）"), format!("{hidden} / 3"), hidden == 3);
    let m = &r.model;
    e.field = Some(field(22, |x, y| says(m, &[x * 12.0, y * 5000.0])));
    e.solved = r.test >= CLIP_TARGET && hidden == 3;
    e
}

fn outlier_solve(s: &mut BenchState) {
    s.toggles[0] = true;
    s.dials[0] = 26;
}

static OUTLIER_DIALS: [Dial; 1] = [Dial::num(Tr::new("Upper cap τ for wind (m/s)", "风速上限 τ（m/s）"), 4, 40, 10, 0.5, 1)];
static OUTLIER_TOGGLES: [Tr; 1] = [Tr::new("Clip the wind column at τ", "按 τ 截断风速列")];

pub static OUTLIER: Spec = Spec {
    layout: Layout::Plot,
    dials: &OUTLIER_DIALS,
    toggles: &OUTLIER_TOGGLES,
    fault: None,
    init: no_init,
    targets: outlier_targets,
    click: no_click,
    eval: outlier_eval,
    solve: outlier_solve,
};

// ---------------------------------------------------------------- 2-3 两把尺子

/// Wind (0–12) and sand (0–`12·ratio`): the same days, two rulers far apart.
fn rulers(seed: u64, n: usize, ratio: f32, shift: f32) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let w = rng.range(0.0, 12.0) as f32 + shift;
            let sd = rng.range(0.0, 12.0) as f32 + shift;
            let stay = w * 0.6 + sd * 0.4 + rng.normal() as f32 * 0.4 > 6.0;
            Row::class(vec![w, sd * ratio], stay)
        })
        .collect()
}

pub const SCALE_STEPS: usize = 60;
const SCALE_LR: f32 = 0.5;
pub const SCALE_TARGET: f32 = 0.9;

/// 0 = raw, 1 = standardise, 2 = squeeze to 0..1; statistics from the training set only.
fn transform(train: &[Row], how: i32) -> Vec<(f32, f32)> {
    let k = train[0].x.len();
    match how {
        1 => stats(train),
        2 => (0..k)
            .map(|j| {
                let lo = train.iter().map(|r| r.x[j]).fold(f32::MAX, f32::min);
                let hi = train.iter().map(|r| r.x[j]).fold(f32::MIN, f32::max);
                (lo, (hi - lo).max(1e-6))
            })
            .collect(),
        _ => vec![(0.0, 1.0); k],
    }
}

#[derive(Clone)]
struct ScaleRun {
    curve: Vec<f32>,
    test: f32,
    /// How far each weight moved from its start.
    moved: [f32; 2],
    reach: Option<usize>,
    model: (Dense, Vec<(f32, f32)>),
}

static SCALE_CACHE: Cache<(u64, u32, u32, i32), ScaleRun> = Cache::new(Default::default);

fn scale_run(seed: u64, ratio: f32, shift: f32, how: i32) -> ScaleRun {
    memo(&SCALE_CACHE, (seed, ratio.to_bits(), shift.to_bits(), how), || {
        let mut train = rulers(seed, 120, ratio, 0.0);
        let mut test = rulers(seed ^ 0x7e57, 300, ratio, shift);
        let st = transform(&train, how);
        scale_with(&mut train, &st);
        scale_with(&mut test, &st);
        let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 0.5, 11);
        let start = net.layers[0].0.clone();
        let mut tr = super::dense::Trainer::new(&net, Opt::Sgd, SCALE_LR);
        let (mut curve, mut reach) = (vec![], None);
        for step in 0..=SCALE_STEPS {
            curve.push(net.loss(&train, Loss::Xent));
            if reach.is_none() && net.accuracy(&test) >= SCALE_TARGET {
                reach = Some(step);
            }
            if step < SCALE_STEPS {
                tr.step(&mut net, &train, Loss::Xent);
            }
        }
        let w = &net.layers[0].0;
        let moved = [(w[0] - start[0]).abs(), (w[1] - start[1]).abs()];
        ScaleRun { curve, test: net.accuracy(&test), moved, reach, model: (net, st) }
    })
}


const SCALE_SEED: u64 = 0x231;
const SCALE_RATIO: f32 = 400.0;
const SCALE_HIDDEN: [(u64, f32, f32); 3] = [(0x232, 400.0, 0.0), (0x233, 4000.0, 0.0), (0x234, 400.0, 1.5)];

fn scale_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = scale_run(SCALE_SEED, SCALE_RATIO, 0.0, s.dials[0]);
    rulers(SCALE_SEED, 120, SCALE_RATIO, 0.0)
        .iter()
        .map(|row| verdict(&r.model, row, (row.x[0] / 12.0, row.x[1] / (12.0 * SCALE_RATIO))))
        .collect()
}

fn scale_eval(s: &BenchState, lang: Lang) -> Eval {
    let how = s.dials[0];
    let r = scale_run(SCALE_SEED, SCALE_RATIO, 0.0, how);
    let mut e = Eval::default();
    e.info(t(lang, "Wind · sand range", "风速 · 沙量范围"), "0–12 · 0–4800");
    e.info(t(lang, "Weight moved: wind · sand", "权重变化：风速 · 沙量"), format!("{:.2} · {:.2}", r.moved[0], r.moved[1]));
    let reach = match r.reach {
        Some(k) => Tr::new("step {}", "第 {} 步").fill(lang, &[&k]),
        None => t(lang, "not in 60 steps", "60 步内没到").to_string(),
    };
    e.info(t(lang, "Reaches the target at", "达标于"), reach);
    e.check(t(lang, "Test accuracy after 60 steps", "60 步后测试准确率"), format!("{} ≥ {}", pct(r.test), pct(SCALE_TARGET)), r.test >= SCALE_TARGET);
    let hidden = SCALE_HIDDEN.iter().filter(|&&(seed, k, sh)| scale_run(seed, k, sh, how).test >= SCALE_TARGET).count();
    e.check(t(lang, "Other rulers (3 hidden logs)", "别的尺子（3 份隐藏记录）"), format!("{hidden} / 3"), hidden == 3);
    let m = &r.model;
    e.field = Some(field(22, |x, y| says(m, &[x * 12.0, y * 12.0 * SCALE_RATIO])));
    let top = r.curve.iter().copied().fold(0.7f32, f32::max);
    let pts = r.curve.iter().enumerate().map(|(i, &v)| (i as f32 / SCALE_STEPS as f32, (v / top).min(1.0))).collect();
    e.chart = Some(super::Chart {
        title: t(lang, "Training loss", "训练损失").into(),
        x_label: t(lang, "step", "步").into(),
        curves: vec![super::Curve::new(t(lang, "loss", "损失"), pts, Mark::Pos)],
        cursor: None,
        limit: None,
    });
    e.solved = r.test >= SCALE_TARGET && hidden == 3;
    e
}

fn scale_solve(s: &mut BenchState) {
    s.dials[0] = 1;
}

static TRANSFORMS: [Tr; 3] = [Tr::new("raw numbers", "原始数值"), Tr::new("standardise (z-score)", "标准化（z 分数）"), Tr::new("squeeze to 0–1", "压到 0–1")];
static SCALE_DIALS: [Dial; 1] = [Dial::named(Tr::new("Before training", "训练前的变换"), 0, &TRANSFORMS)];

pub static SCALE: Spec = Spec {
    layout: Layout::Plot,
    dials: &SCALE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: scale_targets,
    click: no_click,
    eval: scale_eval,
    solve: scale_solve,
};

// ---------------------------------------------------------------- 2-4 米与公里

/// (wind as recorded, sand, stay, from station B). Station B logs km/h.
fn two_stations(seed: u64, n: usize, share_b: f64) -> Vec<(f32, f32, bool, bool)> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (w, s, stay) = base_day(&mut rng);
            let b = rng.chance(share_b);
            (if b { w * 3.6 } else { w }, s, stay, b)
        })
        .collect()
}

fn unit_rows(days: &[(f32, f32, bool, bool)], convert: bool) -> Vec<Row> {
    days.iter().map(|&(w, s, stay, b)| Row::class(vec![if convert && b { w / 3.6 } else { w }, s], stay)).collect()
}

#[derive(Clone)]
struct UnitRun {
    model: (Dense, Vec<(f32, f32)>),
    /// Test accuracy at station A, station B.
    test: [f32; 2],
    params: usize,
}

static UNIT_CACHE: Cache<(u64, u64, bool, i32), UnitRun> = Cache::new(Default::default);

fn unit_run(seed: u64, share_b: f64, convert: bool, hidden: i32) -> UnitRun {
    memo(&UNIT_CACHE, (seed, share_b.to_bits(), convert, hidden), || {
        let train = unit_rows(&two_stations(seed, 120, share_b), convert);
        let model = learn(&train, hidden as usize, 300, 5);
        let test_days = two_stations(seed ^ 0x7e57, 400, share_b);
        let test = [false, true].map(|b| {
            let part: Vec<_> = test_days.iter().copied().filter(|d| d.3 == b).collect();
            accuracy(&model, &unit_rows(&part, convert))
        });
        UnitRun { params: model.0.params(), model, test }
    })
}

const UNIT_SEED: u64 = 0x241;
const UNIT_SHARE: f64 = 0.3;
const UNIT_HIDDEN: [(u64, f64); 3] = [(0x242, 0.3), (0x243, 0.5), (0x244, 0.5)];
pub const UNIT_TARGET: f32 = 0.9;
/// Training days are shown as 8 batches: station × quarter.
const BATCHES: usize = 8;

fn unit_days() -> Vec<(f32, f32, bool, bool)> {
    two_stations(UNIT_SEED, 120, UNIT_SHARE)
}

fn batch_of(i: usize, b: bool) -> usize {
    usize::from(b) * 4 + i * 4 / 120
}

fn units_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    let r = unit_run(UNIT_SEED, UNIT_SHARE, s.toggles[0], s.dials[0]);
    let rows = unit_rows(&unit_days(), s.toggles[0]);
    let days = unit_days();
    (0..BATCHES)
        .map(|k| {
            let mine: Vec<Row> = rows.iter().enumerate().filter(|(i, _)| batch_of(*i, days[*i].3) == k).map(|(_, r)| r.clone()).collect();
            let acc = accuracy(&r.model, &mine);
            let station = if k < 4 { "A" } else { "B" };
            let label = Tr::new("Station {} · Q{} · {}", "{} 站 · 第 {} 季 · {}").fill(lang, &[&station, &(k % 4 + 1), &pct(acc)]);
            let mark = if s.picks.contains(&k) { Mark::Done } else if acc < UNIT_TARGET { Mark::Hot } else { Mark::Neutral };
            Target::chip(label, mark)
        })
        .collect()
}

fn units_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    if i >= 4 && i < BATCHES {
        s.evidence = true;
        s.picks.push(i);
    } else {
        s.wrong += 1;
    }
}

fn units_eval(s: &BenchState, lang: Lang) -> Eval {
    let (convert, hidden) = (s.toggles[0], s.dials[0]);
    let r = unit_run(UNIT_SEED, UNIT_SHARE, convert, hidden);
    let mut e = Eval::default();
    let days = unit_days();
    let top = |b: bool| days.iter().filter(|d| d.3 == b).map(|d| if convert && b { d.0 / 3.6 } else { d.0 }).fold(0.0f32, f32::max);
    e.info(t(lang, "Highest wind: A · B", "最大风速：A 站 · B 站"), format!("{:.1} · {:.1}", top(false), top(true)));
    e.info(t(lang, "Parameters", "参数量"), r.params.to_string());
    let worst = r.test[0].min(r.test[1]);
    e.check(t(lang, "Worse station's test accuracy", "较差站点的测试准确率"), format!("{} ≥ {}", pct(worst), pct(UNIT_TARGET)), worst >= UNIT_TARGET);
    let ok = UNIT_HIDDEN.iter().filter(|&&(seed, sh)| unit_run(seed, sh, convert, hidden).test.iter().all(|&a| a >= UNIT_TARGET)).count();
    e.check(t(lang, "Other years (3 hidden logs)", "别的年份（3 份隐藏记录）"), format!("{ok} / 3"), ok == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.bars_title = t(lang, "Test accuracy by station", "各站测试准确率").into();
    for (k, name) in [Tr::new("Station A (m/s)", "A 站（米 / 秒）"), Tr::new("Station B (km/h)", "B 站（公里 / 时）")].iter().enumerate() {
        let mark = if r.test[k] >= UNIT_TARGET { Mark::Done } else { Mark::Hot };
        e.bars.push(Bar { label: name.get(lang).into(), value: r.test[k], ghost: Some(UNIT_TARGET), text: pct(r.test[k]), mark });
    }
    e.solved = s.evidence && worst >= UNIT_TARGET && ok == 3;
    e
}

fn units_solve(s: &mut BenchState) {
    units_click(s, 4);
    s.toggles[0] = true;
    s.dials[0] = 0;
}

static UNITS_DIALS: [Dial; 1] = [Dial::num(Tr::new("Hidden units (0 = one neuron)", "隐藏单元（0 = 单个神经元）"), 0, 12, 12, 1.0, 0)];
static UNITS_TOGGLES: [Tr; 1] = [Tr::new("Station B: divide wind by 3.6", "B 站：风速除以 3.6")];

pub static UNITS: Spec = Spec {
    layout: Layout::Row,
    dials: &UNITS_DIALS,
    toggles: &UNITS_TOGGLES,
    fault: Some(Tr::new(
        "Mixed units: station B writes wind in km/h, so its days look 3.6 times windier than they were.",
        "单位混杂：B 站用公里 / 时记风速，它的日子看上去比实际大风 3.6 倍。",
    )),
    init: no_init,
    targets: units_targets,
    click: units_click,
    eval: units_eval,
    solve: units_solve,
};

// ---------------------------------------------------------------- 2-5 三百六十度

/// (direction in degrees, plot height, dangerous?) for `n` days; danger = within
/// `width` of `centre`, with a few mislabelled days near the edges.
fn winds(seed: u64, n: usize, centre: f32, width: f32) -> Vec<(f32, f32, bool)> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let deg = rng.range(0.0, 360.0) as f32;
            let off = ((deg - centre).rem_euclid(360.0) + 180.0).rem_euclid(360.0) - 180.0;
            let edge = off.abs() - width + rng.normal() as f32 * 3.0;
            (deg, rng.range(0.08, 0.92) as f32, edge < 0.0)
        })
        .collect()
}

fn angle_x(deg: f32, sincos: bool) -> Vec<f32> {
    if sincos {
        let r = deg.to_radians();
        vec![r.sin(), r.cos()]
    } else {
        vec![deg]
    }
}

fn angle_rows(days: &[(f32, f32, bool)], sincos: bool) -> Vec<Row> {
    days.iter().map(|&(d, _, y)| Row::class(angle_x(d, sincos), y)).collect()
}

#[derive(Clone)]
struct AngleRun {
    model: (Dense, Vec<(f32, f32)>),
    test: f32,
    params: usize,
}

static ANGLE_CACHE: Cache<(u64, u32, u32, bool, i32), AngleRun> = Cache::new(Default::default);

fn angle_run(seed: u64, centre: f32, width: f32, sincos: bool, hidden: i32) -> AngleRun {
    memo(&ANGLE_CACHE, (seed, centre.to_bits(), width.to_bits(), sincos, hidden), || {
        let train = angle_rows(&winds(seed, 160, centre, width), sincos);
        let model = learn(&train, hidden as usize, 400, 9);
        let test = accuracy(&model, &angle_rows(&winds(seed ^ 0x7e57, 400, centre, width), sincos));
        AngleRun { params: model.0.params(), model, test }
    })
}

const ANGLE_SEED: u64 = 0x251;
const ANGLE_HIDDEN: [(u64, f32, f32); 3] = [(0x252, 340.0, 25.0), (0x253, 20.0, 25.0), (0x254, 180.0, 40.0)];
pub const ANGLE_TARGET: f32 = 0.93;

fn angle_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let sincos = s.dials[0] == 1;
    let r = angle_run(ANGLE_SEED, 0.0, 40.0, sincos, s.dials[1]);
    winds(ANGLE_SEED, 160, 0.0, 40.0)
        .iter()
        .map(|&(d, h, y)| verdict(&r.model, &Row::class(angle_x(d, sincos), y), (d / 360.0, h)))
        .collect()
}

fn angle_eval(s: &BenchState, lang: Lang) -> Eval {
    let (sincos, hidden) = (s.dials[0] == 1, s.dials[1]);
    let r = angle_run(ANGLE_SEED, 0.0, 40.0, sincos, hidden);
    let mut e = Eval::default();
    let gap = if sincos {
        let (a, b) = (angle_x(359.0, true), angle_x(1.0, true));
        (a[0] - b[0]).hypot(a[1] - b[1])
    } else {
        358.0
    };
    e.info(t(lang, "Distance 359° ↔ 1°", "359° 与 1° 的距离"), format!("{gap:.2}"));
    e.info(t(lang, "Parameters", "参数量"), r.params.to_string());
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(ANGLE_TARGET)), r.test >= ANGLE_TARGET);
    let ok = ANGLE_HIDDEN.iter().filter(|&&(seed, c, w)| angle_run(seed, c, w, sincos, hidden).test >= ANGLE_TARGET).count();
    e.check(t(lang, "Other sectors (3 hidden logs)", "别的扇区（3 份隐藏记录）"), format!("{ok} / 3"), ok == 3);
    let m = &r.model;
    e.field = Some(field(22, |x, _| says(m, &angle_x(x * 360.0, sincos))));
    e.solved = r.test >= ANGLE_TARGET && ok == 3;
    e
}

fn angle_solve(s: &mut BenchState) {
    s.dials = vec![1, 0];
}

static ANGLE_FORMS: [Tr; 2] = [Tr::new("degrees as a number", "角度原值"), Tr::new("sin and cos", "sin 与 cos")];
static ANGLE_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Wind direction as", "风向写成"), 0, &ANGLE_FORMS),
    Dial::num(Tr::new("Hidden units (0 = one neuron)", "隐藏单元（0 = 单个神经元）"), 0, 8, 0, 1.0, 0),
];

pub static ANGLE: Spec = Spec {
    layout: Layout::Plot,
    dials: &ANGLE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: angle_targets,
    click: no_click,
    eval: angle_eval,
    solve: angle_solve,
};

// ---------------------------------------------------------------- 2-6 有用的列

static COLUMNS: [Tr; 12] = [
    Tr::new("wind", "风速"),
    Tr::new("sand", "沙量"),
    Tr::new("dir sin", "风向 sin"),
    Tr::new("dir cos", "风向 cos"),
    Tr::new("pressure", "气压"),
    Tr::new("humidity", "湿度"),
    Tr::new("day number", "日期编号"),
    Tr::new("noise A", "噪声 A"),
    Tr::new("noise B", "噪声 B"),
    Tr::new("noise C", "噪声 C"),
    Tr::new("noise D", "噪声 D"),
    Tr::new("noise E", "噪声 E"),
];

/// 12 columns per day; the label depends on wind, sand, north wind and low pressure.
fn wide_days(seed: u64, n: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let wind = rng.range(0.0, 12.0) as f32;
            let sand = rng.range(0.0, 5000.0) as f32;
            let dir = rng.range(0.0, std::f64::consts::TAU) as f32;
            let pressure = 1010.0 + rng.normal() as f32 * 8.0;
            let humid = rng.range(5.0, 40.0) as f32;
            let score = wind / 12.0 + sand / 5000.0 + dir.cos() * 0.5 - (pressure - 1010.0) / 16.0 + rng.normal() as f32 * 0.12;
            let mut x = vec![wind, sand, dir.sin(), dir.cos(), pressure, humid + score * 2.0, i as f32];
            x.extend((0..5).map(|_| rng.normal() as f32 * 3.0));
            Row::class(x, score > 1.0)
        })
        .collect()
}

fn pick_cols(rows: &[Row], cols: &[usize]) -> Vec<Row> {
    rows.iter().map(|r| Row { x: cols.iter().map(|&c| r.x[c]).collect(), ..r.clone() }).collect()
}

/// |mean(stay) − mean(go)| / pooled std, per column, on the training days.
fn separation(rows: &[Row]) -> Vec<f32> {
    let (pos, neg): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| r.label());
    (0..rows[0].x.len())
        .map(|j| {
            let ms = |set: &[&Row]| {
                let n = set.len().max(1) as f32;
                let m = set.iter().map(|r| r.x[j]).sum::<f32>() / n;
                (m, set.iter().map(|r| (r.x[j] - m).powi(2)).sum::<f32>() / n)
            };
            let ((a, va), (b, vb)) = (ms(&pos), ms(&neg));
            (a - b).abs() / ((va + vb) / 2.0).sqrt().max(1e-6)
        })
        .collect()
}

static USEFUL_CACHE: Cache<(u64, usize, Vec<usize>), f32> = Cache::new(Default::default);

/// Test accuracy of one neuron trained on `n` days using `cols`.
fn useful_run(seed: u64, n: usize, cols: &[usize]) -> f32 {
    if cols.is_empty() {
        return 0.0;
    }
    let mut key: Vec<usize> = cols.to_vec();
    key.sort_unstable();
    memo(&USEFUL_CACHE, (seed, n, key.clone()), || {
        let m = learn(&pick_cols(&wide_days(seed, n), &key), 0, 400, 13);
        accuracy(&m, &pick_cols(&wide_days(seed ^ 0x7e57, 400), &key))
    })
}

const USEFUL_SEED: u64 = 0x261;
const USEFUL_HIDDEN: [(u64, usize); 3] = [(0x262, 60), (0x263, 40), (0x264, 40)];
pub const USEFUL_TARGET: f32 = 0.9;
const USEFUL_LIMIT: usize = 6;

fn useful_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    COLUMNS
        .iter()
        .enumerate()
        .map(|(j, c)| Target::chip(c.get(lang), if s.picks.contains(&j) { Mark::Pos } else { Mark::Neutral }))
        .collect()
}

fn useful_click(s: &mut BenchState, i: usize) {
    if i >= COLUMNS.len() {
        return;
    }
    match s.picks.iter().position(|&p| p == i) {
        Some(k) => {
            s.picks.remove(k);
        }
        None => s.picks.push(i),
    }
}

fn useful_eval(s: &BenchState, lang: Lang) -> Eval {
    let cols = &s.picks;
    let mut e = Eval::default();
    let n = cols.len();
    e.check(t(lang, "Columns ticked", "勾选列数"), format!("{n} ≤ {USEFUL_LIMIT}"), n >= 1 && n <= USEFUL_LIMIT);
    let test = useful_run(USEFUL_SEED, 60, cols);
    e.check(t(lang, "Test accuracy (60 training days)", "测试准确率（训练 60 日）"), format!("{} ≥ {}", pct(test), pct(USEFUL_TARGET)), test >= USEFUL_TARGET);
    let ok = USEFUL_HIDDEN.iter().filter(|&&(seed, k)| useful_run(seed, k, cols) >= USEFUL_TARGET).count();
    e.check(t(lang, "Other years (3 hidden logs)", "别的年份（3 份隐藏记录）"), format!("{ok} / 3"), ok == 3);
    let sep = separation(&wide_days(USEFUL_SEED, 60));
    let top = sep.iter().copied().fold(1.0f32, f32::max);
    e.bars_title = t(lang, "Separation (mean gap / spread)", "区分度（均值差 / 离散度）").into();
    for (j, c) in COLUMNS.iter().enumerate() {
        let mark = if cols.contains(&j) { Mark::Pos } else { Mark::Neutral };
        e.bars.push(Bar { label: c.get(lang).into(), value: sep[j] / top, ghost: None, text: format!("{:.2}", sep[j]), mark });
    }
    e.solved = n >= 1 && n <= USEFUL_LIMIT && test >= USEFUL_TARGET && ok == 3;
    e
}

fn useful_solve(s: &mut BenchState) {
    s.picks = vec![0, 1, 3, 4];
}

pub static USEFUL: Spec = Spec {
    layout: Layout::Row,
    dials: &[],
    toggles: &[],
    fault: None,
    init: no_init,
    targets: useful_targets,
    click: useful_click,
    eval: useful_eval,
    solve: useful_solve,
};

// ---------------------------------------------------------------- 2-7 双胞胎列

/// One log with a twin column. `twin` 0 = wind again in km/h, 1 = sand again in
/// ounces; `order` is the column order; returns rows and column names.
fn twin_log(seed: u64, n: usize, twin: usize, order: &[usize; 4]) -> (Vec<Row>, [Tr; 4]) {
    let names = [
        Tr::new("wind m/s", "风速 米/秒"),
        Tr::new("sand g", "沙量 克"),
        Tr::new("humidity", "湿度"),
        if twin == 0 { Tr::new("wind km/h", "风速 公里/时") } else { Tr::new("sand oz", "沙量 盎司") },
    ];
    let mut rng = Rng::new(seed);
    let rows = (0..n)
        .map(|_| {
            let (w, s, stay) = base_day(&mut rng);
            let humid = rng.range(5.0, 40.0) as f32;
            let copy = if twin == 0 { w * 3.6 + rng.normal() as f32 * 0.2 } else { s / 28.35 + rng.normal() as f32 * 1.5 };
            let raw = [w, s, humid, copy];
            Row::class(order.iter().map(|&c| raw[c]).collect(), stay)
        })
        .collect();
    (rows, order.map(|c| names[c]))
}

fn corr(rows: &[Row]) -> Vec<f32> {
    let st = stats(rows);
    let k = st.len();
    let n = rows.len() as f32;
    let mut m = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            m[a * k + b] = rows.iter().map(|r| (r.x[a] - st[a].0) * (r.x[b] - st[b].0)).sum::<f32>() / n / (st[a].1 * st[b].1);
        }
    }
    m
}

/// The first pair (a < b) with |r| ≥ 0.98.
fn twin_pair(rows: &[Row]) -> Option<(usize, usize)> {
    let m = corr(rows);
    let k = rows[0].x.len();
    (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b))).find(|&(a, b)| m[a * k + b].abs() >= 0.98)
}

/// Scales with `st`, then 0 = keeps both, 1 = drops the second of the pair, 2 = averages the pair.
fn untwin(rows: &[Row], st: &[(f32, f32)], pair: Option<(usize, usize)>, how: i32) -> Vec<Row> {
    let mut rows = scaled(rows, st);
    if let (Some((a, b)), 1 | 2) = (pair, how) {
        for r in &mut rows {
            if how == 2 {
                r.x[a] = (r.x[a] + r.x[b]) / 2.0;
            }
            r.x.remove(b);
        }
    }
    rows
}

#[derive(Clone)]
struct TwinRun {
    /// Largest spread of one column's weight over the training seeds.
    spread: f32,
    test: f32,
    weights: Vec<Vec<f32>>,
}

static TWIN_CACHE: Cache<(u64, usize, [usize; 4], u64, i32), TwinRun> = Cache::new(Default::default);

fn twin_run(seed: u64, twin: usize, order: [usize; 4], seeds: u64, how: i32) -> TwinRun {
    memo(&TWIN_CACHE, (seed, twin, order, seeds, how), || {
        let (raw, _) = twin_log(seed, 120, twin, &order);
        let (pair, st) = (twin_pair(&raw), stats(&raw));
        let train = untwin(&raw, &st, pair, how);
        let test = untwin(&twin_log(seed ^ 0x7e57, 400, twin, &order).0, &st, pair, how);
        let mut weights = vec![];
        let mut acc = 0.0;
        for k in 0..5 {
            let mut net = Dense::new(&[train[0].x.len(), 1], Fx::Tanh, Out::Sigmoid, 3.0, seeds + k);
            fit(&mut net, &train, Loss::Xent, Opt::Sgd, 1.0, 300);
            acc += net.accuracy(&test) / 5.0;
            weights.push(net.layers[0].0.clone());
        }
        let spread = (0..weights[0].len())
            .map(|j| {
                let col = weights.iter().map(|w| w[j]);
                col.clone().fold(f32::MIN, f32::max) - col.fold(f32::MAX, f32::min)
            })
            .fold(0.0, f32::max);
        TwinRun { spread, test: acc, weights }
    })
}

const TWIN_PUBLIC: (u64, usize, [usize; 4]) = (0x271, 0, [0, 1, 2, 3]);
const TWIN_HIDDEN: [(u64, usize, [usize; 4]); 3] = [(0x272, 1, [3, 0, 2, 1]), (0x273, 1, [1, 3, 0, 2]), (0x274, 0, [2, 3, 1, 0])];
const TWIN_SEEDS: u64 = 0x2710;
const TWIN_HIDDEN_SEEDS: u64 = 0x2720;
pub const TWIN_DELTA: f32 = 0.5;
pub const TWIN_TARGET: f32 = 0.93;

/// Column pairs in chip order.
fn pairs() -> Vec<(usize, usize)> {
    (0..4).flat_map(|a| (a + 1..4).map(move |b| (a, b))).collect()
}

fn twins_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    let (seed, twin, order) = TWIN_PUBLIC;
    let (rows, names) = twin_log(seed, 120, twin, &order);
    let m = corr(&rows);
    pairs()
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| {
            let mark = if s.picks.contains(&i) { Mark::Done } else { Mark::Neutral };
            Target::chip(format!("{} × {}  r = {:.2}", names[a].get(lang), names[b].get(lang), m[a * 4 + b]), mark)
        })
        .collect()
}

fn twins_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let (seed, twin, order) = TWIN_PUBLIC;
    let twin_at = twin_pair(&twin_log(seed, 120, twin, &order).0);
    if pairs().get(i).copied() == twin_at && twin_at.is_some() {
        s.evidence = true;
        s.picks.push(i);
    } else {
        s.wrong += 1;
    }
}

fn twins_eval(s: &BenchState, lang: Lang) -> Eval {
    let how = s.dials[0];
    let (seed, twin, order) = TWIN_PUBLIC;
    let r = twin_run(seed, twin, order, TWIN_SEEDS, how);
    let mut e = Eval::default();
    e.info(t(lang, "Columns used", "使用的列"), r.weights[0].len().to_string());
    e.check(t(lang, "Weight spread over 5 training runs", "5 次训练的权重最大差"), format!("{:.2} ≤ {TWIN_DELTA}", r.spread), r.spread <= TWIN_DELTA);
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(TWIN_TARGET)), r.test >= TWIN_TARGET);
    let ok = TWIN_HIDDEN
        .iter()
        .filter(|&&(sd, tw, ord)| {
            let h = twin_run(sd, tw, ord, TWIN_HIDDEN_SEEDS, how);
            h.spread <= TWIN_DELTA && h.test >= TWIN_TARGET
        })
        .count();
    e.check(t(lang, "Other logs (3 hidden, shuffled columns)", "别的记录（3 份隐藏，列序打乱）"), format!("{ok} / 3"), ok == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    let (raw, names) = twin_log(seed, 120, twin, &order);
    let pair = twin_pair(&raw);
    let kept: Vec<usize> = (0..4).filter(|&j| how == 0 || pair.is_none_or(|p| p.1 != j)).collect();
    e.bars_title = t(lang, "Each column's weight, 5 runs (range)", "各列权重，5 次训练（范围）").into();
    let top = r.weights.iter().flatten().fold(1.0f32, |m, w| m.max(w.abs()));
    for (j, &c) in kept.iter().enumerate() {
        let lo = r.weights.iter().map(|w| w[j]).fold(f32::MAX, f32::min);
        let hi = r.weights.iter().map(|w| w[j]).fold(f32::MIN, f32::max);
        let mark = if hi - lo > TWIN_DELTA { Mark::Hot } else { Mark::Done };
        let label = if how == 2 && pair.is_some_and(|p| p.0 == c) { t(lang, "merged pair", "合并的一对").to_string() } else { names[c].get(lang).to_string() };
        e.bars.push(Bar { label, value: hi.abs().max(lo.abs()) / top, ghost: Some(lo.abs().min(hi.abs()) / top), text: format!("{lo:.1} … {hi:.1}"), mark });
    }
    e.solved = s.evidence && r.spread <= TWIN_DELTA && r.test >= TWIN_TARGET && ok == 3;
    e
}

fn twins_solve(s: &mut BenchState) {
    let (seed, twin, order) = TWIN_PUBLIC;
    if let Some(p) = twin_pair(&twin_log(seed, 120, twin, &order).0) {
        let i = pairs().iter().position(|&q| q == p).unwrap_or(0);
        twins_click(s, i);
    }
    s.dials[0] = 1;
}

static TWIN_FIXES: [Tr; 3] = [Tr::new("keep both", "两列都留"), Tr::new("drop the second", "删掉后一列"), Tr::new("merge into one", "合成一列")];
static TWINS_DIALS: [Dial; 1] = [Dial::named(Tr::new("The pair with r ≥ 0.98", "r ≥ 0.98 的那一对"), 0, &TWIN_FIXES)];

pub static TWINS: Spec = Spec {
    layout: Layout::Row,
    dials: &TWINS_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Collinear columns: two columns carry the same number, so the neuron can trade weight between them freely and every run lands somewhere else.",
        "共线的列：两列记的是同一个数，神经元可以在两者之间随意挪权重，每次训练都落在不同的地方。",
    )),
    init: no_init,
    targets: twins_targets,
    click: twins_click,
    eval: twins_eval,
    solve: twins_solve,
};

// ---------------------------------------------------------------- 2-8 整理日志

#[derive(Clone, Copy)]
struct Year {
    seed: u64,
    /// Chance a heavy-sand day is missing (light days: a fifth of it).
    gap: f64,
    share_b: f64,
    /// Centre of the dangerous wind sector, degrees.
    sector: f32,
}

const YEAR_PUBLIC: Year = Year { seed: 0x281, gap: 0.35, share_b: 0.3, sector: 0.0 };
const YEAR_HIDDEN: Year = Year { seed: 0x282, gap: 0.40, share_b: 0.45, sector: 30.0 };

/// One raw day of the messy log.
#[derive(Clone, Copy)]
struct Raw {
    wind: f32,
    sand: Option<f32>,
    dir: f32,
    b: bool,
    /// The clerk's km/h copy of the wind column, errors included.
    kmh: f32,
    junk: [f32; 2],
    stay: bool,
    /// Clearly dangerous: the caravan must not leave.
    danger: bool,
}

fn messy(y: Year, n: usize, salt: u64) -> Vec<Raw> {
    let mut rng = Rng::new(y.seed ^ salt);
    (0..n)
        .map(|i| {
            let (w, s, _) = base_day(&mut rng);
            let dir = rng.range(0.0, 360.0) as f32;
            let off = ((dir - y.sector).rem_euclid(360.0) + 180.0).rem_euclid(360.0) - 180.0;
            let score = w / 12.0 * 0.4 + s / 5000.0 * 0.4 + off.to_radians().cos() * 0.25 + rng.normal() as f32 * 0.03;
            let b = rng.chance(y.share_b);
            let mut wind = if b { w * 3.6 } else { w };
            if i % 37 == 11 {
                wind = 999.0;
            }
            let missing = rng.chance(if s > 2500.0 { y.gap } else { y.gap / 5.0 });
            let junk = [rng.normal() as f32, rng.range(0.0, 100.0) as f32];
            Raw { wind, sand: (!missing).then_some(s), dir, b, kmh: wind * 3.6, junk, stay: score > 0.4, danger: score > 0.6 }
        })
        .collect()
}

/// The player's cleaning recipe.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Recipe {
    convert: bool,
    clip: bool,
    impute: bool,
    sincos: bool,
    drop_twin: bool,
    drop_junk: bool,
    hidden: i32,
}

fn recipe(s: &BenchState) -> Recipe {
    let g = |i: usize| s.toggles.get(i).copied().unwrap_or(false);
    Recipe { convert: g(0), clip: g(1), impute: g(2), sincos: g(3), drop_twin: g(4), drop_junk: g(5), hidden: s.dials[0] }
}

fn clean(days: &[Raw], r: Recipe, sand_mean: f32) -> Vec<Row> {
    days.iter()
        .map(|d| {
            let mut wind = if r.convert && d.b { d.wind / 3.6 } else { d.wind };
            let mut kmh = d.kmh;
            if r.clip {
                wind = wind.min(15.0);
                kmh = kmh.min(54.0);
            }
            let mut x = vec![wind, d.sand.unwrap_or(if r.impute { sand_mean } else { 0.0 })];
            if r.impute {
                x.push(if d.sand.is_none() { 1.0 } else { 0.0 });
            }
            if r.sincos {
                let a = d.dir.to_radians();
                x.extend([a.sin(), a.cos()]);
            } else {
                x.push(d.dir);
            }
            if !r.drop_twin {
                x.push(kmh);
            }
            if !r.drop_junk {
                x.extend(d.junk);
            }
            Row::class(x, d.stay)
        })
        .collect()
}

#[derive(Clone)]
struct ForgeRun {
    model: (Dense, Vec<(f32, f32)>),
    mean: f32,
    test: f32,
    /// Dangerous test days the model sent out.
    sent: usize,
    danger: usize,
    params: usize,
}

static FORGE_CACHE: Cache<(u64, Recipe), ForgeRun> = Cache::new(Default::default);

fn forge_run(y: Year, r: Recipe) -> ForgeRun {
    memo(&FORGE_CACHE, (y.seed, r), || {
        let days = messy(y, 400, 0);
        let mean = observed_mean(&days.iter().map(|d| (0.0, d.sand, false)).collect::<Vec<_>>());
        let model = learn(&clean(&days, r, mean), r.hidden as usize, 400, 17);
        let test_days = messy(y, 200, 0x7e57);
        let test_rows = clean(&test_days, r, mean);
        let test = accuracy(&model, &test_rows);
        let danger = test_days.iter().filter(|d| d.danger).count();
        let sent = test_days.iter().zip(&test_rows).filter(|(d, row)| d.danger && says(&model, &row.x) <= 0.5).count();
        ForgeRun { params: model.0.params(), model, mean, test, sent, danger }
    })
}

pub const FORGE_TARGET: f32 = 0.91;
pub const FORGE_PARAMS: usize = 30;

fn forge_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = recipe(s);
    let run = forge_run(YEAR_PUBLIC, r);
    let days = messy(YEAR_PUBLIC, 200, 0x7e57);
    clean(&days, r, run.mean)
        .iter()
        .zip(&days)
        .map(|(row, d)| {
            let mut t = verdict(&run.model, row, (d.dir / 360.0, d.sand.map_or(0.02, |v| v / 5000.0)));
            if d.danger && says(&run.model, &row.x) <= 0.5 {
                t.mark = Mark::Hot;
            }
            t
        })
        .collect()
}

fn forge_eval(s: &BenchState, lang: Lang) -> Eval {
    let r = recipe(s);
    let run = forge_run(YEAR_PUBLIC, r);
    let days = messy(YEAR_PUBLIC, 400, 0);
    let mut e = Eval::default();
    let count = |f: &dyn Fn(&Raw) -> bool| days.iter().filter(|d| f(d)).count();
    e.info(t(lang, "Sand missing · station B · jammed 999", "沙量缺漏 · B 站 · 卡死 999"), format!("{} · {} · {}", count(&|d| d.sand.is_none()), count(&|d| d.b), count(&|d| d.wind >= 999.0)));
    e.check(t(lang, "Parameters", "参数量"), format!("{} ≤ {FORGE_PARAMS}", run.params), run.params <= FORGE_PARAMS);
    e.check(t(lang, "Test accuracy (200 days)", "测试准确率（200 日）"), format!("{} ≥ {}", pct(run.test), pct(FORGE_TARGET)), run.test >= FORGE_TARGET);
    e.check(t(lang, "Dangerous days sent out", "危险日被放行"), format!("{} / {}", run.sent, run.danger), run.sent == 0);
    let h = forge_run(YEAR_HIDDEN, r);
    let next = h.test >= FORGE_TARGET && h.sent == 0;
    e.check(t(lang, "Next year's log (hidden)", "下一年的记录（隐藏）"), if next { t(lang, "passes", "通过") } else { t(lang, "fails", "不通过") }, next);
    e.solved = run.params <= FORGE_PARAMS && run.test >= FORGE_TARGET && run.sent == 0 && next;
    e
}

fn forge_solve(s: &mut BenchState) {
    s.toggles = vec![true; 6];
    s.dials[0] = 0;
}

static FORGE_DIALS: [Dial; 1] = [Dial::num(Tr::new("Hidden units (0 = one neuron)", "隐藏单元（0 = 单个神经元）"), 0, 8, 0, 1.0, 0)];
static FORGE_TOGGLES: [Tr; 6] = [
    Tr::new("Station B: wind ÷ 3.6", "B 站：风速 ÷ 3.6"),
    Tr::new("Clip wind at 15 m/s", "风速截断到 15 米/秒"),
    Tr::new("Missing sand: mean + flag", "缺漏沙量：均值 + 标记"),
    Tr::new("Direction as sin · cos", "风向写成 sin · cos"),
    Tr::new("Drop the km/h twin column", "删掉公里/时双胞胎列"),
    Tr::new("Drop the unrelated columns", "删掉无关列"),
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
