//! 第 3 章新增关卡（syllabus.md §3）：损失与回归。橘爷的用水记录：
//! 平方（3-1）、最小二乘（3-2）、绝对值（3-3）、坏日子（3-4 故障）、
//! 交叉熵（3-5）、softmax（3-6）、平坦的损失（3-7 故障）、水量预估（3-8 委托）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::{Dense, Fx, Loss, Opt, Out, Row, fit, sigmoid, stats};
use super::fit::field;
use super::{Bar, BenchState, Cache, Curve, Dial, Eval, Image, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c03-mse", "c03-lsq", "c03-mae", "c03-bad-day", "c03-logloss", "c03-softmax", "c03-flat", "c03-forge"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c03-mse" => &MSE,
        "c03-lsq" => &LSQ,
        "c03-mae" => &MAE,
        "c03-bad-day" => &BAD_DAY,
        "c03-logloss" => &LOGLOSS,
        "c03-softmax" => &SOFTMAX,
        "c03-flat" => &FLAT,
        "c03-forge" => &WATER,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

type Pts = Vec<(f32, f32)>;

fn mse(p: &[(f32, f32)], a: f32, b: f32) -> f32 {
    p.iter().map(|&(x, y)| (a * x + b - y).powi(2)).sum::<f32>() / p.len().max(1) as f32
}

fn mae(p: &[(f32, f32)], a: f32, b: f32) -> f32 {
    p.iter().map(|&(x, y)| (a * x + b - y).abs()).sum::<f32>() / p.len().max(1) as f32
}

/// Ordinary least squares, `y ≈ a·x + b`.
fn ols(p: &[(f32, f32)]) -> (f32, f32) {
    let n = p.len().max(1) as f32;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f32>() / n, p.iter().map(|q| q.1).sum::<f32>() / n);
    let sxy: f32 = p.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f32 = p.iter().map(|&(x, _)| (x - mx).powi(2)).sum::<f32>().max(1e-9);
    let a = sxy / sxx;
    (a, my - a * mx)
}

/// Least absolute deviations: the best line passes through two of the points.
fn lad(p: &[(f32, f32)]) -> (f32, f32) {
    let mut best = (f32::MAX, ols(p));
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            let dx = p[j].0 - p[i].0;
            if dx.abs() < 1e-6 {
                continue;
            }
            let a = (p[j].1 - p[i].1) / dx;
            let b = p[i].1 - a * p[i].0;
            let e = mae(p, a, b);
            if e < best.0 {
                best = (e, (a, b));
            }
        }
    }
    best.1
}

/// `y = a·x + b` in plot space as the view's `w0·x + w1·y + c = 0`.
fn as_line(a: f32, b: f32) -> [f32; 3] {
    [a, -1.0, b]
}

fn dot(x: f32, y: f32, mark: Mark) -> Target {
    Target::at(x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), mark)
}

/// Line from two dials: slope ×0.01, intercept ×0.01.
fn line_of(s: &BenchState) -> (f32, f32) {
    (s.dials[0] as f32 * 0.01, s.dials[1] as f32 * 0.01)
}

/// The dial setting closest to the best line `ab` under `cost`.
fn snap(ab: (f32, f32), cost: impl Fn(f32, f32) -> f32) -> [i32; 2] {
    let (ca, cb) = ((ab.0 * 100.0).round() as i32, (ab.1 * 100.0).round() as i32);
    let mut best = (f32::MAX, [ca, cb]);
    for da in -2..=2 {
        for db in -2..=2 {
            let c = cost((ca + da) as f32 * 0.01, (cb + db) as f32 * 0.01);
            if c < best.0 {
                best = (c, [ca + da, cb + db]);
            }
        }
    }
    best.1
}

// ---------------------------------------------------------------- 3-1 平方的价钱

/// Water used (scaled) against people × days (scaled); one heavy day.
fn water(seed: u64, n: usize) -> Pts {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let x = rng.range(0.05, 0.95) as f32;
            let extra = if i == n / 3 { 0.18 } else { 0.0 };
            (x, 0.12 + 0.68 * x + rng.normal() as f32 * 0.04 + extra)
        })
        .collect()
}

const MSE_SEED: u64 = 0x311;
const MSE_HIDDEN: [u64; 3] = [0x312, 0x313, 0x314];
pub const MSE_EPS: f32 = 0.05;
const MSE_HIDDEN_EPS: f32 = 0.25;

/// Squares of the residuals, drawn as outlines; the biggest is hot.
fn squares(p: &[(f32, f32)], a: f32, b: f32) -> Vec<Curve> {
    let worst = p.iter().map(|&(x, y)| (a * x + b - y).abs()).fold(0.0f32, f32::max);
    p.iter()
        .map(|&(x, y)| {
            let (f, r) = (a * x + b, a * x + b - y);
            let side = if x + r.abs() <= 1.0 { r.abs() } else { -r.abs() };
            let pts = vec![(x, y), (x + side, y), (x + side, f), (x, f), (x, y)];
            Curve::new("", pts, if r.abs() >= worst - 1e-6 { Mark::Hot } else { Mark::Neutral })
        })
        .collect()
}

fn mse_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (a, b) = line_of(s);
    water(MSE_SEED, 20).iter().map(|&(x, y)| dot(x, y, if (a * x + b - y).abs() > 0.1 { Mark::Hot } else { Mark::Pos })).collect()
}

fn mse_ratio(seed: u64, n: usize, a: f32, b: f32) -> f32 {
    let p = water(seed, n);
    let (oa, ob) = ols(&p);
    mse(&p, a, b) / mse(&p, oa, ob).max(1e-9)
}

fn mse_eval(s: &BenchState, lang: Lang) -> Eval {
    let (a, b) = line_of(s);
    let p = water(MSE_SEED, 20);
    let (oa, ob) = ols(&p);
    let mut e = Eval::default();
    e.info(t(lang, "Line", "直线"), format!("y = {a:.2}·x + {b:.2}"));
    e.info(t(lang, "Mean squared error", "均方误差"), format!("{:.4}", mse(&p, a, b)));
    let ratio = mse(&p, a, b) / mse(&p, oa, ob);
    e.check(t(lang, "Compared with the best line", "与最优线相比"), format!("×{ratio:.2} ≤ ×{:.2}", 1.0 + MSE_EPS), ratio <= 1.0 + MSE_EPS);
    let ok = MSE_HIDDEN.iter().filter(|&&seed| mse_ratio(seed, 40, a, b) <= 1.0 + MSE_HIDDEN_EPS).count();
    e.check(t(lang, "New days (3 hidden logs, 40 days)", "新的日子（3 份隐藏记录，各 40 日）"), format!("{ok} / 3"), ok == 3);
    e.line = Some(as_line(a, b));
    e.curves = squares(&p, a, b);
    e.solved = ratio <= 1.0 + MSE_EPS && ok == 3;
    e
}

fn mse_solve(s: &mut BenchState) {
    let p = water(MSE_SEED, 20);
    s.dials = snap(ols(&p), |a, b| mse(&p, a, b)).to_vec();
}

static LINE_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Slope a", "斜率 a"), -50, 150, 20, 0.01, 2),
    Dial::num(Tr::new("Intercept b", "截距 b"), -50, 100, 40, 0.01, 2),
];

pub static MSE: Spec = Spec {
    layout: Layout::Plot,
    dials: &LINE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: mse_targets,
    click: no_click,
    eval: mse_eval,
    solve: mse_solve,
};

// ---------------------------------------------------------------- 3-2 最小二乘

/// `n` points: a share on the line y = 0.2 + 0.5x exactly, three far points above it,
/// the rest scattered around it.
fn crowd(seed: u64, n: usize, on_line: f32) -> Pts {
    let mut rng = Rng::new(seed);
    let k = (n as f32 * on_line).round() as usize;
    (0..n)
        .map(|i| {
            let x = (i as f32 + 0.5) / n as f32 * 0.9 + 0.05 + rng.range(-0.02, 0.02) as f32;
            let base = 0.2 + 0.5 * x;
            let y = if i % (n / k.max(1)).max(1) == 0 && i / (n / k.max(1)).max(1) < k {
                base
            } else if i % 3 == 1 {
                base + 0.28 + rng.range(0.0, 0.06) as f32
            } else {
                base + rng.normal() as f32 * 0.05
            };
            (x, y)
        })
        .collect()
}

const LSQ_SEED: u64 = 0x321;
const LSQ_HIDDEN: [u64; 3] = [0x322, 0x323, 0x324];
pub const LSQ_EPS: f32 = 0.05;
const LSQ_HIDDEN_EPS: f32 = 0.15;

fn rss(p: &[(f32, f32)], a: f32, b: f32) -> f32 {
    mse(p, a, b) * p.len() as f32
}

fn lsq_ratio(p: &[(f32, f32)], a: f32, b: f32) -> f32 {
    let (oa, ob) = ols(p);
    rss(p, a, b) / rss(p, oa, ob).max(1e-9)
}

fn lsq_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (a, b) = line_of(s);
    crowd(LSQ_SEED, 10, 0.5).iter().map(|&(x, y)| dot(x, y, if (a * x + b - y).abs() < 0.01 { Mark::Done } else { Mark::Pos })).collect()
}

/// Residual sum of squares over slope −0.5..1.5 × intercept −0.5..1.0, low = bright.
fn bowl(p: &[(f32, f32)], lang: Lang) -> Image {
    let n = 24;
    let (oa, ob) = ols(p);
    let lo = rss(p, oa, ob).ln();
    let hi = rss(p, 1.5, 1.0).max(rss(p, -0.5, -0.5)).ln();
    let mut px = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            let a = -0.5 + 2.0 * (c as f32 + 0.5) / n as f32;
            let b = 1.0 - 1.5 * (r as f32 + 0.5) / n as f32;
            let v = ((rss(p, a, b).ln() - lo) / (hi - lo)).clamp(0.0, 1.0);
            px.push(1.0 - 2.0 * v.sqrt());
        }
    }
    Image { label: t(lang, "Error bowl (slope →, intercept ↑)", "误差碗（斜率 →，截距 ↑）").into(), w: n, px }
}

fn lsq_eval(s: &BenchState, lang: Lang) -> Eval {
    let (a, b) = line_of(s);
    let p = crowd(LSQ_SEED, 10, 0.5);
    let mut e = Eval::default();
    e.info(t(lang, "Line", "直线"), format!("y = {a:.2}·x + {b:.2}"));
    let through = p.iter().filter(|&&(x, y)| (a * x + b - y).abs() < 0.01).count();
    e.info(t(lang, "Points the line passes through", "直线穿过的点"), format!("{through} / 10"));
    e.info(t(lang, "Sum of squared residuals", "残差平方和"), format!("{:.4}", rss(&p, a, b)));
    let ratio = lsq_ratio(&p, a, b);
    e.check(t(lang, "Compared with the minimum", "与最小值相比"), format!("×{ratio:.2} ≤ ×{:.2}", 1.0 + LSQ_EPS), ratio <= 1.0 + LSQ_EPS);
    let ok = LSQ_HIDDEN.iter().filter(|&&seed| lsq_ratio(&crowd(seed, 16, 0.3), a, b) <= 1.0 + LSQ_HIDDEN_EPS).count();
    e.check(t(lang, "Other logs (3 hidden, 16 points)", "别的记录（3 份隐藏，各 16 点）"), format!("{ok} / 3"), ok == 3);
    e.line = Some(as_line(a, b));
    e.images.push(bowl(&p, lang));
    e.solved = ratio <= 1.0 + LSQ_EPS && ok == 3;
    e
}

fn lsq_solve(s: &mut BenchState) {
    let p = crowd(LSQ_SEED, 10, 0.5);
    s.dials = snap(ols(&p), |a, b| rss(&p, a, b)).to_vec();
}

pub static LSQ: Spec = Spec {
    layout: Layout::Plot,
    dials: &LINE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: lsq_targets,
    click: no_click,
    eval: lsq_eval,
    solve: lsq_solve,
};

// ---------------------------------------------------------------- 3-3 绝对值的价钱

/// `n` days of water use; a share of them are sandstorm detours using `mult` times as much.
/// Returns (points, detour flags).
fn detours(seed: u64, n: usize, share: f32, mult: f32) -> (Pts, Vec<bool>) {
    let mut rng = Rng::new(seed);
    let k = (n as f32 * share).round() as usize;
    let mut flags = vec![false; n];
    for j in 0..k {
        flags[(j * 7 + 3) * n / (7 * k.max(1)) % n] = true;
    }
    let p = (0..n)
        .map(|i| {
            let x = rng.range(0.05, 0.95) as f32;
            let y = 0.06 + 0.26 * x + rng.normal() as f32 * 0.015;
            (x, if flags[i] { y * mult } else { y })
        })
        .collect();
    (p, flags)
}

/// Mean absolute error over the ordinary (non-detour) days of a fresh test set.
fn calm_mae(seed: u64, share: f32, mult: f32, ab: (f32, f32)) -> f32 {
    let (p, f) = detours(seed ^ 0x7e57, 200, share, mult);
    let calm: Pts = p.iter().zip(&f).filter(|(_, d)| !**d).map(|(q, _)| *q).collect();
    mae(&calm, ab.0, ab.1)
}

fn fit_line(p: &[(f32, f32)], how: i32) -> (f32, f32) {
    if how == 1 { lad(p) } else { ols(p) }
}

const MAE_SEED: u64 = 0x331;
const MAE_HIDDEN: [(u64, f32, f32); 3] = [(0x332, 0.1, 2.5), (0x333, 0.2, 2.5), (0x334, 0.2, 4.0)];
pub const MAE_TARGET: f32 = 0.02;

fn mae_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (p, f) = detours(MAE_SEED, 30, 0.1, 2.5);
    let ab = fit_line(&p, s.dials[0]);
    p.iter()
        .zip(&f)
        .map(|(&(x, y), &d)| dot(x, y, if d { Mark::Neg } else if (ab.0 * x + ab.1 - y).abs() > 0.04 { Mark::Hot } else { Mark::Pos }))
        .collect()
}

fn mae_eval(s: &BenchState, lang: Lang) -> Eval {
    let how = s.dials[0];
    let (p, f) = detours(MAE_SEED, 30, 0.1, 2.5);
    let calm: Pts = p.iter().zip(&f).filter(|(_, d)| !**d).map(|(q, _)| *q).collect();
    let (a_ab, b_ab) = (fit_line(&p, how), fit_line(&calm, how));
    let (ea, eb) = (calm_mae(MAE_SEED, 0.1, 2.5, a_ab), calm_mae(MAE_SEED, 0.0, 1.0, b_ab));
    let mut e = Eval::default();
    e.info(t(lang, "Sandstorm detours", "沙暴绕路日"), format!("{} / 30", f.iter().filter(|d| **d).count()));
    e.check(t(lang, "Ordinary-day error, case A (with detours)", "平日误差 · 案例 A（含绕路日）"), format!("{ea:.3} ≤ {MAE_TARGET}"), ea <= MAE_TARGET);
    e.check(t(lang, "Ordinary-day error, case B (no detours)", "平日误差 · 案例 B（无绕路日）"), format!("{eb:.3} ≤ {MAE_TARGET}"), eb <= MAE_TARGET);
    let ok = MAE_HIDDEN
        .iter()
        .filter(|&&(seed, sh, m)| calm_mae(seed, sh, m, fit_line(&detours(seed, 30, sh, m).0, how)) <= MAE_TARGET)
        .count();
    e.check(t(lang, "Other seasons (3 hidden logs)", "别的季节（3 份隐藏记录）"), format!("{ok} / 3"), ok == 3);
    e.line = Some(as_line(a_ab.0, a_ab.1));
    let (oa, ob) = ols(&p);
    e.curves.push(Curve::new(t(lang, "squared-error line", "平方误差的线"), vec![(0.0, ob), (1.0, oa + ob)], Mark::Neutral).dashed());
    e.solved = ea <= MAE_TARGET && eb <= MAE_TARGET && ok == 3;
    e
}

fn mae_solve(s: &mut BenchState) {
    s.dials[0] = 1;
}

static LOSSES: [Tr; 2] = [Tr::new("squared error (MSE)", "平方误差（MSE）"), Tr::new("absolute error (MAE)", "绝对误差（MAE）")];
static MAE_DIALS: [Dial; 1] = [Dial::named(Tr::new("Loss", "损失"), 0, &LOSSES)];

pub static MAE: Spec = Spec {
    layout: Layout::Plot,
    dials: &MAE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: mae_targets,
    click: no_click,
    eval: mae_eval,
    solve: mae_solve,
};

// ---------------------------------------------------------------- 3-4 一个坏日子

/// 40 days of water use; `bad` days (from day 23 on, every 9th) got a lost caravan's
/// resupply on top, `size` times the scale.
fn bad_log(seed: u64, bad: usize, size: f32) -> (Pts, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let mut p: Pts = (0..40)
        .map(|i| {
            let x = i as f32 / 39.0 * 0.9 + 0.05;
            (x, 0.15 + 0.35 * x + 0.06 * (x * 5.0).sin() + rng.normal() as f32 * 0.015)
        })
        .collect();
    let days: Vec<usize> = (0..bad).map(|k| 22 + k * 9).collect();
    for &d in &days {
        p[d].1 += 1.2 * size;
    }
    (p, days)
}

fn rows_of(p: &[(f32, f32)]) -> Vec<Row> {
    p.iter().map(|&(x, y)| Row::new(vec![x], vec![y])).collect()
}

/// A small regression net; `hidden` 0 = a line.
fn regress(p: &[(f32, f32)], loss: Loss, hidden: usize, drop: Option<usize>) -> Dense {
    let mut rows = rows_of(p);
    if let Some(d) = drop {
        rows[d].w = 0.0;
    }
    let sizes = if hidden == 0 { vec![1, 1] } else { vec![1, hidden, 1] };
    let mut net = Dense::new(&sizes, Fx::Tanh, Out::Linear, 1.0, 21);
    fit(&mut net, &rows, loss, Opt::Adam, 0.03, 800);
    net
}

/// The day whose removal moves the least-squares line the most.
fn most_influential(p: &[(f32, f32)]) -> usize {
    let full = ols(p);
    (0..p.len())
        .map(|i| {
            let rest: Pts = p.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, q)| *q).collect();
            let (a, b) = ols(&rest);
            (i, (a - full.0).abs() + (b - full.1).abs())
        })
        .fold((0, f32::MIN), |m, v| if v.1 > m.1 { v } else { m })
        .0
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct BadFix {
    mae: bool,
    hidden: i32,
    drop: bool,
}

fn bad_fix(s: &BenchState) -> BadFix {
    BadFix { mae: s.dials[0] == 1, hidden: s.dials[1], drop: s.toggles[0] }
}

#[derive(Clone)]
struct BadRun {
    net: Dense,
    calm: f32,
}

static BAD_CACHE: Cache<(u64, usize, u32, BadFix), BadRun> = Cache::new(Default::default);

fn bad_run(seed: u64, bad: usize, size: f32, fix: BadFix) -> BadRun {
    memo(&BAD_CACHE, (seed, bad, size.to_bits(), fix), || {
        let (p, days) = bad_log(seed, bad, size);
        let drop = fix.drop.then(|| most_influential(&p));
        let net = regress(&p, if fix.mae { Loss::Mae } else { Loss::Mse }, fix.hidden as usize, drop);
        let calm = p.iter().enumerate().filter(|(i, _)| !days.contains(i)).map(|(_, &(x, y))| (net.p(&[x]) - y).abs()).sum::<f32>() / (40 - days.len()) as f32;
        BadRun { net, calm }
    })
}

const BAD_SEED: u64 = 0x341;
const BAD_HIDDEN: [(u64, usize, f32); 3] = [(0x342, 1, 0.5), (0x343, 2, 1.0), (0x344, 1, 2.0)];
pub const BAD_TARGET: f32 = 0.03;

fn bad_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (p, _) = bad_log(BAD_SEED, 1, 1.0);
    let r = bad_run(BAD_SEED, 1, 1.0, bad_fix(s));
    p.iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let mark = if s.picks.contains(&i) { Mark::Done } else if (r.net.p(&[x]) - y).abs() > 0.05 { Mark::Hot } else { Mark::Pos };
            dot(x, y.min(0.98), mark)
        })
        .collect()
}

fn bad_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    if i == most_influential(&bad_log(BAD_SEED, 1, 1.0).0) {
        s.evidence = true;
        s.picks.push(i);
    } else {
        s.wrong += 1;
    }
}

fn bad_eval(s: &BenchState, lang: Lang) -> Eval {
    let fix = bad_fix(s);
    let r = bad_run(BAD_SEED, 1, 1.0, fix);
    let mut e = Eval::default();
    e.info(t(lang, "Days dropped", "剔除的日子"), if fix.drop { "1" } else { "0" });
    e.check(t(lang, "Ordinary-day error", "平日误差"), format!("{:.3} ≤ {BAD_TARGET}", r.calm), r.calm <= BAD_TARGET);
    let ok = BAD_HIDDEN.iter().filter(|&&(seed, k, m)| bad_run(seed, k, m, fix).calm <= BAD_TARGET).count();
    e.check(t(lang, "Other logs (3 hidden, 1–2 bad days)", "别的记录（3 份隐藏，1–2 个坏日子）"), format!("{ok} / 3"), ok == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    let net = &r.net;
    let pts = (0..=60).map(|i| (i as f32 / 60.0, net.p(&[i as f32 / 60.0]))).collect();
    e.curves.push(Curve::new(t(lang, "forecast", "预估"), pts, Mark::Pos));
    e.solved = s.evidence && r.calm <= BAD_TARGET && ok == 3;
    e
}

fn bad_solve(s: &mut BenchState) {
    bad_click(s, most_influential(&bad_log(BAD_SEED, 1, 1.0).0));
    s.dials = vec![1, 12];
}

static BAD_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Loss", "损失"), 0, &LOSSES),
    Dial::num(Tr::new("Hidden units (0 = a line)", "隐藏单元（0 = 直线）"), 0, 12, 12, 1.0, 0),
];
static BAD_TOGGLES: [Tr; 1] = [Tr::new("Drop the most influential day", "剔除影响最大的那一日")];

pub static BAD_DAY: Spec = Spec {
    layout: Layout::Plot,
    dials: &BAD_DIALS,
    toggles: &BAD_TOGGLES,
    fault: Some(Tr::new(
        "An outlier: one resupply day weighs more in the squared error than all the ordinary days, and the forecast bends towards it.",
        "离群样本：一次补给日在平方误差里比所有平日加起来还重，预估被它拽弯了。",
    )),
    init: no_init,
    targets: bad_targets,
    click: bad_click,
    eval: bad_eval,
    solve: bad_solve,
};

// ---------------------------------------------------------------- 3-5 自信的代价

/// (wind 0..10, stay?, mislabelled?) — go days around 3.5, stay days around 6.5;
/// `flip` of them carry the wrong label, `stay_share` of them are stay days.
fn labelled(seed: u64, n: usize, flip: f32, stay_share: f64) -> Vec<(f32, bool, bool)> {
    let mut rng = Rng::new(seed);
    let k = (n as f32 * flip).round() as usize;
    (0..n)
        .map(|i| {
            let stay = rng.chance(stay_share);
            let x = ((if stay { 6.5 } else { 3.5 }) + rng.normal() * 1.1).clamp(0.2, 9.8) as f32;
            let wrong = i * k / n != (i + 1) * k / n;
            (x, stay != wrong, wrong)
        })
        .collect()
}

fn xent(theta: f32, w: f32, d: &[(f32, bool, bool)]) -> f32 {
    d.iter().map(|&(x, y, _)| point_xent(sigmoid(w * (x - theta)), y)).sum::<f32>() / d.len().max(1) as f32
}

fn point_xent(p: f32, y: bool) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    -(if y { p } else { 1.0 - p }).ln()
}

fn soft_line(s: &BenchState) -> (f32, f32) {
    (s.dials[0] as f32 * 0.1, s.dials[1] as f32 * 0.1)
}

const LOG_SEED: u64 = 0x351;
const LOG_HIDDEN: [(u64, f32, f64); 3] = [(0x352, 0.05, 0.5), (0x353, 0.1, 0.5), (0x354, 0.05, 0.3)];
pub const LOG_TARGET: f32 = 0.5;

fn log_test(seed: u64, flip: f32, share: f64, tw: (f32, f32)) -> f32 {
    xent(tw.0, tw.1, &labelled(seed ^ 0x7e57, 400, flip, share))
}

fn logloss_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (theta, w) = soft_line(s);
    labelled(LOG_SEED, 60, 0.05, 0.5)
        .iter()
        .enumerate()
        .map(|(i, &(x, y, _))| {
            let l = point_xent(sigmoid(w * (x - theta)), y);
            let jitter = (i % 5) as f32 * 0.025;
            let mark = if l > 2.0 { Mark::Hot } else if y { Mark::Neg } else { Mark::Pos };
            dot(x / 10.0, if y { 0.8 + jitter } else { 0.1 + jitter }, mark)
        })
        .collect()
}

fn logloss_eval(s: &BenchState, lang: Lang) -> Eval {
    let (theta, w) = soft_line(s);
    let d = labelled(LOG_SEED, 60, 0.05, 0.5);
    let mut e = Eval::default();
    let total: f32 = d.iter().map(|&(x, y, _)| point_xent(sigmoid(w * (x - theta)), y)).sum();
    let bad: f32 = d.iter().filter(|q| q.2).map(|&(x, y, _)| point_xent(sigmoid(w * (x - theta)), y)).sum();
    e.info(t(lang, "Neuron", "神经元"), format!("σ({w:.1} · (wind − {theta:.1}))"));
    e.info(t(lang, "Loss carried by the 3 mislabelled days", "3 个错标日占的损失"), pct(bad / total.max(1e-9)));
    let sure = d.iter().filter(|&&(x, y, _)| (if y { 1.0 } else { 0.0 } - sigmoid(w * (x - theta))).abs() <= 0.1).count();
    e.info(t(lang, "Days right with ≥ 0.9 confidence", "置信度 ≥ 0.9 且判对的日子"), format!("{sure} / 60"));
    let test = log_test(LOG_SEED, 0.05, 0.5, (theta, w));
    e.check(t(lang, "Test cross-entropy", "测试交叉熵"), format!("{test:.3} ≤ {LOG_TARGET}"), test <= LOG_TARGET);
    let ok = LOG_HIDDEN.iter().filter(|&&(seed, f, sh)| log_test(seed, f, sh, (theta, w)) <= LOG_TARGET).count();
    e.check(t(lang, "Other logs (3 hidden)", "别的记录（3 份隐藏）"), format!("{ok} / 3"), ok == 3);
    let pts = (0..=100).map(|i| (i as f32 / 100.0, sigmoid(w * (i as f32 / 10.0 - theta)))).collect();
    e.curves.push(Curve::new(t(lang, "confidence: stay", "置信度：留守"), pts, Mark::Pos));
    e.field = Some(field(22, |x, _| 0.5 + (sigmoid(w * (x * 10.0 - theta)) - 0.5) * 0.6));
    e.solved = test <= LOG_TARGET && ok == 3;
    e
}

fn logloss_solve(s: &mut BenchState) {
    s.dials = vec![50, 15];
}

static LOG_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Threshold θ (wind)", "阈值 θ（风速）"), 0, 100, 50, 0.1, 1),
    Dial::num(Tr::new("Steepness w", "陡度 w"), 1, 80, 80, 0.1, 1),
];

pub static LOGLOSS: Spec = Spec {
    layout: Layout::Plot,
    dials: &LOG_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: logloss_targets,
    click: no_click,
    eval: logloss_eval,
    solve: logloss_solve,
};

// ---------------------------------------------------------------- 3-6 多选一

/// Route days: (direction 0..1, sand 0..1) → oasis / north / south, with `spread` blur.
fn routes(seed: u64, n: usize, weights: [f64; 3], spread: f64) -> Vec<Row> {
    const CENTRES: [(f64, f64); 3] = [(0.3, 0.3), (0.7, 0.35), (0.5, 0.75)];
    let total: f64 = weights.iter().sum();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let u = rng.f64() * total;
            let k = if u < weights[0] { 0 } else if u < weights[0] + weights[1] { 1 } else { 2 };
            let (cx, cy) = CENTRES[k];
            let x = vec![(cx + rng.normal() * spread).clamp(0.02, 0.98) as f32, (cy + rng.normal() * spread).clamp(0.02, 0.98) as f32];
            let mut y = vec![0.0; 3];
            y[k] = 1.0;
            Row::new(x, y)
        })
        .collect()
}

#[derive(Clone)]
struct RouteRun {
    net: Dense,
    test: f32,
    /// Lowest and highest sum of the three outputs on the test days.
    sums: (f32, f32),
    xent: f32,
}

static ROUTE_CACHE: Cache<(u64, bool, i32), RouteRun> = Cache::new(Default::default);

fn route_run(case: usize, soft: bool, hidden: i32) -> RouteRun {
    let (seed, w, spread) = ROUTE_CASES[case];
    memo(&ROUTE_CACHE, (seed, soft, hidden), || {
        let train = routes(seed, 150, w, spread);
        let test = routes(seed ^ 0x7e57, 300, w, spread);
        let sizes = if hidden == 0 { vec![2, 3] } else { vec![2, hidden as usize, 3] };
        let mut net = Dense::new(&sizes, Fx::Tanh, if soft { Out::Softmax } else { Out::Sigmoid }, 1.0, 23);
        let rows: Vec<Row> = train.iter().map(|r| Row { x: r.x.iter().map(|v| (v - 0.5) * 4.0).collect(), ..r.clone() }).collect();
        let tests: Vec<Row> = test.iter().map(|r| Row { x: r.x.iter().map(|v| (v - 0.5) * 4.0).collect(), ..r.clone() }).collect();
        fit(&mut net, &rows, Loss::Xent, Opt::Adam, 0.05, 400);
        let sums = tests.iter().map(|r| net.predict(&r.x).iter().sum::<f32>()).fold((f32::MAX, f32::MIN), |m, v| (m.0.min(v), m.1.max(v)));
        let xent = tests.iter().map(|r| -net.predict(&r.x)[super::dense::argmax(&r.y)].max(1e-6).ln()).sum::<f32>() / tests.len() as f32;
        RouteRun { test: net.accuracy(&tests), net, sums, xent }
    })
}

const ROUTE_CASES: [(u64, [f64; 3], f64); 4] = [(0x361, [1.0, 1.0, 1.0], 0.1), (0x362, [1.0, 1.0, 1.0], 0.1), (0x363, [5.0, 3.0, 2.0], 0.1), (0x364, [1.0, 1.0, 1.0], 0.13)];
pub const ROUTE_TARGET: f32 = 0.9;

fn route_mark(k: usize) -> Mark {
    [Mark::Pos, Mark::Neg, Mark::Neutral][k]
}

fn softmax_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = route_run(0, s.dials[0] == 1, s.dials[1]);
    routes(ROUTE_CASES[0].0, 150, ROUTE_CASES[0].1, ROUTE_CASES[0].2)
        .iter()
        .map(|row| {
            let p = r.net.predict(&row.x.iter().map(|v| (v - 0.5) * 4.0).collect::<Vec<_>>());
            let k = super::dense::argmax(&row.y);
            dot(row.x[0], row.x[1], if super::dense::argmax(&p) != k { Mark::Hot } else { route_mark(k) })
        })
        .collect()
}

fn softmax_eval(s: &BenchState, lang: Lang) -> Eval {
    let (soft, hidden) = (s.dials[0] == 1, s.dials[1]);
    let r = route_run(0, soft, hidden);
    let mut e = Eval::default();
    e.info(t(lang, "Parameters", "参数量"), r.net.params().to_string());
    e.info(t(lang, "Test cross-entropy", "测试交叉熵"), format!("{:.3}", r.xent));
    let sum_ok = r.sums.0 >= 0.99 && r.sums.1 <= 1.01;
    e.check(t(lang, "Three routes' probabilities add to", "三条路线的概率之和"), format!("{:.2} – {:.2}", r.sums.0, r.sums.1), sum_ok);
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(ROUTE_TARGET)), r.test >= ROUTE_TARGET);
    let ok = (1..4).filter(|&c| route_run(c, soft, hidden).test >= ROUTE_TARGET && route_run(c, soft, hidden).sums.0 >= 0.99).count();
    e.check(t(lang, "Other seasons (3 hidden logs)", "别的季节（3 份隐藏记录）"), format!("{ok} / 3"), ok == 3);
    let net = &r.net;
    e.field = Some(field(22, |x, y| {
        let p = net.predict(&[(x - 0.5) * 4.0, (y - 0.5) * 4.0]);
        0.5 + (p[0] - p[1]) * 0.4
    }));
    e.bars_title = t(lang, "A sandy north-west day", "一个西北风大沙日").into();
    let p = net.predict(&[(0.5 - 0.5) * 4.0, (0.55 - 0.5) * 4.0]);
    for (k, name) in [Tr::new("oasis route", "绿洲线"), Tr::new("north route", "北线"), Tr::new("south route", "南线")].iter().enumerate() {
        e.bars.push(Bar { label: name.get(lang).into(), value: p[k], ghost: None, text: pct(p[k]), mark: route_mark(k) });
    }
    e.solved = sum_ok && r.test >= ROUTE_TARGET && ok == 3;
    e
}

fn softmax_solve(s: &mut BenchState) {
    s.dials = vec![1, 0];
}

static HEADS: [Tr; 2] = [Tr::new("three separate sigmoids", "三个独立 sigmoid"), Tr::new("one softmax", "一个 softmax")];
static SOFTMAX_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Output head", "输出头"), 0, &HEADS),
    Dial::num(Tr::new("Hidden units (0 = none)", "隐藏单元（0 = 不加）"), 0, 8, 0, 1.0, 0),
];

pub static SOFTMAX: Spec = Spec {
    layout: Layout::Plot,
    dials: &SOFTMAX_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: softmax_targets,
    click: no_click,
    eval: softmax_eval,
    solve: softmax_solve,
};

// ---------------------------------------------------------------- 3-7 平坦的损失

/// Two blobs of days in −1..1², stay when u + v > 0.
fn blobs(seed: u64, n: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let stay = i % 2 == 0;
            let c = if stay { 0.45 } else { -0.45 };
            Row::class(vec![c + rng.normal() as f32 * 0.3, c + rng.normal() as f32 * 0.3], stay)
        })
        .collect()
}

/// A neuron started confidently on the wrong side (`init` sets how wrong).
fn wrong_side(init: u64) -> Dense {
    let mut rng = Rng::new(init);
    let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 1.0, init);
    let k = 3.5 + rng.f32() * 1.5;
    let tilt = rng.range(-0.4, 0.4) as f32;
    net.layers[0].0 = vec![-k * (1.0 + tilt), -k * (1.0 - tilt)];
    net.layers[0].1 = vec![rng.range(-0.5, 0.5) as f32];
    net
}

const FLAT_STEPS: usize = 300;

#[derive(Clone)]
struct FlatRun {
    curve: Vec<f32>,
    test: f32,
}

static FLAT_CACHE: Cache<(u64, u64, bool, u32), FlatRun> = Cache::new(Default::default);

fn flat_run(seed: u64, init: u64, xent: bool, lr: f32) -> FlatRun {
    memo(&FLAT_CACHE, (seed, init, xent, lr.to_bits()), || {
        let train = blobs(seed, 80);
        let mut net = wrong_side(init);
        let curve = fit(&mut net, &train, if xent { Loss::Xent } else { Loss::Mse }, Opt::Sgd, lr, FLAT_STEPS);
        FlatRun { curve, test: net.accuracy(&blobs(seed ^ 0x7e57, 300)) }
    })
}

/// Passing: loss at most a fifth of where it started, and the test days right.
fn flat_ok(r: &FlatRun) -> bool {
    r.curve[FLAT_STEPS] <= r.curve[0] * 0.2 && r.test >= FLAT_TARGET
}

/// Steps where the loss is stuck: still above 80% of its start and moving less than 1% over 10 steps.
fn stuck_at(curve: &[f32], k: usize) -> bool {
    k + 10 < curve.len() && curve[k] > 0.8 * curve[0] && (curve[k] - curve[k + 10]).abs() < 0.01 * curve[0]
}

const FLAT_SEED: u64 = 0x371;
const FLAT_INIT: u64 = 0x3710;
pub const FLAT_TARGET: f32 = 0.9;
/// Clickable points on the loss curve, every 10 steps.
const FLAT_EVERY: usize = 10;

fn flat_lr(s: &BenchState) -> f32 {
    [0.05, 0.1, 1.0][s.dials[1].clamp(0, 2) as usize]
}

fn flat_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let r = flat_run(FLAT_SEED, FLAT_INIT, s.dials[0] == 1, flat_lr(s));
    let top = r.curve[0].max(1e-6);
    (0..=FLAT_STEPS / FLAT_EVERY)
        .map(|i| {
            let k = i * FLAT_EVERY;
            let mark = if s.picks.contains(&i) { Mark::Done } else if stuck_at(&r.curve, k) { Mark::Hot } else { Mark::Pos };
            dot(k as f32 / FLAT_STEPS as f32, 0.05 + 0.9 * r.curve[k] / top, mark)
        })
        .collect()
}

fn flat_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let r = flat_run(FLAT_SEED, FLAT_INIT, s.dials[0] == 1, flat_lr(s));
    if stuck_at(&r.curve, i * FLAT_EVERY) {
        s.evidence = true;
        s.picks.push(i);
    } else {
        s.wrong += 1;
    }
}

fn flat_eval(s: &BenchState, lang: Lang) -> Eval {
    let (xent, lr) = (s.dials[0] == 1, flat_lr(s));
    let r = flat_run(FLAT_SEED, FLAT_INIT, xent, lr);
    let mut e = Eval::default();
    let left = r.curve[FLAT_STEPS] / r.curve[0];
    e.info(t(lang, "Loss: start → step 300", "损失：起点 → 第 300 步"), format!("{:.3} → {:.3}", r.curve[0], r.curve[FLAT_STEPS]));
    e.check(t(lang, "Loss left after 300 steps", "300 步后剩下的损失"), format!("{} ≤ 20%", pct(left)), left <= 0.2);
    e.check(t(lang, "Test accuracy", "测试准确率"), format!("{} ≥ {}", pct(r.test), pct(FLAT_TARGET)), r.test >= FLAT_TARGET);
    let mut ok = 0;
    for seed in [0x372u64, 0x373, 0x374] {
        for init in [0x3720u64, 0x3721, 0x3722] {
            ok += usize::from(flat_ok(&flat_run(seed, init, xent, lr)));
        }
    }
    e.check(t(lang, "Other days and starts (9 hidden runs)", "别的日子与起点（9 组隐藏训练）"), format!("{ok} / 9"), ok == 9);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && flat_ok(&r) && ok == 9;
    e
}

fn flat_solve(s: &mut BenchState) {
    let r = flat_run(FLAT_SEED, FLAT_INIT, s.dials[0] == 1, flat_lr(s));
    if let Some(i) = (0..=FLAT_STEPS / FLAT_EVERY).find(|&i| stuck_at(&r.curve, i * FLAT_EVERY)) {
        flat_click(s, i);
    }
    s.dials = vec![1, 1];
}

static FLAT_LOSSES: [Tr; 2] = [Tr::new("squared error", "平方误差"), Tr::new("cross-entropy", "交叉熵")];
static FLAT_RATES: [Tr; 3] = [Tr::new("0.05", "0.05"), Tr::new("0.1", "0.1"), Tr::new("1.0 (×10)", "1.0（×10）")];
static FLAT_DIALS: [Dial; 2] = [Dial::named(Tr::new("Loss", "损失"), 0, &FLAT_LOSSES), Dial::named(Tr::new("Learning rate", "学习率"), 1, &FLAT_RATES)];

pub static FLAT: Spec = Spec {
    layout: Layout::Plot,
    dials: &FLAT_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Squared error on a sigmoid: when the neuron is confidently wrong, the sigmoid is flat there and the gradient all but vanishes.",
        "平方误差配 sigmoid：神经元错得很有把握时，sigmoid 在那里是平的，梯度几乎消失。",
    )),
    init: no_init,
    targets: flat_targets,
    click: flat_click,
    eval: flat_eval,
    solve: flat_solve,
};

// ---------------------------------------------------------------- 3-8 水量预估

#[derive(Clone, Copy)]
struct Season {
    seed: u64,
    warm: f32,
    storms: f64,
}

const SEASON_PUBLIC: Season = Season { seed: 0x381, warm: 0.0, storms: 0.10 };
const SEASON_HIDDEN: Season = Season { seed: 0x382, warm: 3.0, storms: 0.15 };

/// (people, days, temperature, camels) → litres; storm days use 2.5 times as much.
fn trips(z: Season, n: usize, salt: u64) -> Vec<(Row, bool)> {
    let mut rng = Rng::new(z.seed ^ salt);
    (0..n)
        .map(|_| {
            let people = rng.range(4.0, 20.0) as f32;
            let days = rng.range(2.0, 10.0) as f32;
            let temp = rng.range(25.0, 42.0) as f32 + z.warm;
            let camels = rng.range(2.0, 12.0) as f32;
            let storm = rng.chance(z.storms);
            let base = people * days * (4.0 + 0.12 * (temp - 30.0)) + camels * days * 2.0;
            let y = base * (1.0 + rng.normal() as f32 * 0.04) * if storm { 2.5 } else { 1.0 };
            (Row::new(vec![people, days, temp, camels], vec![y]), storm)
        })
        .collect()
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Plan {
    mae: bool,
    product: bool,
    drop_storms: bool,
    hidden: i32,
    margin: i32,
}

fn plan(s: &BenchState) -> Plan {
    Plan { mae: s.dials[0] == 1, product: s.toggles[0], drop_storms: s.toggles[1], hidden: s.dials[1], margin: s.dials[2] }
}

fn with_product(r: &Row, on: bool) -> Vec<f32> {
    let mut x = r.x.clone();
    if on {
        x.push(r.x[0] * r.x[1]);
    }
    x
}

#[derive(Clone)]
struct WaterRun {
    /// Ordinary-day mean absolute error, as a share of ordinary-day use.
    calm: f32,
    /// Ordinary test days where the forecast fell short.
    short: f32,
    params: usize,
}

static WATER_CACHE: Cache<(u64, Plan), WaterRun> = Cache::new(Default::default);

fn water_run(z: Season, p: Plan) -> WaterRun {
    memo(&WATER_CACHE, (z.seed, p), || {
        let data = trips(z, 200, 0);
        let rows: Vec<Row> = data
            .iter()
            .map(|(r, storm)| Row { x: with_product(r, p.product), w: if p.drop_storms && *storm { 0.0 } else { 1.0 }, ..r.clone() })
            .collect();
        let st = stats(&rows);
        let ys = rows.iter().map(|r| r.y[0]).sum::<f32>() / rows.len() as f32;
        let norm = |r: &Row| Row { x: r.x.iter().zip(&st).map(|(v, (m, s))| (v - m) / s).collect(), y: vec![r.y[0] / ys], w: r.w };
        let train: Vec<Row> = rows.iter().map(norm).collect();
        let sizes = if p.hidden == 0 { vec![train[0].x.len(), 1] } else { vec![train[0].x.len(), p.hidden as usize, 1] };
        let mut net = Dense::new(&sizes, Fx::Tanh, Out::Linear, 1.0, 31);
        fit(&mut net, &train, if p.mae { Loss::Mae } else { Loss::Mse }, Opt::Adam, 0.02, 1200);
        let k = 1.0 + p.margin as f32 * 0.01;
        let test: Vec<(Row, bool)> = trips(z, 100, 0x7e57).into_iter().filter(|(_, storm)| !storm).collect();
        let (mut err, mut used, mut short) = (0.0, 0.0, 0);
        for (r, _) in &test {
            let f = net.p(&norm(&Row { x: with_product(r, p.product), ..r.clone() }).x) * ys * k;
            err += (f - r.y[0]).abs();
            used += r.y[0];
            short += usize::from(f < r.y[0]);
        }
        WaterRun { calm: err / used, short: short as f32 / test.len() as f32, params: net.params() }
    })
}

pub const WATER_TARGET: f32 = 0.1;
pub const WATER_SHORT: f32 = 0.1;
pub const WATER_PARAMS: usize = 40;

fn water_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let p = plan(s);
    let data = trips(SEASON_PUBLIC, 200, 0);
    let top = data.iter().map(|(r, _)| r.y[0]).fold(1.0f32, f32::max);
    data.iter()
        .map(|(r, storm)| {
            let mark = if *storm { if p.drop_storms { Mark::Done } else { Mark::Hot } } else { Mark::Pos };
            dot(r.x[0] * r.x[1] / 200.0, r.y[0] / top, mark)
        })
        .collect()
}

fn water_eval(s: &BenchState, lang: Lang) -> Eval {
    let p = plan(s);
    let r = water_run(SEASON_PUBLIC, p);
    let mut e = Eval::default();
    e.info(t(lang, "Storm detours in training", "训练集里的沙暴绕路日"), format!("{}", trips(SEASON_PUBLIC, 200, 0).iter().filter(|d| d.1).count()));
    e.check(t(lang, "Parameters", "参数量"), format!("{} ≤ {WATER_PARAMS}", r.params), r.params <= WATER_PARAMS);
    e.check(t(lang, "Ordinary-day error (share of use)", "平日误差（占用水量）"), format!("{} ≤ {}", pct(r.calm), pct(WATER_TARGET)), r.calm <= WATER_TARGET);
    e.check(t(lang, "Days the forecast fell short", "预估少于实际的日子"), format!("{} ≤ {}", pct(r.short), pct(WATER_SHORT)), r.short <= WATER_SHORT);
    let h = water_run(SEASON_HIDDEN, p);
    let next = h.calm <= WATER_TARGET && h.short <= WATER_SHORT;
    e.check(t(lang, "Next season (hidden, 3° warmer)", "下一季（隐藏，气温高 3 度）"), if next { t(lang, "passes", "通过") } else { t(lang, "fails", "不通过") }, next);
    e.solved = r.params <= WATER_PARAMS && r.calm <= WATER_TARGET && r.short <= WATER_SHORT && next;
    e
}

fn water_solve(s: &mut BenchState) {
    s.dials = vec![0, 4, 8];
    s.toggles = vec![false, true];
}

static WATER_DIALS: [Dial; 3] = [
    Dial::named(Tr::new("Loss", "损失"), 0, &LOSSES),
    Dial::num(Tr::new("Hidden units (0 = a line)", "隐藏单元（0 = 直线）"), 0, 8, 0, 1.0, 0),
    Dial::num(Tr::new("Safety margin (%)", "安全余量（%）"), 0, 20, 0, 1.0, 0),
];
static WATER_TOGGLES: [Tr; 2] = [Tr::new("Add people × days", "加一列 人数 × 天数"), Tr::new("Leave storm days out of training", "训练时剔除沙暴日")];

pub static WATER: Spec = Spec {
    layout: Layout::Plot,
    dials: &WATER_DIALS,
    toggles: &WATER_TOGGLES,
    fault: None,
    init: no_init,
    targets: water_targets,
    click: no_click,
    eval: water_eval,
    solve: water_solve,
};
