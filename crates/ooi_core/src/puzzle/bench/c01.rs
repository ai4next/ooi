//! 第 1 章新增关卡（syllabus.md §3）：软的开关（1-3）、过原点的线（1-4 故障）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::sigmoid;
use super::fit::field;
use super::{BenchState, Cache, Curve, Dial, Eval, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c01-soft", "c01-origin"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c01-soft" => &SOFT,
        "c01-origin" => &ORIGIN,
        _ => return None,
    })
}

// ---------------------------------------------------------------- 1-3 软的开关

/// A-Li's wind log: (wind 0..10, stay home?, grey day?). Clear days sit at
/// ≤ 3 or ≥ 6 and are labelled by the wind; grey days (4–5) are a coin toss.
fn wind_log(seed: u64) -> Vec<(f32, bool, bool)> {
    let mut rng = Rng::new(seed);
    (0..40)
        .map(|i| {
            if i % 7 == 3 {
                (rng.range(4.0, 5.0) as f32, rng.chance(0.5), true)
            } else if rng.chance(0.5) {
                (rng.range(0.3, 3.0) as f32, false, false)
            } else {
                (rng.range(6.0, 9.7) as f32, true, false)
            }
        })
        .collect()
}

const SOFT_SEED: u64 = 0xa11;
const HIDDEN_SEEDS: [u64; 3] = [0xa12, 0xa13, 0xa14];
const SURE: f32 = 0.95;
const GREY: (f32, f32) = (0.15, 0.85);

fn soft_params(s: &BenchState) -> (f32, f32) {
    (s.dials[0] as f32 * 0.1, s.dials[1] as f32 * 0.1)
}

/// Confidence that the caravan should stay home.
fn conf(s: &BenchState, wind: f32) -> f32 {
    let (theta, w) = soft_params(s);
    sigmoid(w * (wind - theta))
}

struct Judged {
    /// Lowest confidence in the right answer on a clear day.
    clear_min: f32,
    /// Grey-day confidences, lowest and highest.
    grey: (f32, f32),
}

fn judge(s: &BenchState, log: &[(f32, bool, bool)]) -> Judged {
    let mut j = Judged { clear_min: 1.0, grey: (1.0, 0.0) };
    for &(wind, stay, grey) in log {
        let p = conf(s, wind);
        if grey {
            j.grey = (j.grey.0.min(p), j.grey.1.max(p));
        } else {
            j.clear_min = j.clear_min.min(if stay { p } else { 1.0 - p });
        }
    }
    j
}

fn passes(j: &Judged) -> bool {
    j.clear_min >= SURE && j.grey.0 >= GREY.0 && j.grey.1 <= GREY.1
}

fn soft_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    wind_log(SOFT_SEED)
        .iter()
        .map(|&(wind, stay, grey)| {
            let p = conf(s, wind);
            let mark = if grey {
                if (GREY.0..=GREY.1).contains(&p) { Mark::Neutral } else { Mark::Hot }
            } else if (if stay { p } else { 1.0 - p }) < SURE {
                Mark::Hot
            } else if stay {
                Mark::Neg
            } else {
                Mark::Pos
            };
            Target::at(wind / 10.0, p, mark)
        })
        .collect()
}

fn soft_eval(s: &BenchState, lang: Lang) -> Eval {
    let mut e = Eval::default();
    let (theta, w) = soft_params(s);
    let j = judge(s, &wind_log(SOFT_SEED));
    e.info(t(lang, "Neuron", "神经元"), format!("σ({w:.1} · (wind − {theta:.1}))"));
    e.check(t(lang, "Clear days: lowest confidence", "清晰日：最低置信度"), format!("{:.2} ≥ {SURE}", j.clear_min), j.clear_min >= SURE);
    let grey_ok = j.grey.0 >= GREY.0 && j.grey.1 <= GREY.1;
    e.check(t(lang, "Grey days: confidence range", "灰日：置信度范围"), format!("{:.2} – {:.2}", j.grey.0, j.grey.1), grey_ok);
    let hidden = HIDDEN_SEEDS.iter().filter(|&&seed| passes(&judge(s, &wind_log(seed)))).count();
    e.check(t(lang, "New days (3 hidden logs)", "新的日子（3 份隐藏记录）"), format!("{hidden} / 3"), hidden == 3);
    let pts: Vec<_> = (0..=100).map(|i| (i as f32 / 100.0, conf(s, i as f32 / 10.0))).collect();
    e.curves.push(Curve::new(t(lang, "confidence", "置信度"), pts, Mark::Pos));
    for y in [SURE, 1.0 - SURE] {
        e.curves.push(Curve::new("", vec![(0.0, y), (1.0, y)], Mark::Done).dashed());
    }
    for y in [GREY.0, GREY.1] {
        e.curves.push(Curve::new("", vec![(0.4, y), (0.5, y)], Mark::Neutral).dashed());
    }
    e.line = Some([1.0, 0.0, -theta / 10.0]);
    e.field = Some(field(22, |x, _| 0.5 + (conf(s, x * 10.0) - 0.5) * 0.6));
    e.solved = passes(&j) && hidden == 3;
    e
}

fn soft_solve(s: &mut BenchState) {
    s.dials = vec![45, 25];
}

static SOFT_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Threshold θ (wind)", "阈值 θ（风速）"), 0, 100, 20, 0.1, 1),
    Dial::num(Tr::new("Steepness w", "陡度 w"), 1, 60, 60, 0.1, 1),
];

pub static SOFT: Spec = Spec {
    layout: Layout::Plot,
    dials: &SOFT_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: soft_targets,
    click: no_click,
    eval: soft_eval,
    solve: soft_solve,
};

// ---------------------------------------------------------------- 1-4 过原点的线

/// (wind bias, sand bias) in -1..1; stay home when `u + v > c`. Points within
/// `GAP` of the boundary are skipped so a line with a bias can get all of them.
fn tilted(seed: u64, c: f32, stay_share: f64) -> Vec<([f32; 2], bool)> {
    const GAP: f32 = 0.07;
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(60);
    while out.len() < 60 {
        let p = [rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32];
        let m = p[0] + p[1] - c;
        if m.abs() < GAP * std::f32::consts::SQRT_2 {
            continue;
        }
        // Thin the larger class to reach the requested share.
        let stay = m > 0.0;
        let keep = if stay { stay_share / 0.5 } else { (1.0 - stay_share) / 0.5 };
        if rng.chance(keep.min(1.0)) {
            out.push((p, stay));
        }
    }
    out
}

const ORIGIN_SEED: u64 = 0x0a1;
const ORIGIN_C: f32 = 0.4;
/// Evidence: a misclassified point this close to the origin.
const NEAR: f32 = 0.6;

/// Logistic neuron trained by full-batch gradient descent; `bias` = trainable bias.
fn train_line(data: &[([f32; 2], bool)], bias: bool, steps: usize) -> [f32; 3] {
    let mut w = [0.6f32, -0.2, 0.0];
    let n = data.len() as f32;
    for _ in 0..steps {
        let mut g = [0.0f32; 3];
        for &(p, y) in data {
            let d = sigmoid(w[0] * p[0] + w[1] * p[1] + w[2]) - if y { 1.0 } else { 0.0 };
            g[0] += d * p[0] / n;
            g[1] += d * p[1] / n;
            g[2] += d / n;
        }
        w[0] -= 2.0 * g[0];
        w[1] -= 2.0 * g[1];
        if bias {
            w[2] -= 2.0 * g[2];
        }
    }
    w
}

fn says(w: &[f32; 3], p: [f32; 2]) -> bool {
    w[0] * p[0] + w[1] * p[1] + w[2] > 0.0
}

static LINE_CACHE: Cache<(u64, u32, u32, bool, usize), [f32; 3]> = Cache::new(Default::default);

fn line_for(seed: u64, c: f32, share: f64, bias: bool, steps: usize) -> [f32; 3] {
    memo(&LINE_CACHE, (seed, c.to_bits(), (share as f32).to_bits(), bias, steps), || train_line(&tilted(seed, c, share), bias, steps))
}

fn origin_steps(s: &BenchState) -> usize {
    s.dials[0] as usize * 50
}

fn origin_line(s: &BenchState) -> [f32; 3] {
    line_for(ORIGIN_SEED, ORIGIN_C, 0.5, s.toggles[0], origin_steps(s))
}

fn wrong_count(w: &[f32; 3], data: &[([f32; 2], bool)]) -> usize {
    data.iter().filter(|&&(p, y)| says(w, p) != y).count()
}

fn origin_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let w = origin_line(s);
    tilted(ORIGIN_SEED, ORIGIN_C, 0.5)
        .iter()
        .map(|&(p, y)| {
            let mark = if says(&w, p) != y { Mark::Hot } else if y { Mark::Neg } else { Mark::Pos };
            Target::at((p[0] + 1.0) / 2.0, (p[1] + 1.0) / 2.0, mark)
        })
        .collect()
}

fn origin_click(s: &mut BenchState, i: usize) {
    if s.evidence {
        return;
    }
    let data = tilted(ORIGIN_SEED, ORIGIN_C, 0.5);
    let w = origin_line(s);
    match data.get(i) {
        Some(&(p, y)) if says(&w, p) != y && p[0].hypot(p[1]) < NEAR => {
            s.evidence = true;
            s.picks.push(i);
        }
        _ => s.wrong += 1,
    }
}

/// Hidden judge: 3 seeds × offsets × class ratios, all with the player's settings.
fn hidden_ok(bias: bool, steps: usize) -> usize {
    let mut ok = 0;
    for seed in [0x0a2u64, 0x0a3, 0x0a4] {
        for c in [0.2f32, 0.4, 0.6] {
            for share in [0.5, 0.25] {
                let data = tilted(seed, c, share);
                ok += usize::from(wrong_count(&line_for(seed, c, share, bias, steps), &data) == 0);
            }
        }
    }
    ok
}

fn origin_eval(s: &BenchState, lang: Lang) -> Eval {
    let mut e = Eval::default();
    let w = origin_line(s);
    let data = tilted(ORIGIN_SEED, ORIGIN_C, 0.5);
    let wrong = wrong_count(&w, &data);
    let bias = if s.toggles[0] { format!("{:.2}", w[2]) } else { t(lang, "locked at 0", "锁定为 0").to_string() };
    e.info(t(lang, "Bias b", "偏置 b"), bias);
    e.info(t(lang, "Boundary passes origin", "边界过原点"), if w[2].abs() < 1e-6 { t(lang, "yes", "是") } else { t(lang, "no", "否") });
    e.check(t(lang, "Misclassified (60 days)", "错分（60 日）"), wrong.to_string(), wrong == 0);
    let hidden = hidden_ok(s.toggles[0], origin_steps(s));
    e.check(t(lang, "Hidden logs all right", "隐藏记录全对"), format!("{hidden} / 18"), hidden == 18);
    e.check(t(lang, "Evidence", "证据"), if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }, s.evidence);
    e.line = Some([2.0 * w[0], 2.0 * w[1], w[2] - w[0] - w[1]]);
    e.field = Some(field(22, |x, y| sigmoid(w[0] * (2.0 * x - 1.0) + w[1] * (2.0 * y - 1.0) + w[2])));
    e.solved = s.evidence && wrong == 0 && hidden == 18;
    e
}

fn origin_solve(s: &mut BenchState) {
    let data = tilted(ORIGIN_SEED, ORIGIN_C, 0.5);
    let w = origin_line(s);
    if let Some(i) = data.iter().position(|&(p, y)| says(&w, p) != y && p[0].hypot(p[1]) < NEAR) {
        origin_click(s, i);
    }
    s.toggles[0] = true;
    s.dials[0] = 16;
}

static ORIGIN_DIALS: [Dial; 1] = [Dial::num(Tr::new("Training steps (×50)", "训练步数（×50）"), 1, 16, 4, 50.0, 0)];
static ORIGIN_TOGGLES: [Tr; 1] = [Tr::new("Trainable bias", "偏置可训练")];

pub static ORIGIN: Spec = Spec {
    layout: Layout::Plot,
    dials: &ORIGIN_DIALS,
    toggles: &ORIGIN_TOGGLES,
    fault: Some(Tr::new(
        "No bias: w·x = 0 always passes through the origin, so the line cannot move into the gap between the classes.",
        "没有偏置：w·x = 0 永远过原点，边界挪不到两类之间的空隙里。",
    )),
    init: no_init,
    targets: origin_targets,
    click: origin_click,
    eval: origin_eval,
    solve: origin_solve,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_window_is_narrow() {
        let mut s = BenchState { dials: vec![45, 15], ..Default::default() };
        assert!(!passes(&judge(&s, &wind_log(SOFT_SEED))), "w too soft passes");
        s.dials[1] = 40;
        assert!(!passes(&judge(&s, &wind_log(SOFT_SEED))), "w too steep passes");
        s.dials[1] = 25;
        assert!(passes(&judge(&s, &wind_log(SOFT_SEED))));
        assert_eq!(wind_log(SOFT_SEED).iter().filter(|d| d.2).count(), 6);
    }

    #[test]
    fn no_bias_never_fits() {
        let data = tilted(ORIGIN_SEED, ORIGIN_C, 0.5);
        for steps in [50, 200, 800] {
            let w = line_for(ORIGIN_SEED, ORIGIN_C, 0.5, false, steps);
            assert!(wrong_count(&w, &data) > 0, "{steps}");
            assert!(data.iter().any(|&(p, y)| says(&w, p) != y && p[0].hypot(p[1]) < NEAR));
        }
        assert_eq!(hidden_ok(true, 800), 18);
        assert!(hidden_ok(true, 200) < 18 || wrong_count(&line_for(ORIGIN_SEED, ORIGIN_C, 0.5, true, 200), &data) > 0);
    }
}
