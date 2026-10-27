//! 第 7 章新增关卡（syllabus.md §3）：评测。薄荷的诊所：
//! 三只篮子（7-1）、轮流当考官（7-2）、不能回到过去（7-3）、准确率的谎（7-5）、门槛（7-6）、
//! 运气好的一次（7-7 故障）。模型多用近邻投票，训练便宜，评测本身才是主角。

use oo_base::{Lang, Rng, Tr, t};

use super::c06::clinic;
use super::dense::{Dense, Fx, Loss, Opt, Out, Row, Trainer};
use super::fit::field;
use super::{Bar, BenchState, Cache, Chart, Curve, Dial, Eval, Layout, Mark, Spec, Target, memo, no_click, no_init};

pub(super) const IDS: &[&str] = &["c07-roles", "c07-kfold", "c07-time", "c07-acc", "c07-gate", "c07-luck"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c07-roles" => &ROLES,
        "c07-kfold" => &KFOLD,
        "c07-time" => &TIME,
        "c07-acc" => &ACC,
        "c07-gate" => &GATE,
        "c07-luck" => &LUCK,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// Share of positive votes among the k nearest training rows, for every k in 1..=kmax.
fn votes(train: &[Row], x: &[f32], kmax: usize) -> Vec<f32> {
    let mut d: Vec<(f32, bool)> = train.iter().map(|r| (r.x.iter().zip(x).map(|(a, b)| (a - b).powi(2)).sum::<f32>(), r.label())).collect();
    let kmax = kmax.min(d.len());
    d.select_nth_unstable_by(kmax - 1, |a, b| a.0.total_cmp(&b.0));
    d[..kmax].sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut pos = 0;
    d[..kmax]
        .iter()
        .enumerate()
        .map(|(i, &(_, l))| {
            pos += l as usize;
            pos as f32 / (i + 1) as f32
        })
        .collect()
}

/// Accuracy of a k-nearest-neighbour vote (odd k) for every k = 1, 3, 5, …, 2·n − 1.
fn knn_curve(train: &[Row], rows: &[Row], n: usize) -> Vec<f32> {
    let mut hits = vec![0usize; n];
    for r in rows {
        let v = votes(train, &r.x, 2 * n - 1);
        for (j, h) in hits.iter_mut().enumerate() {
            if (v[(2 * j).min(v.len() - 1)] > 0.5) == r.label() {
                *h += 1;
            }
        }
    }
    hits.iter().map(|&h| h as f32 / rows.len().max(1) as f32).collect()
}

fn knn_acc(train: &[Row], rows: &[Row], k: usize) -> f32 {
    rows.iter().filter(|r| (votes(train, &r.x, k)[k.min(train.len()) - 1] > 0.5) == r.label()).count() as f32 / rows.len().max(1) as f32
}

fn knn_field(train: &[Row]) -> impl Fn(usize) -> super::Image + '_ {
    move |k| field(28, |x, y| votes(train, &[x * 2.0 - 1.0, y * 2.0 - 1.0], k)[k.min(train.len()) - 1])
}

fn unit(v: f32) -> f32 {
    (v + 1.0) / 2.0
}

// ---------------------------------------------------------------- 7-1 三只篮子

/// A clinic: (seed, records, settings to choose from).
type Clinic = (u64, usize, usize);
const ROLES_CASE: Clinic = (0x701, 160, 20);
/// Hidden: other seeds, only 100 records, 40 settings.
const ROLES_HIDDEN: [Clinic; 3] = [(0x702, 160, 20), (0x703, 100, 40), (0x704, 100, 40)];
const ROLES_VAL: [usize; 4] = [10, 20, 40, 60];
/// New patients carry the same share of mistakes, so 6/7 is the ceiling.
const ROLES_TARGET: f32 = 0.79;
const ROLES_HIDDEN_TARGET: f32 = 0.76;
const ROLES_NOISE: f64 = 1.0 / 7.0;

#[derive(Clone)]
struct RolesRun {
    /// Score per setting in the chosen basket, on the test basket, and on 2000 new patients.
    score: Vec<f32>,
    exam: Vec<f32>,
    truth: Vec<f32>,
    pick: usize,
    train: Vec<Row>,
    val: Vec<Row>,
    test: Vec<Row>,
}

/// Baskets: test = the first quarter, validation = the next `val`, training = the rest.
fn roles_run((seed, n, settings): Clinic, basket: usize, val: usize) -> RolesRun {
    static CACHE: Cache<(u64, usize, usize), RolesRun> = Cache::new(Default::default);
    memo(&CACHE, (seed, basket, val), || {
        let all = clinic(seed, n, ROLES_NOISE, 0.0);
        let (test, rest) = all.split_at(n / 4);
        let (val, train) = rest.split_at(val.min(rest.len() / 2));
        let new = clinic(seed ^ 0x33, 2000, ROLES_NOISE, 0.0);
        let judge = [train, val, test][basket.min(2)];
        let score = knn_curve(train, judge, settings);
        let exam = knn_curve(train, test, settings);
        let truth = knn_curve(train, &new, settings);
        let pick = score.iter().enumerate().fold(0, |b, (i, &v)| if v > score[b] { i } else { b });
        RolesRun { score, exam, truth, pick, train: train.to_vec(), val: val.to_vec(), test: test.to_vec() }
    })
}

fn roles_dials(s: &BenchState) -> (usize, usize) {
    (s.dials[0].clamp(0, 2) as usize, ROLES_VAL[s.dials[1].clamp(0, 3) as usize])
}

/// Test looks: one at the end, or one per setting when the test basket picks the setting.
fn roles_looks(basket: usize, settings: usize) -> usize {
    if basket == 2 { settings } else { 1 }
}

fn roles_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (b, v) = roles_dials(s);
    let r = roles_run(ROLES_CASE, b, v);
    let at = |q: &Row, m: Mark| Target::at(unit(q.x[0]), unit(q.x[1]), m);
    let pm = |q: &Row| if q.label() { Mark::Pos } else { Mark::Neg };
    r.train.iter().map(|q| at(q, pm(q))).chain(r.val.iter().map(|q| at(q, Mark::Neutral))).chain(r.test.iter().map(|q| at(q, Mark::Done))).collect()
}

fn roles_eval(s: &BenchState, lang: Lang) -> Eval {
    let (b, v) = roles_dials(s);
    let r = roles_run(ROLES_CASE, b, v);
    let k = 2 * r.pick + 1;
    let mut e = Eval { field: Some(knn_field(&r.train)(k)), ..Eval::default() };
    let n = ROLES_CASE.2;
    let xs = |c: &[f32]| c.iter().enumerate().map(|(i, &a)| (i as f32 / (n - 1) as f32, (a - 0.5) * 2.0)).collect::<Vec<_>>();
    e.chart = Some(Chart {
        title: t(lang, "Score by neighbours consulted (1, 3, … 39)", "按参考的邻居数打分（1、3……39）").into(),
        x_label: t(lang, "neighbours", "邻居数").into(),
        curves: vec![
            Curve::new(t(lang, "the basket that picks", "用来挑的篮子"), xs(&r.score), Mark::Pos),
            Curve::new(t(lang, "new patients", "新病人"), xs(&r.truth), Mark::Neg).dashed(),
        ],
        cursor: Some(r.pick as f32 / (n - 1) as f32),
        limit: Some((ROLES_TARGET - 0.5) * 2.0),
    });
    let looks = roles_looks(b, n);
    e.info(t(lang, "Training / validation / test", "训练 / 验证 / 测试"), format!("{} / {} / {}", r.train.len(), r.val.len(), r.test.len()));
    e.info(t(lang, "Chosen: neighbours", "选中：邻居数"), format!("{k} ({} {})", pct(r.score[r.pick]), t(lang, "when picked", "挑选时")));
    e.check(t(lang, "Times the test basket was looked at", "测试篮子被看的次数"), format!("{looks} ≤ 1"), looks <= 1);
    let truth = r.truth[r.pick];
    e.check(t(lang, "Chosen setting on 2000 new patients", "选中设置在 2000 位新病人上"), format!("{} ≥ {}", pct(truth), pct(ROLES_TARGET)), truth >= ROLES_TARGET);
    if looks <= 1 {
        e.info(t(lang, "Test basket, looked at once", "测试篮子（只看这一次）"), pct(r.exam[r.pick]));
    }
    let hidden = ROLES_HIDDEN
        .iter()
        .filter(|&&c| {
            let h = roles_run(c, b, v);
            h.truth[h.pick] >= ROLES_HIDDEN_TARGET
        })
        .count();
    e.check(t(lang, "Other clinics, fewer records, 40 settings (hidden)", "别的诊所、记录更少、40 组设置（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = looks <= 1 && truth >= ROLES_TARGET && hidden == 3;
    e
}

fn roles_solve(s: &mut BenchState) {
    s.dials = vec![1, 2];
}

static BASKETS: [Tr; 3] = [Tr::new("training", "训练"), Tr::new("validation", "验证"), Tr::new("test", "测试")];
static VAL_NAMES: [Tr; 4] = [Tr::new("10", "10"), Tr::new("20", "20"), Tr::new("40", "40"), Tr::new("60", "60")];
static ROLES_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Pick the setting by", "挑设置依据"), 0, &BASKETS),
    Dial::named(Tr::new("Validation records", "验证记录数"), 2, &VAL_NAMES),
];

pub static ROLES: Spec = Spec {
    layout: Layout::Plot,
    dials: &ROLES_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: roles_targets,
    click: no_click,
    eval: roles_eval,
    solve: roles_solve,
};

// ---------------------------------------------------------------- 7-2 轮流当考官

/// Fold plans: (folds, or 0 for one 75 / 25 split).
const FOLDS: [usize; 4] = [0, 3, 5, 10];
const REPEATS: [usize; 4] = [1, 2, 3, 5];

/// Deterministic shuffle of 0..n.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        v.swap(i, rng.below(i as u64 + 1) as usize);
    }
    v
}

/// Per-fold accuracy of a `k`-neighbour vote, over `repeats` reshuffles.
fn cv_scores(rows: &[Row], k: usize, folds: usize, repeats: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::new();
    for r in 0..repeats {
        let order = shuffled(rows.len(), seed ^ (r as u64 * 0x9e37));
        let parts = if folds == 0 { 4 } else { folds };
        let take = if folds == 0 { 1 } else { parts };
        for f in 0..take {
            let (val, train): (Vec<_>, Vec<_>) = order.iter().enumerate().partition(|(i, _)| i % parts == f);
            let val: Vec<Row> = val.into_iter().map(|(_, &j)| rows[j].clone()).collect();
            let train: Vec<Row> = train.into_iter().map(|(_, &j)| rows[j].clone()).collect();
            out.push(knn_acc(&train, &val, k));
        }
    }
    out
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

/// A comparison: (data seed, records, neighbours for A, neighbours for B, first split seed).
/// B is the better one on 3000 new patients by about 3 points (2 in the hidden ones).
type Duel = (u64, usize, usize, usize, u64);
const KFOLD_CASE: Duel = (0x721, 40, 1, 3, 0x77);
const KFOLD_HIDDEN: [Duel; 3] = [(0x720, 30, 1, 3, 0x91), (0x731, 30, 1, 5, 0xa3), (0x726, 30, 9, 3, 0x77)];
/// Largest allowed wobble (standard deviation of B − A over 12 reshuffles).
const KFOLD_WOBBLE: f32 = 0.03;

#[derive(Clone)]
struct KfoldRun {
    /// Right verdicts out of three split seeds.
    right: usize,
    /// B − A on each of those seeds, and the wobble over twelve more.
    gaps: Vec<f32>,
    wobble: f32,
    /// Fold scores of the first repeat on the first seed: (A, B).
    folds: Vec<(f32, f32)>,
}

fn kfold_run((seed, n, a, b, base): Duel, folds: usize, repeats: usize) -> KfoldRun {
    static CACHE: Cache<(u64, usize, usize), KfoldRun> = Cache::new(Default::default);
    memo(&CACHE, (seed, folds, repeats), || {
        let rows = clinic(seed, n, 1.0 / 7.0, 0.0);
        let gap = |sp: u64| mean(&cv_scores(&rows, b, folds, repeats, sp)) - mean(&cv_scores(&rows, a, folds, repeats, sp));
        let gaps: Vec<f32> = (0..3).map(|k| gap(base + k)).collect();
        let more: Vec<f32> = (0..12).map(|k| gap(0x500 + k)).collect();
        let m = mean(&more);
        let wobble = (more.iter().map(|v| (v - m).powi(2)).sum::<f32>() / more.len() as f32).sqrt();
        let fa = cv_scores(&rows, a, folds, 1, base);
        let fb = cv_scores(&rows, b, folds, 1, base);
        KfoldRun { right: gaps.iter().filter(|&&g| g > 0.0).count(), gaps, wobble, folds: fa.into_iter().zip(fb).collect() }
    })
}

fn kfold_dials(s: &BenchState) -> (usize, usize) {
    (FOLDS[s.dials[0].clamp(0, 3) as usize], REPEATS[s.dials[1].clamp(0, 3) as usize])
}

fn kfold_passes(r: &KfoldRun) -> bool {
    r.right == 3 && r.wobble <= KFOLD_WOBBLE
}

fn kfold_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    clinic(KFOLD_CASE.0, KFOLD_CASE.1, 1.0 / 7.0, 0.0)
        .iter()
        .map(|r| Target::at(unit(r.x[0]), unit(r.x[1]), if r.label() { Mark::Pos } else { Mark::Neg }))
        .collect()
}

fn kfold_eval(s: &BenchState, lang: Lang) -> Eval {
    let (f, rep) = kfold_dials(s);
    let r = kfold_run(KFOLD_CASE, f, rep);
    let rows = clinic(KFOLD_CASE.0, KFOLD_CASE.1, 1.0 / 7.0, 0.0);
    let mut e = Eval { field: Some(knn_field(&rows)(KFOLD_CASE.3)), ..Eval::default() };
    e.bars_title = t(lang, "Each fold: model B (bar) and model A (tick)", "逐折成绩：模型乙（条）与模型甲（刻度）").into();
    for (i, &(a, b)) in r.folds.iter().enumerate() {
        let mark = if b > a { Mark::Pos } else if b < a { Mark::Neg } else { Mark::Neutral };
        e.bars.push(Bar { label: format!("{} {}", t(lang, "fold", "第"), i + 1), value: b, ghost: Some(a), text: format!("{} / {}", pct(a), pct(b)), mark });
    }
    let (a, b) = (KFOLD_CASE.2, KFOLD_CASE.3);
    e.info(t(lang, "Model A / B: neighbours that vote", "模型甲 / 乙：参与投票的邻居"), format!("{a} / {b}"));
    e.info(t(lang, "Trainings per model", "每个模型的训练次数"), (f.max(1) * rep).to_string());
    let shown: Vec<String> = r.gaps.iter().map(|g| format!("{:+.0}", g * 100.0)).collect();
    e.check(t(lang, "B − A on three splits (points), B really is better", "三种划分上的乙 − 甲（百分点），乙确实更好"), format!("{}  {}/3", shown.join(" "), r.right), r.right == 3);
    e.check(t(lang, "Wobble when reshuffled", "重新打乱时的晃动"), format!("±{:.1} ≤ {:.0} pt", r.wobble * 100.0, KFOLD_WOBBLE * 100.0), r.wobble <= KFOLD_WOBBLE);
    let hidden = KFOLD_HIDDEN.iter().filter(|&&c| kfold_passes(&kfold_run(c, f, rep))).count();
    e.check(t(lang, "Other clinics: 30 records, a 2-point gap (hidden)", "别的诊所：30 份记录、差 2 个百分点（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = kfold_passes(&r) && hidden == 3;
    e
}

fn kfold_solve(s: &mut BenchState) {
    s.dials = vec![2, 2];
}

static FOLD_NAMES: [Tr; 4] = [Tr::new("one 75 / 25 split", "一次 75 / 25 划分"), Tr::new("3 folds", "3 折"), Tr::new("5 folds", "5 折"), Tr::new("10 folds", "10 折")];
static REPEAT_NAMES: [Tr; 4] = [Tr::new("1", "1"), Tr::new("2", "2"), Tr::new("3", "3"), Tr::new("5", "5")];
static KFOLD_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Validation plan", "验证方式"), 0, &FOLD_NAMES),
    Dial::named(Tr::new("Reshuffle and repeat", "重新打乱并重复"), 0, &REPEAT_NAMES),
];

pub static KFOLD: Spec = Spec {
    layout: Layout::Plot,
    dials: &KFOLD_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: kfold_targets,
    click: no_click,
    eval: kfold_eval,
    solve: kfold_solve,
};

// ---------------------------------------------------------------- 7-3 不能回到过去

/// Dated clinic records, `per_day` a day for `days` days from `from`: the wavy line that
/// separates return visits rises steadily, by `drift` a side of the year's middle.
fn dated(seed: u64, from: usize, days: usize, per_day: usize, drift: f32) -> Vec<(usize, Row)> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(days * per_day);
    for d in from..from + days {
        for _ in 0..per_day {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32);
            let back = v + 0.45 * (2.4 * u).sin() - 0.1 - drift * (2.0 * d as f32 / TIME_DAYS as f32 - 1.0) > 0.0;
            out.push((d, Row::class(vec![u, v], back != rng.chance(0.05))));
        }
    }
    out
}

const TIME_DAYS: usize = 300;
const TIME_K: usize = 15;
/// A clinic year: (seed, how far the line moves).
const TIME_CASE: (u64, f32) = (0x731, 0.3);
/// Hidden: other seeds, half and twice the drift.
const TIME_HIDDEN: [(u64, f32); 3] = [(0x732, 0.15), (0x733, 0.6), (0x734, 0.3)];
const TIME_GAP: f32 = 0.05;
const TIME_CUTS: std::ops::RangeInclusive<usize> = 60..=85;

#[derive(Clone)]
struct TimeRun {
    /// Validation estimate, and next month's score of the model retrained on the whole log.
    est: f32,
    truth: f32,
    /// Accuracy of the validation model in each 30-day block, the last one being next month.
    blocks: Vec<f32>,
    train: Vec<Row>,
}

fn time_run(seed: u64, drift: f32, shuffle: bool, cut: usize) -> TimeRun {
    static CACHE: Cache<(u64, u32, bool, usize), TimeRun> = Cache::new(Default::default);
    memo(&CACHE, (seed, drift.to_bits(), shuffle, cut), || {
        let log = dated(seed, 0, TIME_DAYS, 3, drift);
        let future: Vec<Row> = dated(seed ^ 0x44, TIME_DAYS, 30, 20, drift).into_iter().map(|p| p.1).collect();
        let n_train = log.len() * cut / 100;
        let order: Vec<usize> = if shuffle { shuffled(log.len(), seed ^ 0x55) } else { (0..log.len()).collect() };
        let train: Vec<Row> = order[..n_train].iter().map(|&i| log[i].1.clone()).collect();
        let val: Vec<Row> = order[n_train..].iter().map(|&i| log[i].1.clone()).collect();
        let mut blocks: Vec<f32> = log.chunks(90).map(|c| knn_acc(&train, &c.iter().map(|p| p.1.clone()).collect::<Vec<_>>(), TIME_K)).collect();
        blocks.push(knn_acc(&train, &future, TIME_K));
        let all: Vec<Row> = log.into_iter().map(|p| p.1).collect();
        TimeRun { est: knn_acc(&train, &val, TIME_K), truth: knn_acc(&all, &future, TIME_K), blocks, train }
    })
}

fn time_dials(s: &BenchState) -> (bool, usize) {
    (s.dials[0] == 0, s.dials[1].clamp(10, 19) as usize * 5)
}

fn time_passes(r: &TimeRun, cut: usize) -> bool {
    (r.est - r.truth).abs() <= TIME_GAP && TIME_CUTS.contains(&cut)
}

fn time_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let (shuffle, cut) = time_dials(s);
    let r = time_run(TIME_CASE.0, TIME_CASE.1, shuffle, cut);
    // Every third training record keeps the plot readable.
    r.train.iter().step_by(3).map(|q| Target::at(unit(q.x[0]), unit(q.x[1]), if q.label() { Mark::Pos } else { Mark::Neg })).collect()
}

fn time_eval(s: &BenchState, lang: Lang) -> Eval {
    let (shuffle, cut) = time_dials(s);
    let (seed, drift) = TIME_CASE;
    let r = time_run(seed, drift, shuffle, cut);
    let train = r.train.clone();
    let mut e = Eval { field: Some(knn_field(&train)(TIME_K)), ..Eval::default() };
    let n = r.blocks.len();
    let pts = r.blocks.iter().enumerate().map(|(i, &a)| ((i as f32 + 0.5) / n as f32, (a - 0.5) * 2.0)).collect();
    let line = |v: f32| vec![(0.0, (v - 0.5) * 2.0), (1.0, (v - 0.5) * 2.0)];
    e.chart = Some(Chart {
        title: t(lang, "Score month by month (the last is next month)", "逐月成绩（最后一格是下个月）").into(),
        x_label: t(lang, "day 0 → 330", "第 0 → 330 天").into(),
        curves: vec![
            Curve::new(t(lang, "this model", "这个模型"), pts, Mark::Pos),
            Curve::new(t(lang, "validation estimate", "验证估计"), line(r.est), Mark::Neg).dashed(),
        ],
        cursor: Some(cut as f32 / 100.0 * TIME_DAYS as f32 / 330.0),
        limit: None,
    });
    e.info(t(lang, "Validation estimate", "验证估计"), pct(r.est));
    e.info(t(lang, "Next month, after retraining on the whole log", "下个月（用全部记录重训后）"), pct(r.truth));
    let gap = r.est - r.truth;
    e.check(t(lang, "Estimate minus next month", "估计减下个月"), format!("{:+.0} pt, ±{:.0}", gap * 100.0, TIME_GAP * 100.0), gap.abs() <= TIME_GAP);
    e.check(t(lang, "Training window", "训练窗口"), format!("{cut}% ∈ 60–85%"), TIME_CUTS.contains(&cut));
    let hidden = TIME_HIDDEN.iter().filter(|&&(sd, d)| time_passes(&time_run(sd, d, shuffle, cut), cut)).count();
    e.check(t(lang, "Other years, half and twice the drift (hidden)", "别的年份、漂移减半与加倍（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = time_passes(&r, cut) && hidden == 3;
    e
}

fn time_solve(s: &mut BenchState) {
    s.dials = vec![1, 15];
}

static SPLIT_NAMES: [Tr; 2] = [Tr::new("shuffle at random", "随机打乱"), Tr::new("by date", "按日期先后")];
static TIME_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Split", "划分方式"), 0, &SPLIT_NAMES),
    Dial::num(Tr::new("Training share (%)", "训练占比（%）"), 10, 19, 15, 5.0, 0),
];

pub static TIME: Spec = Spec {
    layout: Layout::Plot,
    dials: &TIME_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: time_targets,
    click: no_click,
    eval: time_eval,
    solve: time_solve,
};

// ---------------------------------------------------------------- 7-5 准确率的谎

/// Screening records: most patients sit around the middle, the few who need a return
/// visit (`rate` of them) sit around (`centre`, `centre`) and overlap the rest.
fn screening(seed: u64, n: usize, rate: f64, centre: f32) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let pos = rng.chance(rate);
            let (c, sd) = if pos { (centre, 0.2) } else { (-0.15, 0.3) };
            Row::class(vec![c + rng.normal() as f32 * sd, c + rng.normal() as f32 * sd], pos)
        })
        .collect()
}

const ACC_CENTRE: f32 = 0.45;

/// (true positives, false positives, false negatives, true negatives).
fn confusion(net: &Dense, rows: &[Row]) -> [usize; 4] {
    let mut c = [0; 4];
    for r in rows {
        let p = net.p(&r.x) > 0.5;
        c[match (p, r.label()) { (true, true) => 0, (true, false) => 1, (false, true) => 2, (false, false) => 3 }] += 1;
    }
    c
}

fn acc_run(seed: u64, rate: f64, weight: f32) -> ([usize; 4], Dense) {
    static CACHE: Cache<(u64, u64, u32), ([usize; 4], Dense)> = Cache::new(Default::default);
    memo(&CACHE, (seed, rate.to_bits(), weight.to_bits()), || {
        let mut rows = screening(seed, 2000, rate, ACC_CENTRE);
        rows.iter_mut().filter(|r| r.label()).for_each(|r| r.w = weight);
        let test = screening(seed ^ 0x22, 4000, rate, ACC_CENTRE);
        let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 1.0, seed ^ 5);
        let mut tr = Trainer::new(&net, Opt::Adam, 0.05);
        for _ in 0..300 {
            tr.step(&mut net, &rows, Loss::Xent);
        }
        (confusion(&net, &test), net)
    })
}

/// (seed, share of patients who need a return visit).
const ACC_CASE: (u64, f64) = (0x751, 0.02);
/// Hidden: another seed, then 1% and 5% of patients.
const ACC_HIDDEN: [(u64, f64); 3] = [(0x752, 0.02), (0x753, 0.01), (0x751, 0.05)];
const ACC_RECALL: f32 = 0.9;
/// The call list must hit this many times more often than calling at random.
const ACC_LIFT: f32 = 7.5;
const ACC_WEIGHTS: [f32; 5] = [1.0, 3.0, 10.0, 30.0, 50.0];

fn acc_weight(s: &BenchState, rate: f64) -> f32 {
    ACC_WEIGHTS.get(s.dials[0].clamp(0, 5) as usize).copied().unwrap_or((1.0 / rate) as f32)
}

/// (recall, precision, lift over calling at random).
fn acc_scores(c: [usize; 4], rate: f64) -> (f32, f32, f32) {
    let recall = c[0] as f32 / (c[0] + c[2]).max(1) as f32;
    let precision = c[0] as f32 / (c[0] + c[1]).max(1) as f32;
    (recall, precision, precision / rate as f32)
}

fn acc_passes(c: [usize; 4], rate: f64) -> bool {
    let (r, _, l) = acc_scores(c, rate);
    r >= ACC_RECALL && l >= ACC_LIFT
}

fn acc_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (seed, rate) = ACC_CASE;
    // Every patient who needs a visit, and one in ten of the rest.
    screening(seed, 2000, rate, ACC_CENTRE)
        .iter()
        .enumerate()
        .filter(|(i, r)| r.label() || i % 10 == 0)
        .map(|(_, r)| Target::at(unit(r.x[0] / 1.5), unit(r.x[1] / 1.5), if r.label() { Mark::Pos } else { Mark::Neg }))
        .collect()
}

fn acc_eval(s: &BenchState, lang: Lang) -> Eval {
    let (seed, rate) = ACC_CASE;
    let w = acc_weight(s, rate);
    let (c, net) = acc_run(seed, rate, w);
    let mut e = Eval { field: Some(field(28, |x, y| net.p(&[(x * 2.0 - 1.0) * 1.5, (y * 2.0 - 1.0) * 1.5]))), ..Eval::default() };
    let total = c.iter().sum::<usize>() as f32;
    e.bars_title = t(lang, "4000 test patients", "4000 位测试病人").into();
    let rows = [
        (t(lang, "called, needed it", "叫回、确实需要"), c[0], Mark::Pos),
        (t(lang, "called, did not need it", "叫回、其实不需要"), c[1], Mark::Neutral),
        (t(lang, "missed", "漏掉"), c[2], Mark::Hot),
        (t(lang, "left home, rightly", "没叫、确实不需要"), c[3], Mark::Neg),
    ];
    for (label, n, mark) in rows {
        e.bars.push(Bar { label: label.into(), value: (n as f32 / total).sqrt(), ghost: None, text: n.to_string(), mark });
    }
    let (recall, precision, lift) = acc_scores(c, rate);
    e.info(t(lang, "Weight on each patient who needs a visit", "每位需要回访的病人的权重"), format!("{w:.0}"));
    e.info(t(lang, "Accuracy", "准确率"), format!("{:.1}%", (c[0] + c[3]) as f32 / total * 100.0));
    e.info(t(lang, "Accuracy of always saying \"no visit\"", "永远回答“无需回访”的准确率"), format!("{:.1}%", (1.0 - rate) * 100.0));
    e.check(t(lang, "Recall: share of those in need who are called", "召回：需要的人里被叫回的比例"), format!("{} ≥ {}", pct(recall), pct(ACC_RECALL)), recall >= ACC_RECALL);
    e.check(
        t(lang, "Precision, against calling at random", "精确率，对比随机叫人"),
        format!("{} = {lift:.1}× ≥ {ACC_LIFT}×", pct(precision)),
        lift >= ACC_LIFT,
    );
    let hidden = ACC_HIDDEN.iter().filter(|&&(sd, r)| acc_passes(acc_run(sd, r, acc_weight(s, r)).0, r)).count();
    e.check(t(lang, "Other clinics: 1% and 5% in need (hidden)", "别的诊所：1% 与 5% 需要回访（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = acc_passes(c, rate) && hidden == 3;
    e
}

fn acc_solve(s: &mut BenchState) {
    s.dials = vec![5];
}

static WEIGHT_NAMES: [Tr; 6] = [
    Tr::new("1", "1"),
    Tr::new("3", "3"),
    Tr::new("10", "10"),
    Tr::new("30", "30"),
    Tr::new("50", "50"),
    Tr::new("1 / share in need", "1 / 需要回访的比例"),
];
static ACC_DIALS: [Dial; 1] = [Dial::named(Tr::new("Class weight", "类别权重"), 0, &WEIGHT_NAMES)];

pub static ACC: Spec = Spec {
    layout: Layout::Plot,
    dials: &ACC_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: acc_targets,
    click: no_click,
    eval: acc_eval,
    solve: acc_solve,
};

// ---------------------------------------------------------------- 7-6 门槛

/// A call-back decision: (seed, share in need, cost of a miss over the cost of an extra call).
type Gate = (u64, f64, f32);
const GATE_CASE: Gate = (0x761, 0.1, 10.0);
/// Hidden: another seed, misses twenty and five times as costly, fewer patients in need.
const GATE_HIDDEN: [Gate; 3] = [(0x762, 0.1, 10.0), (0x763, 0.1, 20.0), (0x764, 0.05, 5.0)];
const GATE_STEPS: usize = 50;
const GATE_CENTRE: f32 = 0.2;

#[derive(Clone)]
struct GateRun {
    net: Dense,
    /// Test and validation scores of every patient, with the truth.
    test: Vec<(f32, bool)>,
    val: Vec<(f32, bool)>,
}

fn gate_run((seed, rate, _): Gate) -> GateRun {
    static CACHE: Cache<u64, GateRun> = Cache::new(Default::default);
    memo(&CACHE, seed, || {
        let rows = screening(seed, 1000, rate, GATE_CENTRE);
        let mut net = Dense::new(&[2, 1], Fx::Linear, Out::Sigmoid, 1.0, seed ^ 5);
        let mut tr = Trainer::new(&net, Opt::Adam, 0.05);
        for _ in 0..300 {
            tr.step(&mut net, &rows, Loss::Xent);
        }
        let score = |rs: Vec<Row>| rs.iter().map(|r| (net.p(&r.x), r.label())).collect::<Vec<_>>();
        let (test, val) = (score(screening(seed ^ 0x22, 3000, rate, GATE_CENTRE)), score(screening(seed ^ 0x33, 1500, rate, GATE_CENTRE)));
        GateRun { net, test, val }
    })
}

/// (missed, extra calls, cost) at threshold `th`.
fn gate_cost(scores: &[(f32, bool)], th: f32, ratio: f32) -> (usize, usize, f32) {
    let missed = scores.iter().filter(|&&(p, y)| y && p < th).count();
    let extra = scores.iter().filter(|&&(p, y)| !y && p >= th).count();
    (missed, extra, missed as f32 * ratio + extra as f32)
}

fn gate_th(k: i32) -> f32 {
    k as f32 / GATE_STEPS as f32
}

/// The threshold step with the lowest cost on `scores`.
fn gate_best(scores: &[(f32, bool)], ratio: f32) -> i32 {
    (1..GATE_STEPS as i32).min_by(|&a, &b| gate_cost(scores, gate_th(a), ratio).2.total_cmp(&gate_cost(scores, gate_th(b), ratio).2)).unwrap()
}

/// Allowed cost over the lowest cost any threshold reaches on the same patients.
const GATE_SLACK: f32 = 1.05;
const GATE_HIDDEN_SLACK: f32 = 1.1;

/// The threshold step a clinic ends up with under each carry-over rule.
fn gate_carry(rule: i32, k: i32, c: Gate, r: &GateRun) -> f32 {
    match rule {
        1 => gate_th(gate_best(&r.val, c.2)),
        2 => 1.0 / (1.0 + c.2),
        _ => gate_th(k),
    }
}

fn gate_passes(c: Gate, th: f32, slack: f32) -> bool {
    let r = gate_run(c);
    gate_cost(&r.test, th, c.2).2 <= slack * gate_cost(&r.test, gate_th(gate_best(&r.test, c.2)), c.2).2
}

fn gate_targets(_: &BenchState, _: Lang) -> Vec<Target> {
    let (seed, rate, _) = GATE_CASE;
    screening(seed ^ 0x22, 3000, rate, GATE_CENTRE)
        .iter()
        .enumerate()
        .filter(|(i, r)| (r.label() && i % 2 == 0) || i % 12 == 0)
        .map(|(_, r)| Target::at(unit(r.x[0] / 1.5), unit(r.x[1] / 1.5), if r.label() { Mark::Pos } else { Mark::Neg }))
        .collect()
}

fn gate_eval(s: &BenchState, lang: Lang) -> Eval {
    let (k, rule) = (s.dials[0].clamp(1, GATE_STEPS as i32 - 1), s.dials[1]);
    let c = GATE_CASE;
    let r = gate_run(c);
    let th = gate_th(k);
    let net = &r.net;
    let mut e = Eval { field: Some(field(28, |x, y| net.p(&[(x * 2.0 - 1.0) * 1.5, (y * 2.0 - 1.0) * 1.5]))), ..Eval::default() };
    // p = th where w·x + b = logit(th); the plot shows x / 1.5 mapped to 0..1.
    let (w, b) = (&net.layers[0].0, net.layers[0].1[0]);
    let logit = (th / (1.0 - th)).ln();
    e.line = Some([3.0 * w[0], 3.0 * w[1], b - 1.5 * (w[0] + w[1]) - logit]);
    let worst = gate_cost(&r.test, 0.0, c.2).2.max(gate_cost(&r.test, 1.0, c.2).2);
    let pos = r.test.iter().filter(|p| p.1).count().max(1) as f32;
    let (mut rec, mut pre, mut cost) = (Vec::new(), Vec::new(), Vec::new());
    for j in 1..GATE_STEPS as i32 {
        let x = gate_th(j);
        let (m, ex, co) = gate_cost(&r.test, x, c.2);
        let tp = pos - m as f32;
        rec.push((x, tp / pos));
        pre.push((x, tp / (tp + ex as f32).max(1.0)));
        cost.push((x, co / worst));
    }
    e.chart = Some(Chart {
        title: t(lang, "Moving the threshold", "移动门槛").into(),
        x_label: t(lang, "threshold 0 → 1", "门槛 0 → 1").into(),
        curves: vec![
            Curve::new(t(lang, "recall", "召回"), rec, Mark::Pos),
            Curve::new(t(lang, "precision", "精确率"), pre, Mark::Neg),
            Curve::new(t(lang, "total cost", "总代价"), cost, Mark::Hot).dashed(),
        ],
        cursor: Some(th),
        limit: None,
    });
    let (missed, extra, total) = gate_cost(&r.test, th, c.2);
    let best = gate_cost(&r.test, gate_th(gate_best(&r.test, c.2)), c.2).2;
    e.info(t(lang, "Missed (10 each) / extra calls (1 each)", "漏掉（每位 10）/ 多叫（每位 1）"), format!("{missed} / {extra}"));
    e.check(t(lang, "Total cost on 3000 patients", "3000 位病人的总代价"), format!("{total:.0} ≤ {:.0}", best * GATE_SLACK), total <= best * GATE_SLACK);
    let hidden = GATE_HIDDEN.iter().filter(|&&h| gate_passes(h, gate_carry(rule, k, h, &gate_run(h)), GATE_HIDDEN_SLACK)).count();
    e.check(t(lang, "Other clinics: costs 20 : 1 and 5 : 1, fewer in need (hidden)", "别的诊所：代价 20 : 1 与 5 : 1、需要的人更少（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = total <= best * GATE_SLACK && hidden == 3;
    e
}

fn gate_solve(s: &mut BenchState) {
    let r = gate_run(GATE_CASE);
    s.dials = vec![gate_best(&r.test, GATE_CASE.2), 2];
}

static CARRY_NAMES: [Tr; 3] = [
    Tr::new("the same number", "同一个数"),
    Tr::new("their lowest cost on validation", "各自验证集上代价最低处"),
    Tr::new("1 ÷ (1 + miss cost ÷ call cost)", "1 ÷ (1 + 漏掉代价 ÷ 多叫代价)"),
];
static GATE_DIALS: [Dial; 2] = [
    Dial::num(Tr::new("Threshold", "门槛"), 1, GATE_STEPS as i32 - 1, 25, 1.0 / GATE_STEPS as f32, 2),
    Dial::named(Tr::new("Other clinics use", "别的诊所用"), 0, &CARRY_NAMES),
];

pub static GATE: Spec = Spec {
    layout: Layout::Plot,
    dials: &GATE_DIALS,
    toggles: &[],
    fault: None,
    init: no_init,
    targets: gate_targets,
    click: no_click,
    eval: gate_eval,
    solve: gate_solve,
};

// ---------------------------------------------------------------- 7-7 运气好的一次

/// A candidate: k nearest neighbours over `n` records drawn with `seed`.
type Model = (u64, usize, usize);
type Pair = (Model, Model);
const LUCK_PAIRS: [Pair; 5] = [
    ((0x7a1, 30, 1), (0x7a1, 30, 9)),
    ((0x7a3, 120, 5), (0x7a3, 120, 9)),
    ((0x7a5, 12, 1), (0x7a4, 240, 9)),
    ((0x7a2, 60, 15), (0x7a2, 60, 5)),
    ((0x7a6, 8, 3), (0x7a3, 120, 15)),
];
const LUCK_OTHER: [Pair; 5] = [
    ((0x7a4, 240, 3), (0x7a4, 240, 15)),
    ((0x7a6, 8, 1), (0x7a2, 60, 5)),
    ((0x7a1, 30, 3), (0x7a1, 30, 15)),
    ((0x7a5, 12, 3), (0x7a3, 120, 9)),
    ((0x7a2, 60, 1), (0x7a4, 240, 5)),
];
const LUCK_DRAWS: usize = 1000;

/// Whether each model is right on each test record.
fn luck_hits(m: Model, test: &[Row]) -> Vec<bool> {
    let train = clinic(m.0, m.1, ROLES_NOISE, 0.0);
    test.iter().map(|r| (votes(&train, &r.x, m.2)[m.2 - 1] > 0.5) == r.label()).collect()
}

/// Gap B − A on the test set and its 95% bootstrap interval (paired, fixed seed).
fn luck_gap(p: Pair, test: &[Row]) -> (f32, f32, f32) {
    let (a, b) = (luck_hits(p.0, test), luck_hits(p.1, test));
    let n = test.len();
    let d: Vec<f32> = (0..n).map(|i| b[i] as i32 as f32 - a[i] as i32 as f32).collect();
    let mut rng = Rng::new(0x77 ^ n as u64);
    let mut draws: Vec<f32> = (0..LUCK_DRAWS).map(|_| (0..n).map(|_| d[rng.below(n as u64) as usize]).sum::<f32>() / n as f32).collect();
    draws.sort_by(f32::total_cmp);
    (mean(&d), draws[LUCK_DRAWS / 40], draws[LUCK_DRAWS - 1 - LUCK_DRAWS / 40])
}

/// (test seed, test patients, model pairs).
type Bout = (u64, usize, &'static [Pair; 5]);
const LUCK_CASE: Bout = (0x771, 50, &LUCK_PAIRS);
/// Hidden: other seeds, 200 patients, other pairs.
const LUCK_HIDDEN: [Bout; 3] = [(0x772, 200, &LUCK_PAIRS), (0x773, 200, &LUCK_OTHER), (0x774, 50, &LUCK_OTHER)];
const LUCK_MARGIN: f32 = 0.05;

/// −1 = A is better, 0 = can't tell, 1 = B is better.
fn luck_verdict(rule: i32, (g, lo, hi): (f32, f32, f32)) -> i32 {
    let call = |better: bool| if better { g.signum() as i32 } else { 0 };
    match rule {
        1 => call(g.abs() >= LUCK_MARGIN - 1e-4),
        2 => call(lo > 0.0 || hi < 0.0),
        _ => call(g != 0.0),
    }
}

/// Gaps for every pair of a bout, and how many verdicts the rule gets right.
fn luck_run((seed, n, pairs): Bout, rule: i32) -> (Vec<(f32, f32, f32)>, usize) {
    let test = clinic(seed, n, ROLES_NOISE, 0.0);
    let gaps: Vec<_> = pairs.iter().map(|&p| luck_gap(p, &test)).collect();
    let right = gaps.iter().filter(|&&g| luck_verdict(rule, g) == luck_verdict(2, g)).count();
    (gaps, right)
}

fn luck_verdict_text(lang: Lang, v: i32) -> &'static str {
    match v {
        1 => t(lang, "B is better", "乙更好"),
        -1 => t(lang, "A is better", "甲更好"),
        _ => t(lang, "can't tell", "分不出"),
    }
}

/// The pairs where the single score calls a winner the spread does not support.
fn luck_lucky(gap: (f32, f32, f32)) -> bool {
    luck_verdict(0, gap) != luck_verdict(2, gap)
}

fn luck_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    let (gaps, _) = luck_run(LUCK_CASE, s.dials[0]);
    gaps.iter()
        .enumerate()
        .map(|(i, g)| {
            let mark = if s.picks.contains(&i) { Mark::Done } else { Mark::Neutral };
            Target::chip(format!("{} {} · {:+.0}%", t(lang, "pair", "第"), i + 1, g.0 * 100.0), mark)
        })
        .collect()
}

fn luck_click(s: &mut BenchState, i: usize) {
    let (gaps, _) = luck_run(LUCK_CASE, 0);
    let Some(&g) = gaps.get(i) else { return };
    if s.evidence {
        return;
    }
    if luck_lucky(g) {
        s.evidence = true;
        s.picks = vec![i];
    } else {
        s.wrong += 1;
    }
}

/// Gap −0.4..0.4 drawn as 0..1 on the chart.
fn luck_y(g: f32) -> f32 {
    0.5 + g * 1.25
}

fn luck_eval(s: &BenchState, lang: Lang) -> Eval {
    let rule = s.dials[0];
    let (gaps, right) = luck_run(LUCK_CASE, rule);
    let mut e = Eval::default();
    // One broken polyline per kind keeps the legend to two entries.
    let off = (-1.0, -1.0);
    let (mut spans, mut ticks) = (Vec::new(), Vec::new());
    for (i, &(g, lo, hi)) in gaps.iter().enumerate() {
        let x = (i as f32 + 0.5) / gaps.len() as f32;
        spans.extend([(x, luck_y(lo)), (x, luck_y(hi)), off]);
        ticks.extend([(x - 0.04, luck_y(g)), (x + 0.04, luck_y(g)), off]);
    }
    e.chart = Some(Chart {
        title: t(lang, "B − A on 50 test patients", "50 位测试病人上的 乙 − 甲").into(),
        x_label: t(lang, "pairs 1 → 5 · dashed line = no difference", "第 1 → 5 对 · 虚线 = 没有差别").into(),
        curves: vec![
            Curve::new(t(lang, "95% resampling interval", "95% 重采样区间"), spans, Mark::Neg),
            Curve::new(t(lang, "gap", "差距"), ticks, Mark::Hot),
        ],
        cursor: None,
        limit: Some(0.5),
    });
    for (i, &g) in gaps.iter().enumerate() {
        let v = luck_verdict(rule, g);
        let label = format!("{} {}{}", t(lang, "Pair", "第"), i + 1, t(lang, ": B − A", " 对：乙 − 甲"));
        let text = format!("{:+.0}% [{:+.0}, {:+.0}] → {}", g.0 * 100.0, g.1 * 100.0, g.2 * 100.0, luck_verdict_text(lang, v));
        e.info(&label, text);
    }
    e.check(t(lang, "Verdicts that hold up", "站得住的结论"), format!("{right} / 5"), right == 5);
    let hidden = LUCK_HIDDEN.iter().filter(|&&c| luck_run(c, rule).1 == 5).count();
    e.check(t(lang, "Other test sets: 200 patients, other pairs (hidden)", "别的测试集：200 位病人、另几对模型（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && right == 5 && hidden == 3;
    e
}

fn luck_solve(s: &mut BenchState) {
    let (gaps, _) = luck_run(LUCK_CASE, 0);
    if let Some(i) = gaps.iter().position(|&g| luck_lucky(g)) {
        luck_click(s, i);
    }
    s.dials = vec![2];
}

static RULE_NAMES: [Tr; 3] = [
    Tr::new("one score is higher", "单次成绩更高"),
    Tr::new("the gap is at least 5 points", "差距至少 5 个百分点"),
    Tr::new("the resampling intervals say so", "重采样区间不跨 0"),
];
static LUCK_DIALS: [Dial; 1] = [Dial::named(Tr::new("Call a winner when", "判定胜负的条件"), 0, &RULE_NAMES)];

pub static LUCK: Spec = Spec {
    layout: Layout::Row,
    dials: &LUCK_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Fifty patients is a tiny test. Draw another fifty and a 4-point lead can turn into a 4-point loss, yet every pair is judged on its single score.",
        "五十位病人的测试太小了。换一批五十位，领先 4 个百分点也可能变成落后 4 个，可每一对都只凭一次成绩就判了胜负。",
    )),
    init: no_init,
    targets: luck_targets,
    click: luck_click,
    eval: luck_eval,
    solve: luck_solve,
};

