//! 第 5 章新增关卡（syllabus.md §3）：多层网络。银婆的沙暴号：
//! 链式法则（5-1）、扇出相加（5-3）、梯度对账（5-4 故障）、三种激活（5-6）、梯度爆炸（5-7 故障）。

use oo_base::{Lang, Rng, Tr, t};

use super::dense::{Dense, Fx, Grads, Loss, Opt, Out, Row, Trainer, fit, layer_norms, sigmoid};
use super::fit::field;
use super::{Bar, BenchState, Cache, Chart, Curve, Dial, Eval, Layout, Mark, Spec, Target, memo, no_click, no_targets};

pub(super) const IDS: &[&str] = &["c05-chain", "c05-fan", "c05-gradcheck", "c05-act", "c05-explode"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c05-chain" => &CHAIN,
        "c05-fan" => &FAN,
        "c05-gradcheck" => &GRADCHECK,
        "c05-act" => &ACT,
        "c05-explode" => &EXPLODE,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// Within 10% of `truth` (or 0.005 of it when it is tiny).
fn close(guess: f32, truth: f32) -> bool {
    (guess - truth).abs() <= (0.1 * truth.abs()).max(0.005)
}

/// How the player combines the pieces; applied to the hidden cases.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Add,
    Multiply,
    Largest,
    AddSizes,
}

fn combine(rule: Rule, v: &[f32]) -> f32 {
    match rule {
        Rule::Add => v.iter().sum(),
        Rule::Multiply => v.iter().product(),
        Rule::Largest => v.iter().copied().fold(0.0f32, |m, x| if x.abs() > m.abs() { x } else { m }),
        Rule::AddSizes => v.iter().map(|x| x.abs()).sum(),
    }
}

// ---------------------------------------------------------------- 5-1 一环扣一环

#[derive(Clone, Copy, PartialEq, Eq)]
enum Act {
    Tanh,
    Sigmoid,
    Relu,
}

impl Act {
    fn f(self, z: f32) -> f32 {
        match self {
            Act::Tanh => z.tanh(),
            Act::Sigmoid => sigmoid(z),
            Act::Relu => z.max(0.0),
        }
    }

    fn slope(self, z: f32) -> f32 {
        let a = self.f(z);
        match self {
            Act::Tanh => 1.0 - a * a,
            Act::Sigmoid => a * (1.0 - a),
            Act::Relu => f32::from(z > 0.0),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Act::Tanh => "tanh",
            Act::Sigmoid => "sigmoid",
            Act::Relu => "ReLU",
        }
    }
}

/// x → z = w·x → a = act(z) → L = ½(a − y)².
#[derive(Clone, Copy)]
struct Chain {
    x: f32,
    w: f32,
    act: Act,
    y: f32,
}

impl Chain {
    /// Local derivatives along the chain, from w to the loss: dz/dw, da/dz, dL/da.
    fn locals(&self) -> [f32; 3] {
        let z = self.w * self.x;
        [self.x, self.act.slope(z), self.act.f(z) - self.y]
    }
}

const CHAINS: [Chain; 4] = [
    Chain { x: 1.5, w: 0.4, act: Act::Tanh, y: -0.5 },
    Chain { x: -2.0, w: 0.3, act: Act::Sigmoid, y: 1.0 },
    Chain { x: 0.8, w: 1.5, act: Act::Relu, y: 2.0 },
    Chain { x: 2.5, w: -0.2, act: Act::Tanh, y: 0.5 },
];

/// Longer hidden chains: x → w → tanh → v → act → loss, five local derivatives.
/// (x, w, v, act, y); one has a saturated tanh (a link near 0), one a weight above 1.
const LONG_CHAINS: [(f32, f32, f32, Act, f32); 4] = [
    (1.2, 0.5, 2.5, Act::Tanh, -1.0),
    (2.0, 1.8, 0.7, Act::Sigmoid, 0.0),
    (-1.5, 0.6, -1.6, Act::Relu, 0.2),
    (0.9, -0.8, 1.3, Act::Tanh, 0.8),
];

fn long_locals(&(x, w, v, act, y): &(f32, f32, f32, Act, f32)) -> [f32; 5] {
    let z1 = w * x;
    let a1 = z1.tanh();
    let z2 = v * a1;
    [x, 1.0 - a1 * a1, v, act.slope(z2), act.f(z2) - y]
}

const LOCAL_STEP: f32 = 0.02;

fn chain_rule(s: &BenchState) -> Rule {
    [Rule::Add, Rule::Multiply, Rule::Largest][s.dials[3].clamp(0, 2) as usize]
}

fn chain_current(s: &BenchState) -> usize {
    s.vals.get(12).map_or(0, |v| *v as usize).min(3)
}

/// The player's local derivatives for chain `c`.
fn chain_guess(s: &BenchState, c: usize) -> [f32; 3] {
    let raw: [f32; 3] = if c == chain_current(s) {
        std::array::from_fn(|k| s.dials[k] as f32)
    } else {
        std::array::from_fn(|k| s.vals.get(c * 3 + k).copied().unwrap_or(0.0))
    };
    raw.map(|v| v * LOCAL_STEP)
}

fn chain_total_ok(s: &BenchState, c: usize) -> bool {
    let truth: f32 = CHAINS[c].locals().iter().product();
    close(combine(chain_rule(s), &chain_guess(s, c)), truth)
}

fn chain_init(s: &mut BenchState) {
    s.vals = vec![0.0; 13];
}

fn chain_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    (0..4)
        .map(|c| {
            let mark = if chain_total_ok(s, c) { Mark::Done } else if c == chain_current(s) { Mark::Pos } else { Mark::Neutral };
            Target::chip(format!("{} {}", t(lang, "chain", "链"), c + 1), mark)
        })
        .collect()
}

/// Switching chains stores the dials and loads the chosen chain's.
fn chain_click(s: &mut BenchState, i: usize) {
    if i >= 4 || s.vals.len() < 13 {
        return;
    }
    let cur = chain_current(s);
    for k in 0..3 {
        s.vals[cur * 3 + k] = s.dials[k] as f32;
        s.dials[k] = s.vals[i * 3 + k] as i32;
    }
    s.vals[12] = i as f32;
}

fn chain_eval(s: &BenchState, lang: Lang) -> Eval {
    let mut e = Eval::default();
    let c = chain_current(s);
    let ch = CHAINS[c];
    let z = ch.w * ch.x;
    let a = ch.act.f(z);
    e.info(t(lang, "Chain", "链"), format!("x = {} → z = {}·x → a = {}(z) → L = ½(a − {})²", ch.x, ch.w, ch.act.name(), ch.y));
    e.info(t(lang, "Forward pass", "前向数值"), format!("z = {z:.3}, a = {a:.3}, L = {:.3}", 0.5 * (a - ch.y).powi(2)));
    let truth = ch.locals();
    let guess = chain_guess(s, c);
    let links = (0..3).filter(|&k| close(guess[k], truth[k])).count();
    e.info(t(lang, "Links within 10%", "误差在 10% 内的环节"), format!("{links} / 3"));
    let rule = chain_rule(s);
    let mut public = 0;
    for k in 0..4 {
        let total = combine(rule, &chain_guess(s, k));
        let ok = chain_total_ok(s, k);
        public += usize::from(ok);
        e.bars.push(Bar {
            label: format!("{} {}", t(lang, "chain", "链"), k + 1),
            value: (total.abs() / 1.5).min(1.0),
            ghost: None,
            text: format!("dL/dw = {total:+.3}"),
            mark: if ok { Mark::Done } else if k == c { Mark::Pos } else { Mark::Neutral },
        });
    }
    e.bars_title = t(lang, "Each chain's dL/dw from your links", "按你的环节合出的各链 dL/dw").into();
    e.check(t(lang, "Chains matching the true dL/dw", "与真实 dL/dw 吻合的链"), format!("{public} / 4"), public == 4);
    let hidden = LONG_CHAINS
        .iter()
        .filter(|lc| {
            let l = long_locals(lc);
            close(combine(rule, &l), l.iter().product())
        })
        .count();
    e.check(t(lang, "Five-link chains (hidden)", "五环的长链（隐藏）"), format!("{hidden} / 4"), hidden == 4);
    e.solved = public == 4 && hidden == 4;
    e
}

fn chain_solve(s: &mut BenchState) {
    chain_init(s);
    for (c, ch) in CHAINS.iter().enumerate() {
        for (k, v) in ch.locals().iter().enumerate() {
            s.vals[c * 3 + k] = (v / LOCAL_STEP).round();
        }
    }
    s.dials = vec![s.vals[0] as i32, s.vals[1] as i32, s.vals[2] as i32, 1];
}

static RULES_CHAIN: [Tr; 3] = [Tr::new("add the links", "各环相加"), Tr::new("multiply the links", "各环相乘"), Tr::new("take the largest", "取最大的一环")];
static CHAIN_DIALS: [Dial; 4] = [
    Dial::num(Tr::new("dz/dw", "dz/dw"), -150, 150, 0, LOCAL_STEP, 2),
    Dial::num(Tr::new("da/dz", "da/dz"), -150, 150, 0, LOCAL_STEP, 2),
    Dial::num(Tr::new("dL/da", "dL/da"), -150, 150, 0, LOCAL_STEP, 2),
    Dial::named(Tr::new("Combine", "合成方式"), 0, &RULES_CHAIN),
];

pub static CHAIN: Spec = Spec {
    layout: Layout::Row,
    dials: &CHAIN_DIALS,
    toggles: &[],
    fault: None,
    init: chain_init,
    targets: chain_targets,
    click: chain_click,
    eval: chain_eval,
    solve: chain_solve,
};

// ---------------------------------------------------------------- 5-3 一分为三

/// Branch gradients reaching one hidden unit h: dL/d(out_i) · w_i for each unit h feeds.
const FANS: [&[f32]; 3] = [&[0.6, 0.35], &[0.8, -0.3], &[0.45, -0.2, 0.3]];

/// Hidden structures: four branches, two that cancel, one dead branch, all negative.
const HIDDEN_FANS: [&[f32]; 4] = [&[0.5, 0.3, -0.2, 0.15], &[0.7, -0.7], &[0.4, 0.0, 0.25], &[-0.3, -0.45]];

const FAN_STEP: f32 = 0.05;

fn fan_close(guess: f32, truth: f32) -> bool {
    (guess - truth).abs() <= (0.1 * truth.abs()).max(0.01)
}

fn fan_rule(s: &BenchState) -> Rule {
    [Rule::Largest, Rule::Add, Rule::AddSizes][s.dials[3].clamp(0, 2) as usize]
}

const FAN_NAMES: [&str; 3] = ["A", "B", "C"];

fn fan_eval(s: &BenchState, lang: Lang) -> Eval {
    let mut e = Eval::default();
    let mut public = 0;
    for (k, fan) in FANS.iter().enumerate() {
        let list: Vec<String> = fan.iter().map(|v| format!("{v:+.2}")).collect();
        let guess = s.dials[k] as f32 * FAN_STEP;
        let ok = fan_close(guess, fan.iter().sum());
        public += usize::from(ok);
        e.info(
            &format!("{} {}", t(lang, "Unit", "单元"), FAN_NAMES[k]),
            format!("{} {} · {}", fan.len(), t(lang, "branches", "条支路"), list.join(", ")),
        );
        for (i, v) in fan.iter().enumerate() {
            e.bars.push(Bar {
                label: format!("{}{}", FAN_NAMES[k], i + 1),
                value: v.abs().min(1.0),
                ghost: None,
                text: format!("{v:+.2}"),
                mark: if ok { Mark::Done } else if *v < 0.0 { Mark::Neg } else { Mark::Pos },
            });
        }
    }
    e.bars_title = t(lang, "Gradient arriving along each branch", "沿各支路传回的梯度").into();
    e.check(t(lang, "Units with the right dL/dh", "dL/dh 正确的单元"), format!("{public} / 3"), public == 3);
    let rule = fan_rule(s);
    let hidden = HIDDEN_FANS.iter().filter(|f| fan_close(combine(rule, f), f.iter().sum())).count();
    e.check(t(lang, "Other units (hidden)", "其他单元（隐藏）"), format!("{hidden} / 4"), hidden == 4);
    e.solved = public == 3 && hidden == 4;
    e
}

fn fan_solve(s: &mut BenchState) {
    let mut d: Vec<i32> = FANS.iter().map(|f| (f.iter().sum::<f32>() / FAN_STEP).round() as i32).collect();
    d.push(1);
    s.dials = d;
}

static RULES_FAN: [Tr; 3] = [
    Tr::new("the largest branch", "取最大的支路"),
    Tr::new("add the branches", "各支路相加"),
    Tr::new("add their sizes", "各支路大小相加"),
];
static FAN_DIALS: [Dial; 4] = [
    Dial::num(Tr::new("dL/dh at A", "A 的 dL/dh"), -60, 60, 0, FAN_STEP, 2),
    Dial::num(Tr::new("dL/dh at B", "B 的 dL/dh"), -60, 60, 0, FAN_STEP, 2),
    Dial::num(Tr::new("dL/dh at C", "C 的 dL/dh"), -60, 60, 0, FAN_STEP, 2),
    Dial::named(Tr::new("Rule for other units", "其他单元的规则"), 0, &RULES_FAN),
];

pub static FAN: Spec = Spec {
    layout: Layout::None,
    dials: &FAN_DIALS,
    toggles: &[],
    fault: None,
    init: super::no_init,
    targets: no_targets,
    click: no_click,
    eval: fan_eval,
    solve: fan_solve,
};

// ---------------------------------------------------------------- 5-4 对不上的账（故障）

/// Sand days on a 2-D map: dangerous inside a ring around the town.
fn ring(seed: u64, n: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32);
            Row::class(vec![u, v], ((u * u + v * v).sqrt() - 0.55).abs() < 0.22)
        })
        .collect()
}

/// Which parts of the hand-written backprop are repaired.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Fix {
    /// Every layer only hears from the first unit above it.
    Keep,
    /// The sum is fixed where the public net shows it (into the first hidden layer).
    Patch,
    /// Every fan-out summed: the checked backprop.
    Checked,
}

/// Granny Yin's backprop: right except for the fan-out sum wherever `fix` leaves it broken.
fn hand_grads(net: &Dense, rows: &[Row], fix: Fix) -> Grads {
    let mut g: Grads = net.layers.iter().map(|(w, b)| (vec![0.0; w.len()], vec![0.0; b.len()])).collect();
    let n = rows.len().max(1) as f32;
    for r in rows {
        let (pre, acts) = net.forward(&r.x);
        let mut delta: Vec<f32> = acts.last().unwrap().iter().zip(&r.y).map(|(o, y)| o - y).collect();
        for l in (0..net.layers.len()).rev() {
            let n_in = net.sizes[l];
            for (o, &d) in delta.iter().enumerate() {
                for i in 0..n_in {
                    g[l].0[o * n_in + i] += d * acts[l][i] / n;
                }
                g[l].1[o] += d / n;
            }
            if l > 0 {
                let w = &net.layers[l].0;
                let broken = fix == Fix::Keep || (fix == Fix::Patch && l != 1);
                let fan = if broken { 1 } else { delta.len() };
                delta = (0..n_in).map(|i| (0..fan).map(|o| delta[o] * w[o * n_in + i]).sum::<f32>() * net.act.df(pre[l - 1][i])).collect();
            }
        }
    }
    g
}

/// A net Granny Yin's code has to train: (sizes, seed). Two outputs use softmax.
const CHECK_NET: (&[usize], u64) = (&[2, 6, 6, 1], 0x541);
const CHECK_HIDDEN: [(&[usize], u64); 3] = [(&[2, 6, 6, 6, 1], 0x542), (&[2, 8, 8, 2], 0x543), (&[2, 5, 7, 1], 0x544)];
const CHECK_STEPS: usize = 300;
const CHECK_TARGET: f32 = 0.9;
/// A cell is out of balance when hand and numeric gradients differ by more than this share.
const CHECK_HOT: f32 = 0.2;
/// Largest relative gap that still counts as a passing gradient check.
const CHECK_PASS: f32 = 0.1;

fn check_data(sizes: &[usize], seed: u64) -> (Vec<Row>, Vec<Row>) {
    let two = *sizes.last().unwrap() == 2;
    let fix = |rows: Vec<Row>| -> Vec<Row> {
        if two { rows.into_iter().map(|r| { let k = r.label(); Row::new(r.x, vec![f32::from(!k), f32::from(k)]) }).collect() } else { rows }
    };
    (fix(ring(seed, 200)), fix(ring(seed ^ 0x7e57, 300)))
}

fn check_net((sizes, seed): (&[usize], u64)) -> Dense {
    let out = if *sizes.last().unwrap() == 2 { Out::Softmax } else { Out::Sigmoid };
    Dense::new(sizes, Fx::Tanh, out, 1.0, seed)
}

fn rel_gap(a: f32, b: f32) -> f32 {
    (a - b).abs() / (a.abs() + b.abs() + 1e-4)
}

/// Relative gap between the hand gradient and the numeric one for every weight, layer by layer.
fn check_gaps(case: (&'static [usize], u64), fix: Fix) -> Vec<f32> {
    static CACHE: Cache<((usize, u64), Fix), Vec<f32>> = Cache::new(Default::default);
    memo(&CACHE, ((case.0.len() * 100 + case.0[1], case.1), fix), || {
        let net = check_net(case);
        let (train, _) = check_data(case.0, case.1);
        let rows = &train[..60];
        let g = hand_grads(&net, rows, fix);
        let mut out = Vec::new();
        for (l, (w, _)) in g.iter().enumerate() {
            for (i, &a) in w.iter().enumerate() {
                out.push(rel_gap(a, net.numeric(rows, Loss::Xent, l, i, 1e-2)));
            }
        }
        out
    })
}

/// Test accuracy after training with the hand gradients.
fn check_train(case: (&'static [usize], u64), fix: Fix, lr: f32) -> (f32, Vec<f32>) {
    static CACHE: Cache<((usize, u64), Fix, u32), (f32, Vec<f32>)> = Cache::new(Default::default);
    memo(&CACHE, ((case.0.len() * 100 + case.0[1], case.1), fix, lr.to_bits()), || {
        let mut net = check_net(case);
        let (train, test) = check_data(case.0, case.1);
        let mut tr = Trainer::new(&net, Opt::Adam, lr);
        let mut curve = vec![net.loss(&test, Loss::Xent)];
        for k in 0..CHECK_STEPS {
            let g = hand_grads(&net, &train, fix);
            tr.apply(&mut net, &g, 0.0);
            if (k + 1) % 10 == 0 {
                curve.push(net.loss(&test, Loss::Xent));
            }
        }
        (net.accuracy(&test), curve)
    })
}

const CHECK_RATES: [f32; 5] = [0.003, 0.01, 0.03, 0.1, 0.3];

fn check_fix(s: &BenchState) -> Fix {
    [Fix::Keep, Fix::Patch, Fix::Checked][s.dials[0].clamp(0, 2) as usize]
}

/// Weight cell `i` of the public net as (layer, index, rows above, columns).
fn check_cell(i: usize) -> (usize, usize) {
    let sizes = CHECK_NET.0;
    let mut i = i;
    for l in 0..sizes.len() - 1 {
        let n = sizes[l] * sizes[l + 1];
        if i < n {
            return (l, i);
        }
        i -= n;
    }
    (sizes.len() - 2, 0)
}

fn check_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let gaps = check_gaps(CHECK_NET, check_fix(s));
    gaps.iter()
        .enumerate()
        .map(|(i, &g)| {
            let mark = if s.picks.contains(&i) { Mark::Pos } else if g > CHECK_HOT { Mark::Hot } else { Mark::Done };
            let (l, _) = check_cell(i);
            Target::chip(format!("{}·{:.0}", l + 1, g * 100.0), mark)
        })
        .collect()
}

fn check_click(s: &mut BenchState, i: usize) {
    let gaps = check_gaps(CHECK_NET, check_fix(s));
    let Some(&g) = gaps.get(i) else { return };
    s.picks = vec![i];
    if s.evidence {
        return;
    }
    if g > CHECK_HOT {
        s.evidence = true;
    } else {
        s.wrong += 1;
    }
}

fn check_eval(s: &BenchState, lang: Lang) -> Eval {
    let (fix, lr) = (check_fix(s), CHECK_RATES[s.dials[1].clamp(0, 4) as usize]);
    let gaps = check_gaps(CHECK_NET, fix);
    let mut e = Eval::default();
    if let Some(&i) = s.picks.last() {
        let (l, k) = check_cell(i);
        let net = check_net(CHECK_NET);
        let (train, _) = check_data(CHECK_NET.0, CHECK_NET.1);
        let hand = hand_grads(&net, &train[..60], fix)[l].0[k];
        let num = net.numeric(&train[..60], Loss::Xent, l, k, 1e-2);
        e.info(t(lang, "Picked weight", "选中的权重"), format!("{} {}, #{}", t(lang, "layer", "第"), l + 1, k + 1));
        e.info(t(lang, "Backprop vs. numeric", "反向传播 vs 数值"), format!("{hand:+.4} vs {num:+.4}"));
    }
    let mut start = 0;
    for l in 0..CHECK_NET.0.len() - 1 {
        let n = CHECK_NET.0[l] * CHECK_NET.0[l + 1];
        let worst = gaps[start..start + n].iter().copied().fold(0.0f32, f32::max);
        start += n;
        e.bars.push(Bar {
            label: format!("{} {}", t(lang, "layer", "层"), l + 1),
            value: worst.min(1.0),
            ghost: Some(CHECK_PASS),
            text: pct(worst),
            mark: if worst <= CHECK_PASS { Mark::Done } else { Mark::Hot },
        });
    }
    e.bars_title = t(lang, "Worst gap per layer (backprop vs. numeric)", "每层最大差距（反向传播 vs 数值）").into();
    e.info(t(lang, "Mismatch pointed out", "指出的对不上的格"), found(lang, s));
    let worst = gaps.iter().copied().fold(0.0f32, f32::max);
    e.check(t(lang, "Gradient check, this net", "梯度对账，本网络"), format!("{} ≤ {}", pct(worst), pct(CHECK_PASS)), worst <= CHECK_PASS);
    let (acc, curve) = check_train(CHECK_NET, fix, lr);
    e.check(t(lang, "Test accuracy after 300 steps", "300 步后的测试准确率"), format!("{} ≥ {}", pct(acc), pct(CHECK_TARGET)), acc >= CHECK_TARGET);
    let hidden = CHECK_HIDDEN
        .iter()
        .filter(|&&c| check_gaps(c, fix).iter().all(|&g| g <= CHECK_PASS) && check_train(c, fix, lr).0 >= CHECK_TARGET)
        .count();
    e.check(t(lang, "Deeper and wider nets (hidden)", "更深更宽的网络（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    let top = curve.iter().copied().fold(1e-3f32, f32::max);
    e.chart = Some(Chart {
        title: t(lang, "Test loss while training", "训练中的测试损失").into(),
        x_label: t(lang, "step", "步").into(),
        curves: vec![Curve::new("", curve.iter().enumerate().map(|(i, v)| (i as f32 / (curve.len() - 1) as f32, v / top)).collect(), Mark::Pos)],
        cursor: None,
        limit: None,
    });
    e.solved = s.evidence && worst <= CHECK_PASS && acc >= CHECK_TARGET && hidden == 3;
    e
}

fn check_solve(s: &mut BenchState) {
    let first = check_gaps(CHECK_NET, Fix::Keep).iter().position(|&g| g > CHECK_HOT).unwrap_or(0);
    s.dials = vec![0, 1];
    check_click(s, first);
    s.dials = vec![2, 2];
}

static FIXES: [Tr; 3] = [
    Tr::new("as written", "原样"),
    Tr::new("patch the first hidden layer", "只补第一隐藏层"),
    Tr::new("sum every fan-out", "每处扇出都求和"),
];
static CHECK_RATE_NAMES: [Tr; 5] = [
    Tr::new("0.003", "0.003"),
    Tr::new("0.01", "0.01"),
    Tr::new("0.03", "0.03"),
    Tr::new("0.1", "0.1"),
    Tr::new("0.3", "0.3"),
];
static CHECK_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Backprop", "反向传播"), 0, &FIXES),
    Dial::named(Tr::new("Learning rate (Adam)", "学习率（Adam）"), 1, &CHECK_RATE_NAMES),
];

pub static GRADCHECK: Spec = Spec {
    layout: Layout::Grid(6),
    dials: &CHECK_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Granny Yin's backprop trains, but some weights' gradients disagree with the numeric ones. Each unit only hears from the first unit above it.",
        "银婆手写的反向传播能训练，可有些权重的梯度和数值梯度对不上。每个单元只听到了上面第一个单元的回传。",
    )),
    init: super::no_init,
    targets: check_targets,
    click: check_click,
    eval: check_eval,
    solve: check_solve,
};

// ---------------------------------------------------------------- 5-6 三种开关

/// Two interleaved sand spirals (`turns` turns each), coordinates times `spread`.
fn spiral(seed: u64, n: usize, turns: f32, spread: f32) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let k = i % 2 == 0;
            let r = rng.range(0.15, 1.0) as f32;
            let a = r * turns * std::f32::consts::TAU + if k { 0.0 } else { std::f32::consts::PI };
            let (u, v) = (r * a.cos() + rng.normal() as f32 * 0.04, r * a.sin() + rng.normal() as f32 * 0.04);
            Row::class(vec![u * spread, v * spread], k)
        })
        .collect()
}

/// A spiral task: (layers of 8, turns, input scale, seed).
type Spiral = (usize, f32, f32, u64);
const ACT_CASE: Spiral = (6, 1.0, 1.0, 0x561);
/// Hidden: another seed, ten layers, a tighter spiral, inputs three times larger.
const ACT_HIDDEN: [Spiral; 3] = [(10, 1.0, 1.0, 0x581), (6, 1.25, 1.0, 0x5a1), (6, 1.0, 3.0, 0x591)];
const ACT_STEPS: usize = 150;
const ACT_TARGET: f32 = 0.9;
const ACT_FX: [Fx; 3] = [Fx::Sigmoid, Fx::Tanh, Fx::Relu];
const ACT_RATES: [f32; 4] = [0.003, 0.01, 0.02, 0.03];

#[derive(Clone)]
struct ActRun {
    acc: f32,
    curve: Vec<f32>,
    /// Gradient size per layer at the start, first layer first.
    norms: Vec<f32>,
    net: Dense,
}

fn act_run((depth, turns, spread, seed): Spiral, fx: usize, lr: usize) -> ActRun {
    static CACHE: Cache<(usize, u32, u32, u64, usize, usize), ActRun> = Cache::new(Default::default);
    memo(&CACHE, (depth, turns.to_bits(), spread.to_bits(), seed, fx, lr), || {
        let train = spiral(seed, 300, turns, spread);
        let test = spiral(seed ^ 1, 300, turns, spread);
        let mut sizes = vec![2];
        sizes.extend(std::iter::repeat_n(8, depth));
        sizes.push(1);
        let gain = if ACT_FX[fx] == Fx::Relu { std::f32::consts::SQRT_2 } else { 1.0 };
        let mut net = Dense::new(&sizes, ACT_FX[fx], Out::Sigmoid, gain, seed ^ 2);
        let norms = layer_norms(&net.grads(&train, Loss::Xent, false));
        let curve = fit(&mut net, &train, Loss::Xent, Opt::Adam, ACT_RATES[lr], ACT_STEPS);
        ActRun { acc: net.accuracy(&test), curve, norms, net }
    })
}

fn act_eval(s: &BenchState, lang: Lang) -> Eval {
    let (fx, lr) = (s.dials[0].clamp(0, 2) as usize, s.dials[1].clamp(0, 3) as usize);
    let r = act_run(ACT_CASE, fx, lr);
    let mut e = Eval::default();
    let net = &r.net;
    let mut map = field(24, |x, y| net.p(&[x * 2.0 - 1.0, y * 2.0 - 1.0]));
    map.label = t(lang, "Test map after training", "训练后的判断图").into();
    e.images.push(map);
    let last = *r.norms.last().unwrap();
    for (l, &n) in r.norms.iter().enumerate() {
        let ratio = n / last.max(1e-12);
        e.bars.push(Bar {
            label: format!("{}", l + 1),
            value: ((ratio.max(1e-6).log10() + 6.0) / 7.0).clamp(0.0, 1.0),
            ghost: Some(6.0 / 7.0),
            text: format!("{n:.0e}"),
            mark: if ratio < 0.01 { Mark::Hot } else if ratio < 0.1 { Mark::Neg } else { Mark::Done },
        });
    }
    e.bars_title = t(lang, "Gradient size per layer at the start (input → output, log scale)", "起点处各层梯度大小（输入 → 输出，对数刻度）").into();
    e.info(t(lang, "First layer / last layer", "第一层 / 最后一层"), format!("{:.0e}", r.norms[0] / last.max(1e-12)));
    let reach = r.curve.iter().position(|&v| v < 0.25);
    e.info(t(lang, "Step where loss falls below 0.25", "损失降到 0.25 以下的那一步"), reach.map_or("—".into(), |k| k.to_string()));
    e.check(t(lang, "Test accuracy after 150 steps", "150 步后的测试准确率"), format!("{} ≥ {}", pct(r.acc), pct(ACT_TARGET)), r.acc >= ACT_TARGET);
    let hidden = ACT_HIDDEN.iter().filter(|&&c| act_run(c, fx, lr).acc >= ACT_TARGET).count();
    e.check(t(lang, "Deeper, tighter, larger inputs (hidden)", "更深、更密、输入更大（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = r.acc >= ACT_TARGET && hidden == 3;
    e
}

fn act_solve(s: &mut BenchState) {
    s.dials = vec![2, 1];
}

static ACT_NAMES: [Tr; 3] = [Tr::new("sigmoid", "sigmoid"), Tr::new("tanh", "tanh"), Tr::new("ReLU", "ReLU")];
static ACT_RATE_NAMES: [Tr; 4] = [Tr::new("0.003", "0.003"), Tr::new("0.01", "0.01"), Tr::new("0.02", "0.02"), Tr::new("0.03", "0.03")];
static ACT_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Activation between layers", "层间激活"), 0, &ACT_NAMES),
    Dial::named(Tr::new("Learning rate (Adam)", "学习率（Adam）"), 1, &ACT_RATE_NAMES),
];

pub static ACT: Spec = Spec {
    layout: Layout::Plot,
    dials: &ACT_DIALS,
    toggles: &[],
    fault: None,
    init: super::no_init,
    targets: no_targets,
    click: no_click,
    eval: act_eval,
    solve: act_solve,
};

// ---------------------------------------------------------------- 5-7 越传越大（故障）

/// Sand height over a 2-D patch of dunes: a smooth target for regression.
fn dunes(seed: u64, n: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.range(-1.0, 1.0) as f32, rng.range(-1.0, 1.0) as f32);
            let h = 0.5 * (2.5 * u).sin() + 0.3 * (2.0 * v + u).cos() + 0.05 * rng.normal() as f32;
            Row::new(vec![u, v], vec![h])
        })
        .collect()
}

/// A deep regression net: (hidden layers of 16, activation, naive std, seed).
type Deep = (usize, Fx, f32, u64);
const DEEP_CASE: Deep = (10, Fx::Relu, 2.0, 0x571);
/// Hidden: another seed, sixteen layers, a larger naive scale, tanh instead of ReLU.
const DEEP_HIDDEN: [Deep; 3] = [(10, Fx::Relu, 2.0, 0x581), (16, Fx::Relu, 3.0, 0x591), (16, Fx::Tanh, 3.0, 0x5a1)];
const DEEP_STEPS: usize = 200;
const DEEP_TARGET: f32 = 0.03;
/// A layer's backward signal counts as exploded once it is this many times the output's.
const DEEP_BLOWUP: f32 = 1e3;
const DEEP_RATES: [f32; 4] = [0.001, 0.003, 0.01, 0.03];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Init {
    Naive,
    Xavier,
    He,
}

fn deep_net((depth, fx, std, seed): Deep, init: Init) -> Dense {
    let mut sizes = vec![2];
    sizes.extend(std::iter::repeat_n(16, depth));
    sizes.push(1);
    match init {
        Init::Naive => Dense::with_std(&sizes, fx, Out::Linear, std, seed ^ 3),
        Init::Xavier => Dense::new(&sizes, fx, Out::Linear, 1.0, seed ^ 3),
        Init::He => Dense::new(&sizes, fx, Out::Linear, std::f32::consts::SQRT_2, seed ^ 3),
    }
}

/// Size of dL/dz at every layer relative to the output layer's, output first.
fn deep_signal(net: &Dense, rows: &[Row]) -> Vec<f32> {
    let n = net.layers.len();
    let mut sum = vec![0.0f32; n];
    for r in rows {
        let (pre, acts) = net.forward(&r.x);
        let mut delta: Vec<f32> = acts[n].iter().zip(&r.y).map(|(o, y)| o - y).collect();
        for l in (0..n).rev() {
            sum[n - 1 - l] += delta.iter().map(|d| d * d).sum::<f32>().sqrt();
            if l > 0 {
                let (w, n_in) = (&net.layers[l].0, net.sizes[l]);
                delta = (0..n_in).map(|i| delta.iter().enumerate().map(|(o, d)| d * w[o * n_in + i]).sum::<f32>() * net.act.df(pre[l - 1][i])).collect();
            }
        }
    }
    let top = sum[0].max(1e-30);
    sum.iter().map(|v| v / top).collect()
}

/// The first layer, counting back from the output, whose signal passes `DEEP_BLOWUP`.
fn deep_onset() -> Option<usize> {
    let net = deep_net(DEEP_CASE, Init::Naive);
    deep_signal(&net, &dunes(DEEP_CASE.3, 200)[..40]).iter().position(|&v| !v.is_finite() || v > DEEP_BLOWUP)
}

#[derive(Clone)]
struct DeepRun {
    test: f32,
    curve: Vec<f32>,
    /// First step whose loss is NaN or infinite.
    nan: Option<usize>,
}

fn deep_run(case: Deep, init: Init, lr: usize) -> DeepRun {
    static CACHE: Cache<(usize, bool, u32, u64, Init, usize), DeepRun> = Cache::new(Default::default);
    memo(&CACHE, (case.0, case.1 == Fx::Relu, case.2.to_bits(), case.3, init, lr), || {
        let (train, test) = (dunes(case.3, 200), dunes(case.3 ^ 1, 200));
        let mut net = deep_net(case, init);
        let curve = fit(&mut net, &train, Loss::Mse, Opt::Sgd, DEEP_RATES[lr], DEEP_STEPS);
        let nan = curve.iter().position(|v| !v.is_finite());
        DeepRun { test: net.loss(&test, Loss::Mse), curve, nan }
    })
}

fn deep_init(s: &BenchState) -> Init {
    [Init::Naive, Init::Xavier, Init::He][s.dials[0].clamp(0, 2) as usize]
}

fn deep_lr(s: &BenchState) -> usize {
    s.dials[1].clamp(0, 3) as usize
}

fn signal_text(v: f32) -> String {
    if v.is_finite() { format!("×{v:.0e}") } else { "×∞".into() }
}

/// Chips for every layer, output first; they always show the naive starter.
fn deep_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    let net = deep_net(DEEP_CASE, Init::Naive);
    deep_signal(&net, &dunes(DEEP_CASE.3, 200)[..40])
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let name = if k == 0 { t(lang, "out", "输出").to_string() } else { format!("L{}", DEEP_CASE.0 + 1 - k) };
            let mark = if s.picks.contains(&k) { Mark::Pos } else { Mark::Neutral };
            Target::chip(format!("{name} {}", signal_text(v)), mark)
        })
        .collect()
}

fn deep_click(s: &mut BenchState, i: usize) {
    if s.evidence || i > DEEP_CASE.0 {
        return;
    }
    if deep_onset() == Some(i) {
        s.evidence = true;
        s.picks = vec![i];
    } else {
        s.wrong += 1;
    }
}

fn deep_eval(s: &BenchState, lang: Lang) -> Eval {
    let (init, lr) = (deep_init(s), deep_lr(s));
    let r = deep_run(DEEP_CASE, init, lr);
    let mut e = Eval::default();
    let net = deep_net(DEEP_CASE, init);
    for (k, &v) in deep_signal(&net, &dunes(DEEP_CASE.3, 200)[..40]).iter().enumerate() {
        let size = if v.is_finite() { v.max(1e-6).log10() } else { 12.0 };
        e.bars.push(Bar {
            label: if k == 0 { t(lang, "out", "输出").into() } else { format!("L{}", DEEP_CASE.0 + 1 - k) },
            value: ((size + 6.0) / 18.0).clamp(0.0, 1.0),
            ghost: Some((DEEP_BLOWUP.log10() + 6.0) / 18.0),
            text: signal_text(v),
            mark: if !v.is_finite() || v > DEEP_BLOWUP { Mark::Hot } else if v < 1e-3 { Mark::Neg } else { Mark::Done },
        });
    }
    e.bars_title = t(lang, "Backward signal per layer vs. the output (output → input, log scale)", "各层回传信号相对输出层的倍数（输出 → 输入，对数刻度）").into();
    e.check(t(lang, "No NaN in 200 steps", "200 步内没有 NaN"), r.nan.map_or(t(lang, "none", "没有").into(), |k| format!("{} {k}", t(lang, "NaN at step", "NaN 出现在第"))), r.nan.is_none());
    let loss = if !r.test.is_finite() { "NaN".into() } else if r.test > 1e3 { format!("{:.0e}", r.test) } else { format!("{:.3}", r.test) };
    let ok = r.test <= DEEP_TARGET;
    e.check(t(lang, "Test loss", "测试损失"), format!("{loss} ≤ {DEEP_TARGET}"), ok);
    let hidden = DEEP_HIDDEN.iter().filter(|&&c| deep_run(c, init, lr).test <= DEEP_TARGET).count();
    e.check(t(lang, "Other seeds, 16 layers, tanh (hidden)", "别的种子、16 层、tanh（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    let pts: Vec<(f32, f32)> = r.curve.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(k, v)| (k as f32 / DEEP_STEPS as f32, (v.max(1e-3).log10() + 3.0) / 6.0)).collect();
    let goal = (DEEP_TARGET.log10() + 3.0) / 6.0;
    e.chart = Some(Chart {
        title: t(lang, "Training loss (log scale)", "训练损失（对数刻度）").into(),
        x_label: t(lang, "step", "步").into(),
        curves: vec![Curve::new("", pts, if r.nan.is_some() { Mark::Hot } else { Mark::Pos })],
        cursor: r.nan.map(|k| k as f32 / DEEP_STEPS as f32),
        limit: Some(goal),
    });
    e.solved = s.evidence && r.nan.is_none() && ok && hidden == 3;
    e
}

fn deep_solve(s: &mut BenchState) {
    if let Some(k) = deep_onset() {
        deep_click(s, k);
    }
    s.dials = vec![2, 3];
}

static INITS: [Tr; 3] = [
    Tr::new("fixed std (2.0)", "固定标准差（2.0）"),
    Tr::new("scaled by width (1/√n)", "按层宽缩放（1/√n）"),
    Tr::new("scaled by width (√2/√n)", "按层宽缩放（√2/√n）"),
];
static DEEP_RATE_NAMES: [Tr; 4] = [Tr::new("0.001", "0.001"), Tr::new("0.003", "0.003"), Tr::new("0.01", "0.01"), Tr::new("0.03", "0.03")];
static DEEP_DIALS: [Dial; 2] = [
    Dial::named(Tr::new("Initialisation", "初始化"), 0, &INITS),
    Dial::named(Tr::new("Learning rate (SGD)", "学习率（SGD）"), 2, &DEEP_RATE_NAMES),
];

pub static EXPLODE: Spec = Spec {
    layout: Layout::Row,
    dials: &DEEP_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Every layer multiplies the backward signal by roughly its weight scale. With std 2.0 on 16-wide layers that is several times per layer, so ten layers overflow and the loss turns into NaN.",
        "每一层都把回传信号乘上大约它的权重尺度。16 宽的层用标准差 2.0，每层就放大好几倍，十层下来溢出，损失变成 NaN。",
    )),
    init: super::no_init,
    targets: deep_targets,
    click: deep_click,
    eval: deep_eval,
    solve: deep_solve,
};
