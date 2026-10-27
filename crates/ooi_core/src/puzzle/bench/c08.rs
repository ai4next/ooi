//! 第 8 章新增关卡（syllabus.md §3）：卷积。豆芽的邮局：
//! 滑动的点积（8-2）、步长过大（8-4 故障）、平移出画面（8-7 故障）、盖章检测（8-8 委托）。

use oo_base::{Lang, Rng, Tr, t};

use super::conv::{ConvNet, coverage, train};
use super::dense::Row;
use super::tune::GLYPHS;
use super::{BenchState, Cache, Dial, Eval, Image, Layout, Mark, Spec, Target, memo, no_init};

pub(super) const IDS: &[&str] = &["c08-slide", "c08-stride", "c08-cut"];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    Some(match id {
        "c08-slide" => &SLIDE,
        "c08-stride" => &STRIDE,
        "c08-cut" => &CUT,
        _ => return None,
    })
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

fn found(lang: Lang, s: &BenchState) -> &'static str {
    if s.evidence { t(lang, "found", "已指证") } else { t(lang, "not yet", "还没有") }
}

/// The four district digits on the postcodes.
const DISTRICTS: [usize; 4] = [1, 7, 2, 4];

/// Glyph `d` (5×7) with its top-left at (dx, dy) on a `side` canvas, 0/1 pixels. Strokes that
/// land outside the canvas are lost; `thick` doubles every stroke to the right.
fn glyph(d: usize, side: usize, dx: i32, dy: i32, thick: bool) -> Vec<f32> {
    let mut g = vec![0.0; side * side];
    for (r, row) in GLYPHS[d].iter().enumerate() {
        for (c, ch) in row.bytes().enumerate() {
            for extra in 0..=i32::from(thick) {
                let (y, x) = (r as i32 + dy, c as i32 + dx + extra);
                if ch == b'1' && (0..side as i32).contains(&x) && (0..side as i32).contains(&y) {
                    g[y as usize * side + x as usize] = 1.0;
                }
            }
        }
    }
    g
}

fn speckle(px: &mut [f32], rng: &mut Rng, rate: f64) {
    for p in px.iter_mut() {
        if rng.chance(rate) {
            *p = 1.0 - *p;
        }
    }
}

fn one_hot(c: usize, n: usize) -> Vec<f32> {
    (0..n).map(|k| f32::from(k == c)).collect()
}

fn image(label: &str, w: usize, px: Vec<f32>) -> Image {
    Image { label: label.into(), w, px }
}

// ---------------------------------------------------------------- 8-2 滑动的点积

/// A worked convolution: square image, 3×3 kernel, stride and zero padding; small integers.
struct Slide {
    img: &'static [i8],
    side: usize,
    kernel: [i8; 9],
    stride: usize,
    pad: usize,
}

const SLIDES: [Slide; 3] = [
    Slide {
        img: &[
            0, 0, 1, 1, 0, 0, 0, 0, //
            0, 1, 1, 1, 0, 0, 0, 0, //
            0, 0, 0, 1, 0, 0, 0, 0, //
            0, 0, 0, 1, 0, 0, 1, 0, //
            0, 0, 0, 1, 0, 1, 1, 0, //
            0, 0, 0, 1, 0, 0, 1, 0, //
            0, 0, 1, 1, 1, 0, 1, 0, //
            0, 0, 0, 0, 0, 0, 1, 0,
        ],
        side: 8,
        kernel: [0, 1, 0, 0, 1, 0, 0, 1, 0],
        stride: 1,
        pad: 0,
    },
    Slide {
        img: &[
            2, 2, 2, 0, 0, 0, //
            2, 0, 0, 0, 1, 0, //
            2, 2, 0, 0, 1, 0, //
            0, 0, 0, 1, 1, 1, //
            1, 1, 0, 0, 1, 0, //
            0, 0, 0, 0, 1, 0,
        ],
        side: 6,
        kernel: [1, 1, 1, 1, 0, 0, 1, 1, 1],
        stride: 2,
        pad: 0,
    },
    Slide {
        img: &[
            1, 0, 0, 0, 0, 1, //
            0, 1, 0, 0, 1, 0, //
            0, 0, 1, 1, 0, 0, //
            0, 0, 1, 1, 0, 0, //
            0, 1, 0, 0, 1, 0, //
            1, 0, 0, 0, 0, 1,
        ],
        side: 6,
        kernel: [1, 0, -1, 0, 2, 0, -1, 0, 1],
        stride: 1,
        pad: 1,
    },
];

/// Hidden: images 9 wide, stride 2, a ring of padding, kernels with negatives and zeros.
const SLIDES_HIDDEN: [(usize, [i8; 9], usize, usize, u64); 3] = [
    (9, [-1, 0, 1, -2, 0, 2, -1, 0, 1], 2, 0, 0x821),
    (9, [0, -1, 0, -1, 4, -1, 0, -1, 0], 1, 1, 0x822),
    (8, [1, -1, 0, 2, 0, -2, 0, 1, -1], 2, 1, 0x823),
];

static SIZE_RULES: [Tr; 4] = [
    Tr::new("n − k + 1", "n − k + 1"),
    Tr::new("⌊(n + 2p − k) ÷ s⌋ + 1", "⌊(n + 2p − k) ÷ s⌋ + 1"),
    Tr::new("n ÷ s", "n ÷ s"),
    Tr::new("n", "n"),
];
static CELL_RULES: [Tr; 4] = [
    Tr::new("kernel × whole image, once", "核和整张图乘一次"),
    Tr::new("kernel · the patch under it", "核 · 它盖住的那一小块"),
    Tr::new("sum of the patch", "那一小块的和"),
    Tr::new("largest product in the patch", "小块里最大的一个乘积"),
];

fn size_by(rule: i32, n: usize, k: usize, s: usize, p: usize) -> usize {
    match rule {
        0 => n + 1 - k,
        1 => (n + 2 * p - k) / s + 1,
        2 => n.div_ceil(s),
        _ => n,
    }
}

/// The output under a cell rule, at the true output size (rule 0 gives one number).
fn slide_out(rule: i32, img: &[i32], n: usize, kernel: &[i8; 9], s: usize, p: usize) -> Vec<i32> {
    let at = |r: i32, c: i32| if (0..n as i32).contains(&r) && (0..n as i32).contains(&c) { img[r as usize * n + c as usize] } else { 0 };
    if rule == 0 {
        let sum = (0..n * n).map(|i| img[i] * i32::from(kernel[(i / n) * 3 / n * 3 + (i % n) * 3 / n])).sum();
        return vec![sum];
    }
    let m = size_by(1, n, 3, s, p);
    let mut out = Vec::with_capacity(m * m);
    for i in 0..m {
        for j in 0..m {
            let (r0, c0) = ((i * s) as i32 - p as i32, (j * s) as i32 - p as i32);
            let terms = (0..9).map(|q| (at(r0 + q / 3, c0 + q % 3), i32::from(kernel[q as usize])));
            out.push(match rule {
                1 => terms.map(|(x, w)| x * w).sum(),
                2 => terms.map(|(x, _)| x).sum(),
                _ => terms.map(|(x, w)| x * w).max().unwrap_or(0),
            });
        }
    }
    out
}

fn slide_hidden_img(n: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed);
    (0..n * n).map(|_| rng.below(3) as i32 - i32::from(rng.chance(0.2))).collect()
}

fn slide_img(c: &Slide) -> Vec<i32> {
    c.img.iter().map(|&v| i32::from(v)).collect()
}

fn slide_current(s: &BenchState) -> usize {
    s.vals.get(3).map_or(0, |v| *v as usize).min(2)
}

/// The player's output-size answer for case `c`.
fn slide_guess(s: &BenchState, c: usize) -> i32 {
    if c == slide_current(s) { s.dials[0] } else { s.vals.get(c).copied().unwrap_or(1.0) as i32 }
}

fn slide_ok(s: &BenchState, c: usize) -> (bool, bool) {
    let k = &SLIDES[c];
    let truth = size_by(1, k.side, 3, k.stride, k.pad);
    let img = slide_img(k);
    let cells = slide_out(s.dials[2], &img, k.side, &k.kernel, k.stride, k.pad) == slide_out(1, &img, k.side, &k.kernel, k.stride, k.pad);
    (slide_guess(s, c) == truth as i32, cells)
}

fn slide_init(s: &mut BenchState) {
    s.vals = vec![1.0, 1.0, 1.0, 0.0];
}

fn slide_targets(s: &BenchState, lang: Lang) -> Vec<Target> {
    (0..SLIDES.len())
        .map(|c| {
            let (size, cells) = slide_ok(s, c);
            let mark = if size && cells { Mark::Done } else if c == slide_current(s) { Mark::Pos } else { Mark::Neutral };
            let k = &SLIDES[c];
            Target::chip(format!("{} {} · {}×{}, s{}, p{}", t(lang, "image", "图"), c + 1, k.side, k.side, k.stride, k.pad), mark)
        })
        .collect()
}

/// Switching images stores the size answer and loads the chosen image's.
fn slide_click(s: &mut BenchState, i: usize) {
    if i >= SLIDES.len() || s.vals.len() < 4 {
        return;
    }
    let cur = slide_current(s);
    s.vals[cur] = s.dials[0] as f32;
    s.dials[0] = s.vals[i] as i32;
    s.vals[3] = i as f32;
}

fn scaled(v: &[i32]) -> Vec<f32> {
    let top = v.iter().map(|x| x.abs()).max().unwrap_or(1).max(1) as f32;
    v.iter().map(|&x| x as f32 / top).collect()
}

fn slide_eval(s: &BenchState, lang: Lang) -> Eval {
    let mut e = Eval::default();
    let c = slide_current(s);
    let k = &SLIDES[c];
    let img = slide_img(k);
    let out = slide_out(s.dials[2], &img, k.side, &k.kernel, k.stride, k.pad);
    let side = (out.len() as f32).sqrt() as usize;
    // The input is drawn with its padding ring so the kernel's first position is visible.
    let n = k.side + 2 * k.pad;
    let padded: Vec<i32> = (0..n * n)
        .map(|i| {
            let (r, col) = ((i / n) as i32 - k.pad as i32, (i % n) as i32 - k.pad as i32);
            if (0..k.side as i32).contains(&r) && (0..k.side as i32).contains(&col) { img[r as usize * k.side + col as usize] } else { 0 }
        })
        .collect();
    e.images.push(image(t(lang, "image (with padding)", "图（含填充）"), n, scaled(&padded)));
    e.images.push(image(t(lang, "kernel", "核"), 3, scaled(&k.kernel.map(i32::from))));
    e.images.push(image(t(lang, "your rule's feature map", "按你的规则算出的特征图"), side.max(1), scaled(&out)));
    let kern = |r: usize| k.kernel[r * 3..r * 3 + 3].iter().map(|v| format!("{v:+}")).collect::<Vec<_>>().join(" ");
    e.info(t(lang, "Kernel rows", "核的三行"), format!("{} / {} / {}", kern(0), kern(1), kern(2)));
    let top_left: Vec<String> = out.iter().take(side.min(3)).map(|v| v.to_string()).collect();
    e.info(t(lang, "Your feature map, first row", "你的特征图第一行"), format!("{} …", top_left.join(", ")));
    let right = (0..SLIDES.len()).filter(|&c| slide_ok(s, c) == (true, true)).count();
    e.check(t(lang, "Images with the right size and every cell right", "尺寸与每格都对的图"), format!("{right} / 3"), right == 3);
    let hidden = SLIDES_HIDDEN
        .iter()
        .filter(|&&(n, kernel, st, p, seed)| {
            let img = slide_hidden_img(n, seed);
            size_by(s.dials[1], n, 3, st, p) == size_by(1, n, 3, st, p) && slide_out(s.dials[2], &img, n, &kernel, st, p) == slide_out(1, &img, n, &kernel, st, p)
        })
        .count();
    e.check(t(lang, "Other images: 9 wide, stride 2, padding, negative weights (hidden)", "别的图：边长 9、步长 2、有填充、核含负数（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.solved = right == 3 && hidden == 3;
    e
}

fn slide_solve(s: &mut BenchState) {
    slide_init(s);
    for (c, k) in SLIDES.iter().enumerate() {
        s.vals[c] = size_by(1, k.side, 3, k.stride, k.pad) as f32;
    }
    s.dials = vec![s.vals[0] as i32, 1, 1];
}

static SLIDE_DIALS: [Dial; 3] = [
    Dial::num(Tr::new("Output side for this image", "这张图的输出边长"), 1, 10, 1, 1.0, 0),
    Dial::named(Tr::new("Output side in general", "一般的输出边长"), 0, &SIZE_RULES),
    Dial::named(Tr::new("Each output cell is", "每个输出格是"), 0, &CELL_RULES),
];

pub static SLIDE: Spec = Spec {
    layout: Layout::Row,
    dials: &SLIDE_DIALS,
    toggles: &[],
    fault: None,
    init: slide_init,
    targets: slide_targets,
    click: slide_click,
    eval: slide_eval,
    solve: slide_solve,
};

// ---------------------------------------------------------------- 8-4 跳得太大

/// (data seed, canvas side, top-left of the jitter box).
type Sheet = (u64, usize, (i32, i32));
const STRIDE_CASE: Sheet = (0x841, 8, (0, 0));
/// Hidden: 12×12 sheets with the digits moved, so other columns fall in the gaps.
const STRIDE_HIDDEN: [Sheet; 3] = [(0x843, 8, (0, 0)), (0x845, 12, (3, 2)), (0x847, 12, (4, 3))];
const STRIDE_K: usize = 3;
const STRIDE_CH: usize = 4;
const STRIDE_STEPS: usize = 300;
const STRIDE_TARGET: f32 = 0.8;

/// Digits jittered by up to 3 columns and 1 row inside the box, 3% of pixels flipped.
fn sheet((seed, side, (ox, oy)): Sheet, n: usize) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let c = i % DISTRICTS.len();
            let (dx, dy) = (ox + rng.below(4) as i32, oy + rng.below(2) as i32);
            let mut px = glyph(DISTRICTS[c], side, dx, dy, false);
            speckle(&mut px, &mut rng, 0.03);
            Row::new(px, one_hot(c, DISTRICTS.len()))
        })
        .collect()
}

fn stride_run(c: Sheet, stride: usize) -> (f32, ConvNet) {
    static CACHE: Cache<(Sheet, usize), (f32, ConvNet)> = Cache::new(Default::default);
    memo(&CACHE, (c, stride), || {
        let mut net = ConvNet::new(c.1, STRIDE_K, stride, STRIDE_CH, 2, DISTRICTS.len(), 7);
        train(&mut net, &sheet(c, 300), STRIDE_STEPS, 0.05);
        (net.accuracy(&sheet((c.0 + 1, c.1, c.2), 300)), net)
    })
}

/// Pixels no kernel position ever reads.
fn skipped(side: usize, stride: usize) -> Vec<bool> {
    coverage(side, STRIDE_K, stride).iter().map(|&c| c == 0).collect()
}

fn stride_passes(c: Sheet, stride: usize) -> bool {
    !skipped(c.1, stride).contains(&true) && stride_run(c, stride).0 >= STRIDE_TARGET
}

fn stride_sample() -> Vec<f32> {
    glyph(7, STRIDE_CASE.1, 2, 0, false)
}

fn stride_now(s: &BenchState) -> usize {
    s.dials[0].clamp(1, 5) as usize
}

fn stride_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    let sample = stride_sample();
    let gaps = skipped(STRIDE_CASE.1, stride_now(s));
    (0..sample.len())
        .map(|i| {
            let mark = if s.picks.contains(&i) {
                if gaps[i] { Mark::Hot } else { Mark::Done }
            } else if sample[i] > 0.0 {
                Mark::Pos
            } else {
                Mark::Neutral
            };
            Target::chip("", mark)
        })
        .collect()
}

fn stride_click(s: &mut BenchState, i: usize) {
    if s.evidence || i >= STRIDE_CASE.1 * STRIDE_CASE.1 {
        return;
    }
    s.picks = vec![i];
    if skipped(STRIDE_CASE.1, stride_now(s))[i] {
        s.evidence = true;
    } else {
        s.wrong += 1;
    }
}

fn stride_eval(s: &BenchState, lang: Lang) -> Eval {
    let stride = stride_now(s);
    let side = STRIDE_CASE.1;
    let (acc, net) = stride_run(STRIDE_CASE, stride);
    let mut e = Eval::default();
    let cover = coverage(side, STRIDE_K, stride);
    let most = cover.iter().copied().max().unwrap_or(1).max(1) as f32;
    e.images.push(image(t(lang, "kernel positions over each pixel", "每个像素被几次核位置盖到"), side, cover.iter().map(|&c| if c == 0 { -1.0 } else { c as f32 / most }).collect()));
    let map = net.feature_map(&stride_sample(), 0);
    let top = map.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    e.images.push(image(t(lang, "channel 1 on the 7", "通道 1 看这个 7"), net.map(), map.iter().map(|v| v.max(0.0) / top).collect()));
    let gaps = cover.iter().filter(|&&c| c == 0).count();
    e.info(t(lang, "Feature map / multiply-adds per letter", "特征图边长 / 每封信的乘加次数"), format!("{0}×{0} / {1}", net.map(), net.mult_adds()));
    e.check(t(lang, "Pixels no kernel ever reads", "没有核读到的像素"), format!("{gaps} / {}", side * side), gaps == 0);
    e.check(t(lang, "Test accuracy on 300 letters", "300 封信的测试准确率"), format!("{} ≥ {}", pct(acc), pct(STRIDE_TARGET)), acc >= STRIDE_TARGET);
    let hidden = STRIDE_HIDDEN.iter().filter(|&&c| stride_passes(c, stride)).count();
    e.check(t(lang, "Other sacks: 12 × 12 sheets, digits moved (hidden)", "别的邮袋：12 × 12 的信、数字挪了位置（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && gaps == 0 && acc >= STRIDE_TARGET && hidden == 3;
    e
}

fn stride_solve(s: &mut BenchState) {
    if let Some(i) = skipped(STRIDE_CASE.1, stride_now(s)).iter().position(|&g| g) {
        stride_click(s, i);
    }
    s.dials = vec![3];
}

static STRIDE_DIALS: [Dial; 1] = [Dial::num(Tr::new("Stride", "步长"), 1, 5, 4, 1.0, 0)];

pub static STRIDE: Spec = Spec {
    layout: Layout::Grid(8),
    dials: &STRIDE_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "The 3 × 3 kernel jumps 4 pixels at a time, so every fourth row and column falls between two of its steps. Strokes there never reach the network at all.",
        "3 × 3 的核一次跳 4 个像素，每隔四行四列就有一条落在两步之间。落在那里的笔画，根本到不了网络。",
    )),
    init: no_init,
    targets: stride_targets,
    click: stride_click,
    eval: stride_eval,
    solve: stride_solve,
};

// ---------------------------------------------------------------- 8-7 被裁掉的笔画

/// (data seed, largest shift, thick strokes).
type Shifts = (u64, i32, bool);
const CUT_CASE: Shifts = (0x871, 3, false);
/// Hidden: wider shifts and thicker strokes, so the margin that is enough keeps changing.
const CUT_HIDDEN: [Shifts; 3] = [(0x873, 3, false), (0x875, 4, true), (0x877, 5, false)];
const CUT_BASE: usize = 8;
const CUT_CH: usize = 6;
const CUT_STEPS: usize = 200;
const CUT_TARGET: f32 = 0.9;
/// The board shows the 8 × 8 base plus a ring of 3.
const CUT_RING: usize = 3;
const CUT_BOARD: usize = CUT_BASE + 2 * CUT_RING;
/// The sample on the board: a 7 shifted up and to the left by the largest shift.
const CUT_SAMPLE: (usize, i32, i32) = (1, -3, -3);

/// Margin for the dial choice: 0–4 rings, or as many as the largest shift.
fn cut_margin(choice: i32, shift: i32) -> usize {
    if choice >= 5 { shift.max(0) as usize } else { choice.max(0) as usize }
}

/// Glyph `DISTRICTS[c]` shifted by (dx, dy) from its home at (1, 0) on the base, drawn on a
/// canvas with `margin` empty rings around the base.
fn cut_glyph(c: usize, dx: i32, dy: i32, margin: usize, thick: bool) -> Vec<f32> {
    let m = margin as i32;
    glyph(DISTRICTS[c], CUT_BASE + 2 * margin, 1 + dx + m, dy + m, thick)
}

/// Stroke pixels that fall off the canvas, out of all stroke pixels.
fn cut_lost(c: usize, dx: i32, dy: i32, margin: usize, thick: bool) -> (usize, usize) {
    let wide = 2 * (CUT_BASE + 20);
    let all = glyph(DISTRICTS[c], wide, 1 + dx + 20, dy + 20, thick).iter().filter(|&&p| p > 0.0).count();
    let kept = cut_glyph(c, dx, dy, margin, thick).iter().filter(|&&p| p > 0.0).count();
    (all - kept, all)
}

fn cut_rows((seed, shift, thick): Shifts, margin: usize, n: usize) -> (Vec<Row>, usize) {
    let mut rng = Rng::new(seed);
    let mut lost = 0;
    let rows = (0..n)
        .map(|i| {
            let c = i % DISTRICTS.len();
            let span = 2 * shift as u64 + 1;
            let (dx, dy) = (rng.below(span) as i32 - shift, rng.below(span) as i32 - shift);
            lost += cut_lost(c, dx, dy, margin, thick).0;
            let mut px = cut_glyph(c, dx, dy, margin, thick);
            speckle(&mut px, &mut rng, 0.02);
            Row::new(px, one_hot(c, DISTRICTS.len()))
        })
        .collect();
    (rows, lost)
}

/// (test accuracy, stroke pixels lost in the test set, trained net).
fn cut_run(c: Shifts, margin: usize) -> (f32, usize, ConvNet) {
    static CACHE: Cache<(Shifts, usize), (f32, usize, ConvNet)> = Cache::new(Default::default);
    memo(&CACHE, (c, margin), || {
        let side = CUT_BASE + 2 * margin;
        let mut net = ConvNet::new(side, 3, 1, CUT_CH, 0, DISTRICTS.len(), 5);
        train(&mut net, &cut_rows(c, margin, 200).0, CUT_STEPS, 0.05);
        let (test, lost) = cut_rows((c.0 + 1, c.1, c.2), margin, 200);
        (net.accuracy(&test), lost, net)
    })
}

fn cut_passes(c: Shifts, choice: i32) -> bool {
    let (acc, lost, _) = cut_run(c, cut_margin(choice, c.1));
    lost == 0 && acc >= CUT_TARGET
}


fn cut_choice(s: &BenchState) -> i32 {
    s.dials[0].clamp(0, 5)
}

/// Board cell → (stroke of the sample, inside the canvas at the current margin).
fn cut_cells(s: &BenchState) -> Vec<(bool, bool)> {
    let (c, dx, dy) = CUT_SAMPLE;
    let ring = CUT_RING as i32;
    let strokes = glyph(DISTRICTS[c], CUT_BOARD, 1 + dx + ring, dy + ring, CUT_CASE.2);
    let m = cut_margin(cut_choice(s), CUT_CASE.1) as i32;
    let inside = |v: i32| (-m..CUT_BASE as i32 + m).contains(&(v - ring));
    (0..CUT_BOARD * CUT_BOARD).map(|i| (strokes[i] > 0.0, inside((i / CUT_BOARD) as i32) && inside((i % CUT_BOARD) as i32))).collect()
}

fn cut_targets(s: &BenchState, _: Lang) -> Vec<Target> {
    cut_cells(s)
        .into_iter()
        .enumerate()
        .map(|(i, (stroke, inside))| {
            let mark = if s.picks.contains(&i) {
                if stroke && !inside { Mark::Hot } else { Mark::Done }
            } else if stroke && inside {
                Mark::Pos
            } else {
                Mark::Neutral
            };
            Target::chip(if inside { "" } else { "·" }, mark)
        })
        .collect()
}

fn cut_click(s: &mut BenchState, i: usize) {
    if s.evidence || i >= CUT_BOARD * CUT_BOARD {
        return;
    }
    s.picks = vec![i];
    let (stroke, inside) = cut_cells(s)[i];
    if stroke && !inside {
        s.evidence = true;
    } else {
        s.wrong += 1;
    }
}

fn cut_eval(s: &BenchState, lang: Lang) -> Eval {
    let choice = cut_choice(s);
    let margin = cut_margin(choice, CUT_CASE.1);
    let side = CUT_BASE + 2 * margin;
    let (acc, lost, net) = cut_run(CUT_CASE, margin);
    let mut e = Eval::default();
    let (c, dx, dy) = CUT_SAMPLE;
    let sample = cut_glyph(c, dx, dy, margin, CUT_CASE.2);
    e.images.push(image(t(lang, "what the network gets", "网络拿到的画面"), side, sample.clone()));
    let map = net.feature_map(&sample, 0);
    let top = map.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    e.images.push(image(t(lang, "channel 1 on it", "通道 1 看它"), net.map(), map.iter().map(|v| v.max(0.0) / top).collect()));
    e.info(t(lang, "Canvas / area", "画布 / 面积"), format!("{side}×{side} / {}", side * side));
    let (gone, all) = cut_lost(c, dx, dy, margin, CUT_CASE.2);
    e.info(t(lang, "Strokes of this 7 left on the canvas", "这个 7 留在画布上的笔画"), format!("{} / {all}", all - gone));
    e.check(t(lang, "Stroke pixels pushed off the canvas, 200 test letters", "200 封测试信里被挤出画布的笔画像素"), lost.to_string(), lost == 0);
    e.check(t(lang, "Test accuracy on shifted letters", "平移过的信的测试准确率"), format!("{} ≥ {}", pct(acc), pct(CUT_TARGET)), acc >= CUT_TARGET);
    let hidden = CUT_HIDDEN.iter().filter(|&&c| cut_passes(c, choice)).count();
    e.check(t(lang, "Other sacks: shifts of ±4 and ±5, thicker strokes (hidden)", "别的邮袋：平移 ±4、±5，笔画更粗（隐藏）"), format!("{hidden} / 3"), hidden == 3);
    e.check(t(lang, "Evidence", "证据"), found(lang, s), s.evidence);
    e.solved = s.evidence && lost == 0 && acc >= CUT_TARGET && hidden == 3;
    e
}

fn cut_solve(s: &mut BenchState) {
    if let Some(i) = cut_cells(s).iter().position(|&(stroke, inside)| stroke && !inside) {
        cut_click(s, i);
    }
    s.dials = vec![5];
}

static MARGINS: [Tr; 6] = [
    Tr::new("none", "不留"),
    Tr::new("1 ring", "1 圈"),
    Tr::new("2 rings", "2 圈"),
    Tr::new("3 rings", "3 圈"),
    Tr::new("4 rings", "4 圈"),
    Tr::new("as many as the largest shift", "和最大平移量一样多"),
];
static CUT_DIALS: [Dial; 1] = [Dial::named(Tr::new("Canvas margin", "画布边距"), 0, &MARGINS)];

pub static CUT: Spec = Spec {
    layout: Layout::Grid(CUT_BOARD),
    dials: &CUT_DIALS,
    toggles: &[],
    fault: Some(Tr::new(
        "Letters slide up to 3 pixels in every direction, but the canvas is only the 8 × 8 box. Strokes that slide past its edge are cut off before the kernel ever sees them.",
        "信上的字会往各个方向滑出最多 3 个像素，画布却只有 8 × 8 那一块。滑过边的笔画，核还没看到就已经被裁掉了。",
    )),
    init: no_init,
    targets: cut_targets,
    click: cut_click,
    eval: cut_eval,
    solve: cut_solve,
};
