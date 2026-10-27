//! 通用小网络：任意输入维度、任意隐藏层、可选激活 / 输出 / 损失 / 优化器。
//! 第 3–7 章的回归、分类、优化器与梯度关都跑在它上面；全部 `f32`，顺序固定，结果可复现。

use oo_base::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fx {
    Linear,
    Sigmoid,
    Tanh,
    Relu,
}

impl Fx {
    pub fn f(self, z: f32) -> f32 {
        match self {
            Fx::Linear => z,
            Fx::Sigmoid => sigmoid(z),
            Fx::Tanh => z.tanh(),
            Fx::Relu => z.max(0.0),
        }
    }

    /// Derivative from the pre-activation `z`.
    pub fn df(self, z: f32) -> f32 {
        match self {
            Fx::Linear => 1.0,
            Fx::Sigmoid => {
                let s = sigmoid(z);
                s * (1.0 - s)
            }
            Fx::Tanh => 1.0 - z.tanh().powi(2),
            Fx::Relu => {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

pub fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Out {
    Linear,
    Sigmoid,
    /// One distribution over all outputs.
    Softmax,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loss {
    /// Half squared error on the output (after the output function).
    Mse,
    Mae,
    /// Cross-entropy; pairs with a sigmoid or softmax output.
    Xent,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opt {
    Sgd,
    Momentum(f32),
    Adam,
}

#[derive(Clone, Debug)]
pub struct Row {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Sample weight in the loss.
    pub w: f32,
}

impl Row {
    pub fn new(x: Vec<f32>, y: Vec<f32>) -> Self {
        Self { x, y, w: 1.0 }
    }

    pub fn class(x: Vec<f32>, label: bool) -> Self {
        Self::new(x, vec![if label { 1.0 } else { 0.0 }])
    }

    pub fn label(&self) -> bool {
        self.y[0] > 0.5
    }
}

#[derive(Clone, Debug)]
pub struct Dense {
    pub sizes: Vec<usize>,
    /// (weights out×in, bias) per layer.
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
    pub act: Fx,
    pub out: Out,
}

/// Gradients in the same shape as `Dense::layers`.
pub type Grads = Vec<(Vec<f32>, Vec<f32>)>;

impl Dense {
    /// Weights ~ N(0, (gain / √fan_in)²); biases 0.
    pub fn new(sizes: &[usize], act: Fx, out: Out, gain: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let layers = sizes
            .windows(2)
            .map(|w| {
                let s = gain / (w[0] as f32).sqrt();
                ((0..w[0] * w[1]).map(|_| rng.normal() as f32 * s).collect(), vec![0.0; w[1]])
            })
            .collect();
        Self { sizes: sizes.to_vec(), layers, act, out }
    }

    /// Weights ~ N(0, std²) regardless of width (the naive initialisation).
    pub fn with_std(sizes: &[usize], act: Fx, out: Out, std: f32, seed: u64) -> Self {
        let mut net = Self::new(sizes, act, out, 1.0, seed);
        for (l, (w, _)) in net.layers.iter_mut().enumerate() {
            let fan = (sizes[l] as f32).sqrt();
            w.iter_mut().for_each(|v| *v *= std * fan);
        }
        net
    }

    pub fn params(&self) -> usize {
        self.layers.iter().map(|(w, b)| w.len() + b.len()).sum()
    }

    /// Pre-activations and activations; `acts[0]` is the input, the last is the output.
    pub fn forward(&self, x: &[f32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut acts = vec![x.to_vec()];
        let mut pre = Vec::with_capacity(self.layers.len());
        let last = self.layers.len() - 1;
        for (l, (w, b)) in self.layers.iter().enumerate() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let input = &acts[l];
            let z: Vec<f32> = (0..n_out).map(|o| b[o] + (0..n_in).map(|i| w[o * n_in + i] * input[i]).sum::<f32>()).collect();
            let a = if l < last {
                z.iter().map(|&v| self.act.f(v)).collect()
            } else {
                match self.out {
                    Out::Linear => z.clone(),
                    Out::Sigmoid => z.iter().map(|&v| sigmoid(v)).collect(),
                    Out::Softmax => softmax(&z),
                }
            };
            pre.push(z);
            acts.push(a);
        }
        (pre, acts)
    }

    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).1.pop().unwrap()
    }

    pub fn p(&self, x: &[f32]) -> f32 {
        self.predict(x)[0]
    }
}

pub fn softmax(z: &[f32]) -> Vec<f32> {
    let m = z.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

impl Dense {
    /// Weighted mean loss over `rows`.
    pub fn loss(&self, rows: &[Row], loss: Loss) -> f32 {
        let total: f32 = rows.iter().map(|r| r.w).sum::<f32>().max(1e-9);
        rows.iter()
            .map(|r| {
                let o = self.predict(&r.x);
                r.w * o.iter().zip(&r.y).map(|(&o, &y)| point_loss(o, y, loss, self.out)).sum::<f32>()
            })
            .sum::<f32>()
            / total
    }

    /// Share of rows whose arg-max (or > 0.5 for one output) matches.
    pub fn accuracy(&self, rows: &[Row]) -> f32 {
        if rows.is_empty() {
            return 0.0;
        }
        rows.iter().filter(|r| self.hit(r)).count() as f32 / rows.len() as f32
    }

    pub fn hit(&self, r: &Row) -> bool {
        let o = self.predict(&r.x);
        if o.len() == 1 { (o[0] > 0.5) == r.label() } else { argmax(&o) == argmax(&r.y) }
    }

    /// Back-propagated gradients of the weighted mean loss. `bug` reproduces a
    /// hand-written backprop that forgets to sum the fan-out into the first
    /// hidden layer: each unit there only hears from the first unit above it.
    pub fn grads(&self, rows: &[Row], loss: Loss, bug: bool) -> Grads {
        let mut g: Grads = self.layers.iter().map(|(w, b)| (vec![0.0; w.len()], vec![0.0; b.len()])).collect();
        let total: f32 = rows.iter().map(|r| r.w).sum::<f32>().max(1e-9);
        for r in rows {
            let (pre, acts) = self.forward(&r.x);
            let o = acts.last().unwrap();
            let mut delta: Vec<f32> = match (loss, self.out) {
                (Loss::Xent, Out::Sigmoid | Out::Softmax) => o.iter().zip(&r.y).map(|(o, y)| o - y).collect(),
                _ => (0..o.len())
                        .map(|k| {
                            let dl = match loss {
                                Loss::Mae => (o[k] - r.y[k]).signum(),
                                _ => o[k] - r.y[k],
                            };
                            let slope = match self.out {
                                Out::Sigmoid => o[k] * (1.0 - o[k]),
                                _ => 1.0,
                            };
                            dl * slope
                        })
                        .collect(),
            };
            let scale = r.w / total;
            for l in (0..self.layers.len()).rev() {
                let n_in = self.sizes[l];
                for (o, &d) in delta.iter().enumerate() {
                    for i in 0..n_in {
                        g[l].0[o * n_in + i] += scale * d * acts[l][i];
                    }
                    g[l].1[o] += scale * d;
                }
                if l > 0 {
                    let w = &self.layers[l].0;
                    let fan = if bug && l == 1 { 1 } else { delta.len() };
                    delta = (0..n_in)
                        .map(|i| (0..fan).map(|o| delta[o] * w[o * n_in + i]).sum::<f32>() * self.act.df(pre[l - 1][i]))
                        .collect();
                }
            }
        }
        g
    }

    /// Central-difference gradient of one weight (`layer`, `index` into the weights).
    pub fn numeric(&self, rows: &[Row], loss: Loss, layer: usize, index: usize, h: f32) -> f32 {
        let mut a = self.clone();
        a.layers[layer].0[index] += h;
        let mut b = self.clone();
        b.layers[layer].0[index] -= h;
        (a.loss(rows, loss) - b.loss(rows, loss)) / (2.0 * h)
    }
}

pub fn point_loss(o: f32, y: f32, loss: Loss, out: Out) -> f32 {
    match loss {
        Loss::Mse => 0.5 * (o - y).powi(2),
        Loss::Mae => (o - y).abs(),
        Loss::Xent => {
            let p = o.clamp(1e-6, 1.0 - 1e-6);
            match out {
                Out::Softmax => -y * p.ln(),
                _ => -(y * p.ln() + (1.0 - y) * (1.0 - p).ln()),
            }
        }
    }
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// L2 norm of each layer's weight gradient.
pub fn layer_norms(g: &Grads) -> Vec<f32> {
    g.iter().map(|(w, _)| w.iter().map(|v| v * v).sum::<f32>().sqrt()).collect()
}

/// Optimizer state.
pub struct Trainer {
    pub opt: Opt,
    pub lr: f32,
    m: Grads,
    v: Grads,
    t: i32,
}

impl Trainer {
    pub fn new(net: &Dense, opt: Opt, lr: f32) -> Self {
        let z: Grads = net.layers.iter().map(|(w, b)| (vec![0.0; w.len()], vec![0.0; b.len()])).collect();
        Self { opt, lr, m: z.clone(), v: z, t: 0 }
    }

    /// Applies `g` (plus `l2`·w on weights) to `net`.
    pub fn apply(&mut self, net: &mut Dense, g: &Grads, l2: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for l in 0..net.layers.len() {
            for part in 0..2 {
                let (p, gp, m, v) = if part == 0 {
                    (&mut net.layers[l].0, &g[l].0, &mut self.m[l].0, &mut self.v[l].0)
                } else {
                    (&mut net.layers[l].1, &g[l].1, &mut self.m[l].1, &mut self.v[l].1)
                };
                for j in 0..p.len() {
                    let gj = gp[j] + if part == 0 { l2 * p[j] } else { 0.0 };
                    match self.opt {
                        Opt::Sgd => p[j] -= self.lr * gj,
                        Opt::Momentum(beta) => {
                            m[j] = beta * m[j] + gj;
                            p[j] -= self.lr * m[j];
                        }
                        Opt::Adam => {
                            m[j] = b1 * m[j] + (1.0 - b1) * gj;
                            v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
                            p[j] -= self.lr * (m[j] / c1) / ((v[j] / c2).sqrt() + 1e-8);
                        }
                    }
                }
            }
        }
    }

    /// One full-batch step.
    pub fn step(&mut self, net: &mut Dense, rows: &[Row], loss: Loss) {
        let g = net.grads(rows, loss, false);
        self.apply(net, &g, 0.0);
    }
}

/// Trains `steps` full-batch steps and returns the loss before each step and after the last.
pub fn fit(net: &mut Dense, rows: &[Row], loss: Loss, opt: Opt, lr: f32, steps: usize) -> Vec<f32> {
    let mut tr = Trainer::new(net, opt, lr);
    let mut curve = Vec::with_capacity(steps + 1);
    for _ in 0..steps {
        curve.push(net.loss(rows, loss));
        tr.step(net, rows, loss);
    }
    curve.push(net.loss(rows, loss));
    curve
}

/// Per-column mean and standard deviation of the training inputs.
pub fn stats(rows: &[Row]) -> Vec<(f32, f32)> {
    let n = rows.len().max(1) as f32;
    let k = rows.first().map_or(0, |r| r.x.len());
    (0..k)
        .map(|j| {
            let m = rows.iter().map(|r| r.x[j]).sum::<f32>() / n;
            let v = rows.iter().map(|r| (r.x[j] - m).powi(2)).sum::<f32>() / n;
            (m, v.sqrt().max(1e-6))
        })
        .collect()
}

/// Standardises every set with the training set's statistics (never the test set's).
pub fn standardize(train: &mut [Row], others: &mut [&mut Vec<Row>]) {
    let st = stats(train);
    let apply = |r: &mut Row| r.x.iter_mut().zip(&st).for_each(|(v, (m, s))| *v = (*v - m) / s);
    train.iter_mut().for_each(apply);
    for set in others.iter_mut() {
        set.iter_mut().for_each(apply);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backprop_matches_numeric_and_bug_does_not() {
        let mut rng = Rng::new(5);
        let rows: Vec<Row> = (0..20).map(|_| Row::class(vec![rng.f32(), rng.f32()], rng.chance(0.5))).collect();
        let net = Dense::new(&[2, 6, 6, 1], Fx::Tanh, Out::Sigmoid, 1.2, 9);
        let good = net.grads(&rows, Loss::Xent, false);
        let bad = net.grads(&rows, Loss::Xent, true);
        let mut worst = (0.0f32, 0.0f32);
        for i in 0..12 {
            let n = net.numeric(&rows, Loss::Xent, 0, i, 1e-2);
            worst.0 = worst.0.max((good[0].0[i] - n).abs());
            worst.1 = worst.1.max((bad[0].0[i] - n).abs());
        }
        assert!(worst.0 < 1e-3, "{worst:?}");
        assert!(worst.1 > 1e-2, "{worst:?}");
    }
}
