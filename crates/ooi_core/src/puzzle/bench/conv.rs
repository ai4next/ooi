//! 小卷积网：一层 k×k 卷积（步长、通道）→ ReLU → 最大池化 → 全连接输出头。
//! 第 8–9 章的卷积关都跑在它上面；输入是边长 `side` 的方图，越界处读 0。全部 `f32`，顺序固定，结果可复现。

use oo_base::Rng;

use super::dense::{Row, sigmoid, softmax};

#[derive(Clone, Debug)]
pub struct ConvNet {
    pub side: usize,
    pub k: usize,
    pub stride: usize,
    pub ch: usize,
    /// Max-pool window over each feature map; 0 pools the whole map into one number.
    pub pool: usize,
    /// One output uses a sigmoid, more use a softmax.
    pub classes: usize,
    /// Kernels (ch × k × k), kernel biases (ch), head (classes × features), head biases (classes).
    pub w: Vec<f32>,
}

/// Everything the backward pass needs from one forward pass.
struct Pass {
    z: Vec<f32>,
    feat: Vec<f32>,
    /// Feature-map cell that won each pooled feature.
    from: Vec<usize>,
    out: Vec<f32>,
}

/// Side of the feature map when a k-wide kernel steps by `stride`; the last step may hang over
/// the far edge (it reads 0 there), so no stride up to `k` leaves a pixel out.
pub fn map_side(side: usize, k: usize, stride: usize) -> usize {
    side.saturating_sub(k).div_ceil(stride.max(1)) + 1
}

/// How many kernel positions cover each input pixel.
pub fn coverage(side: usize, k: usize, stride: usize) -> Vec<u32> {
    let mut cover = vec![0; side * side];
    let m = map_side(side, k, stride);
    for i in 0..m {
        for j in 0..m {
            for u in 0..k {
                for v in 0..k {
                    let (r, c) = (i * stride + u, j * stride + v);
                    if r < side && c < side {
                        cover[r * side + c] += 1;
                    }
                }
            }
        }
    }
    cover
}

impl ConvNet {
    pub fn new(side: usize, k: usize, stride: usize, ch: usize, pool: usize, classes: usize, seed: u64) -> Self {
        let mut net = Self { side, k, stride, ch, pool, classes, w: Vec::new() };
        let mut rng = Rng::new(seed);
        let (ks, hs) = (1.0 / k as f32, 1.0 / (net.features() as f32).sqrt());
        net.w = vec![0.0; net.params()];
        for j in 0..ch * k * k {
            net.w[j] = rng.normal() as f32 * ks;
        }
        let head = net.head_at();
        for j in 0..classes * net.features() {
            net.w[head + j] = rng.normal() as f32 * hs;
        }
        net
    }

    pub fn map(&self) -> usize {
        map_side(self.side, self.k, self.stride)
    }

    fn pooled(&self) -> usize {
        if self.pool == 0 { 1 } else { self.map().div_ceil(self.pool) }
    }

    pub fn features(&self) -> usize {
        self.ch * self.pooled() * self.pooled()
    }

    fn head_at(&self) -> usize {
        self.ch * self.k * self.k + self.ch
    }

    pub fn params(&self) -> usize {
        self.head_at() + self.classes * (self.features() + 1)
    }

    /// Multiply-adds of the convolution for one image.
    pub fn mult_adds(&self) -> usize {
        self.ch * self.map() * self.map() * self.k * self.k
    }

    fn px(&self, x: &[f32], r: usize, c: usize) -> f32 {
        if r < self.side && c < self.side { x[r * self.side + c] } else { 0.0 }
    }

    /// Pre-activation feature map of channel `c`, `map × map`.
    pub fn feature_map(&self, x: &[f32], c: usize) -> Vec<f32> {
        let (k, m) = (self.k, self.map());
        let kern = &self.w[c * k * k..(c + 1) * k * k];
        let bias = self.w[self.ch * k * k + c];
        let mut z = Vec::with_capacity(m * m);
        for i in 0..m {
            for j in 0..m {
                let mut s = bias;
                for u in 0..k {
                    for v in 0..k {
                        s += kern[u * k + v] * self.px(x, i * self.stride + u, j * self.stride + v);
                    }
                }
                z.push(s);
            }
        }
        z
    }

    fn forward(&self, x: &[f32]) -> Pass {
        let (m, p) = (self.map(), self.pooled());
        let win = if self.pool == 0 { m } else { self.pool };
        let mut z = Vec::with_capacity(self.ch * m * m);
        for c in 0..self.ch {
            z.extend(self.feature_map(x, c));
        }
        let (mut feat, mut from) = (Vec::with_capacity(self.features()), Vec::with_capacity(self.features()));
        for c in 0..self.ch {
            for pi in 0..p {
                for pj in 0..p {
                    let mut best = (0.0f32, c * m * m + pi * win * m + pj * win);
                    for i in pi * win..((pi + 1) * win).min(m) {
                        for j in pj * win..((pj + 1) * win).min(m) {
                            let at = c * m * m + i * m + j;
                            if z[at].max(0.0) > best.0 {
                                best = (z[at], at);
                            }
                        }
                    }
                    feat.push(best.0);
                    from.push(best.1);
                }
            }
        }
        let (f, head) = (self.features(), self.head_at());
        let bias = head + self.classes * f;
        let logits: Vec<f32> = (0..self.classes)
            .map(|o| self.w[bias + o] + (0..f).map(|j| self.w[head + o * f + j] * feat[j]).sum::<f32>())
            .collect();
        let out = if self.classes == 1 { vec![sigmoid(logits[0])] } else { softmax(&logits) };
        Pass { z, feat, from, out }
    }

    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).out
    }

    pub fn hit(&self, r: &Row) -> bool {
        let o = self.predict(&r.x);
        if o.len() == 1 { (o[0] > 0.5) == r.label() } else { super::dense::argmax(&o) == super::dense::argmax(&r.y) }
    }

    pub fn accuracy(&self, rows: &[Row]) -> f32 {
        rows.iter().filter(|r| self.hit(r)).count() as f32 / rows.len().max(1) as f32
    }

    /// Mean cross-entropy gradient over `rows`.
    fn grads(&self, rows: &[Row]) -> Vec<f32> {
        let mut g = vec![0.0; self.w.len()];
        let (k, m, f, head) = (self.k, self.map(), self.features(), self.head_at());
        let bias = head + self.classes * f;
        let scale = 1.0 / rows.len().max(1) as f32;
        for r in rows {
            let pass = self.forward(&r.x);
            let d: Vec<f32> = pass.out.iter().zip(&r.y).map(|(o, y)| (o - y) * scale).collect();
            let mut dfeat = vec![0.0; f];
            for (o, &dout) in d.iter().enumerate() {
                g[bias + o] += dout;
                for j in 0..f {
                    g[head + o * f + j] += dout * pass.feat[j];
                    dfeat[j] += dout * self.w[head + o * f + j];
                }
            }
            for (j, &df) in dfeat.iter().enumerate() {
                let at = pass.from[j];
                if df == 0.0 || pass.z[at] <= 0.0 {
                    continue;
                }
                let (c, cell) = (at / (m * m), at % (m * m));
                let (i, jj) = (cell / m, cell % m);
                g[self.ch * k * k + c] += df;
                for u in 0..k {
                    for v in 0..k {
                        g[c * k * k + u * k + v] += df * self.px(&r.x, i * self.stride + u, jj * self.stride + v);
                    }
                }
            }
        }
        g
    }
}

/// Full-batch Adam on cross-entropy.
pub fn train(net: &mut ConvNet, rows: &[Row], steps: usize, lr: f32) {
    let (mut m, mut v) = (vec![0.0f32; net.w.len()], vec![0.0f32; net.w.len()]);
    let (b1, b2) = (0.9f32, 0.999f32);
    for t in 1..=steps as i32 {
        let g = net.grads(rows);
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for j in 0..net.w.len() {
            m[j] = b1 * m[j] + (1.0 - b1) * g[j];
            v[j] = b2 * v[j] + (1.0 - b2) * g[j] * g[j];
            net.w[j] -= lr * (m[j] / c1) / ((v[j] / c2).sqrt() + 1e-8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backprop_matches_central_differences() {
        let mut rng = Rng::new(3);
        let rows: Vec<Row> = (0..6)
            .map(|i| Row::new((0..36).map(|_| rng.range(-1.0, 1.0) as f32).collect(), (0..3).map(|c| f32::from(c == i % 3)).collect()))
            .collect();
        let net = ConvNet::new(6, 3, 2, 2, 2, 3, 9);
        let g = net.grads(&rows);
        let loss = |n: &ConvNet| -rows.iter().map(|r| n.predict(&r.x).iter().zip(&r.y).map(|(o, y)| y * o.ln()).sum::<f32>()).sum::<f32>() / rows.len() as f32;
        for j in (0..net.w.len()).step_by(5) {
            let (mut a, mut b) = (net.clone(), net.clone());
            a.w[j] += 1e-2;
            b.w[j] -= 1e-2;
            let num = (loss(&a) - loss(&b)) / 2e-2;
            assert!((num - g[j]).abs() <= 0.02 + 0.1 * num.abs(), "param {j}: {num} vs {}", g[j]);
        }
    }

    #[test]
    fn a_stride_wider_than_the_kernel_skips_pixels() {
        assert!(coverage(8, 3, 3).iter().all(|&c| c > 0));
        assert_eq!(coverage(8, 3, 4).iter().filter(|&&c| c == 0).count(), 8 * 8 - 6 * 6);
    }
}

