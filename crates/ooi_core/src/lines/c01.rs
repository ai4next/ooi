//! 第 1 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c01-soft",
        Tr::new(
            "Turn the switch into a dial: sure on clear days (≥ 0.95), unsure on grey days (0.15–0.85).",
            "把开关变成刻度：清晰日要有把握（≥ 0.95），灰日要承认拿不准（0.15–0.85）。",
        ),
        Tr::new(
            "A step function only says yes or no.\nThe sigmoid σ(w·(x − θ)) says how sure: θ moves the middle, w sets how fast it climbs.\n\nLogistic regression has used this curve since the 1940s; it is what lets a neuron report confidence instead of a verdict.",
            "阶跃函数只会说是或不是。\nsigmoid σ(w·(x − θ)) 说的是有多确定：θ 挪中点，w 定爬坡有多快。\n\n逻辑回归从 1940 年代就用这条曲线；有了它，神经元报的是置信度，不只是结论。",
        ),
        Tr::new(
            "Put the middle of the curve where the grey days are, then make it just steep enough for the clear days.",
            "先把曲线的中点放到灰日那一段，再把坡调到刚好让清晰日有把握。",
        ),
        Tr::new("θ = 4.5, then w around 2.5 (anything from 2 to 3.4 works).", "θ 取 4.5，w 取 2.5 左右（2 到 3.4 之间都行）。"),
    ),
    x(
        "c01-origin",
        Tr::new(
            "A-Li's line keeps getting the days near the middle wrong, however long it trains. Find one, then fix the neuron.",
            "阿砾的线不管训练多久，总把中间那一带的日子判错。先指出一个，再修神经元。",
        ),
        Tr::new(
            "w·x = 0 always contains the point x = 0.\nWithout a bias the boundary can turn but never slide, so a gap that does not pass through the origin is out of reach.\n\nThe bias is the threshold written as a weight on a constant input of 1; Rosenblatt's perceptron had one in 1958.",
            "w·x = 0 永远经过 x = 0 这一点。\n没有偏置，边界只能转、不能平移，不过原点的空隙它永远够不着。\n\n偏置就是阈值，写成常数输入 1 上的一个权重；1958 年 Rosenblatt 的感知机就有它。",
        ),
        Tr::new(
            "Look at which days are wrong: they crowd near the centre of the plot, where the line is pinned.",
            "看看错的是哪些日子：它们挤在图中央，线被钉住的地方。",
        ),
        Tr::new(
            "Click a hot point near the centre, switch on the trainable bias, then raise the training steps to 800.",
            "点中央附近一个发烫的点，打开“偏置可训练”，再把训练步数加到 800。",
        ),
    ),
];
