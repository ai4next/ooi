//! 第 4 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c04-numeric",
        Tr::new(
            "Granny Yin's replica machine can call the loss but cannot show its formula. Measure the downhill direction at all six points within 15°.",
            "银婆的复刻机能调用损失，却看不到公式。在六个点上量出下坡方向，误差都在 15° 以内。",
        ),
        Tr::new(
            "Nudge one weight by h and see how much the loss changes: that ratio is the slope.\nForward differences use f(w + h) − f(w); central differences use f(w + h) − f(w − h) and are far more accurate.\nToo large an h measures a curve as if it were straight; too small an h drowns in f32 rounding.\n\nThis is how hand-written gradients are checked to this day.",
            "把一个权重推动 h，看损失变了多少：两者之比就是坡度。\n前向差分用 f(w + h) − f(w)；中心差分用 f(w + h) − f(w − h)，准得多。\nh 太大，会把弯路当直路量；h 太小，结果淹没在 f32 的舍入误差里。\n\n直到今天，手写的梯度仍靠这个办法来核对。",
        ),
        Tr::new(
            "Click a point to measure it. Compare the solid arrow with the dashed true one at h = 10⁻⁷ and at h = 1.",
            "点一个点就会测量。分别在 h = 10⁻⁷ 和 h = 1 时，比较实线箭头和虚线的真实方向。",
        ),
        Tr::new("Central difference, h = 10⁻³, then measure all six points.", "中心差分，h 取 10⁻³，再把六个点都测一遍。"),
    ),
    x(
        "c04-stuck",
        Tr::new(
            "The two-neuron sand model stops improving long before the target. Find where it stalls, then get it down the hill.",
            "两个神经元的沙日模型，离目标还远就不再进步。找出它停住的地方，再让它下山。",
        ),
        Tr::new(
            "A flat stretch of loss is not the same as the bottom.\nHere both hidden neurons start as exact copies, get identical gradients and stay copies, so the net acts like one neuron.\nThat is a saddle: downhill exists, but not in any direction the copies can take together.\n\nRandom initialisation exists to break this symmetry; restarting from a few fresh starts is the cheapest way out.",
            "损失平了，不等于到了谷底。\n这里两个隐藏神经元一开始就一模一样，梯度相同，一直是拷贝，网络只相当于一个神经元。\n这就是鞍点：下坡的方向有，但两份拷贝一起走不过去。\n\n随机初始化就是为了打破这种对称；从几个新起点重启，是最便宜的出路。",
        ),
        Tr::new(
            "Click a hot point on the loss curve. Raising the learning rate only makes the plateau shorter, not lower.",
            "点损失曲线上一个发烫的点。加大学习率只会让平台短一点，并不会更低。",
        ),
        Tr::new("Click a flat point, then set 1 random restart.", "点一个平的点，再把随机重启设为 1 次。"),
    ),
    x(
        "c04-minibatch",
        Tr::new(
            "Two thousand sand days and only three passes' worth of sample gradients. Choose a batch size that reaches the best line anyway.",
            "两千个沙日，样本梯度只够算三遍。选一个批大小，照样走到最好的那条线。",
        ),
        Tr::new(
            "Full batch gives one exact step per pass, so the budget buys only three steps.\nA batch of 32 gives about 190 steps; each one is noisy, but on average it points the same way.\nBatch 1 is the noisiest and wanders around the bottom without settling.\n\nNearly every large model is trained on minibatches.",
            "全量批每算一遍只走一步精确的，预算只够三步。\n批大小取 32 能走约 190 步；每步都带噪声，平均方向却不变。\n批大小取 1 最吵，在谷底附近乱转，停不下来。\n\n几乎所有大模型都是用小批量训练的。",
        ),
        Tr::new(
            "On the chart both curves spend the same budget. Watch how many steps each one gets.",
            "图上两条曲线花的是同样的预算。看看各自走了多少步。",
        ),
        Tr::new("Choose batch size 32.", "批大小选 32。"),
    ),
    x(
        "c04-momentum",
        Tr::new(
            "A valley twenty times longer than it is wide. Reach the bottom within 120 steps, in every valley.",
            "一条长是宽二十倍的山谷。120 步内到谷底，每条山谷都要做到。",
        ),
        Tr::new(
            "The walls are steep and the floor is nearly flat.\nA step small enough not to bounce off the walls barely moves along the floor, so plain descent zigzags.\nMomentum keeps a running sum of past steps: the zigzag cancels out and the push along the floor builds up.\nAdam rescales each coordinate separately, which helps less once the valley is turned.\n\nPolyak proposed the heavy-ball method in 1964.",
            "谷壁陡，谷底几乎是平的。\n步子小到不在谷壁间弹来弹去，沿谷底就几乎不动，普通下降只能之字形前进。\n动量把过去的步子累加起来：之字形相互抵消，沿谷底的推力越积越大。\nAdam 按坐标轴各自缩放步长，山谷一转角度，效果就差了。\n\n1964 年，Polyak 提出了这种“重球”方法。",
        ),
        Tr::new(
            "Try plain descent with ever larger learning rates: it overshoots the walls before it gets far along the floor.",
            "用普通下降把学习率一点点加大：还没沿谷底走多远，就先冲出了谷壁。",
        ),
        Tr::new("Momentum with β = 0.95 and learning rate 0.0005.", "动量，β 取 0.95，学习率取 0.0005。"),
    ),
    x(
        "c04-forge",
        Tr::new(
            "One night on the replica machine: 300 steps and 38,400 sample gradients. Train Granny Yin's sand model so it holds next season too.",
            "复刻机一晚：300 步，38400 次样本梯度。把银婆的沙日模型训好，下一季也要站得住。",
        ),
        Tr::new(
            "Optimiser, learning rate and batch size all draw on the same budget.\nA full batch is exact but too expensive here; a tiny batch is cheap but noisy.\nNext season the columns come in new units and sand days are rarer, so a step that suits one column may be wrong for another.\n\nAdam's per-weight step sizes are one answer to changing scales.",
            "优化器、学习率和批大小，花的是同一份预算。\n全量批精确，但在这里太贵；批太小便宜，却太吵。\n下一季各列量纲变了，起沙日也更少，适合某一列的步子，换一列可能就不对了。\n\nAdam 给每个权重各自定步长，就是应对量纲变化的一种办法。",
        ),
        Tr::new(
            "Fit inside the budget first, then compare the three optimisers at the same learning rate.",
            "先把预算控制住，再在同一个学习率下比较三种优化器。",
        ),
        Tr::new("Adam, learning rate 0.03, batch size 128.", "Adam，学习率 0.03，批大小 128。"),
    ),
];
