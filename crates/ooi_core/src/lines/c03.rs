//! 第 3 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c03-mse",
        Tr::new(
            "Uncle Ju wants to know how much water a trip needs. Lay a line through twenty trips so the squares are as small as they can be.",
            "橘爷想知道一趟要带多少水。给二十趟记录拉一条线，让误差方块尽量小。",
        ),
        Tr::new(
            "Each square's side is one trip's error, and its area is that error squared.\nThe mean of those areas is the mean squared error (MSE).\nAn error of 4 costs 16 and an error of 2 costs 4, so the biggest misses matter most.\n\nGauss and Legendre both used this rule around 1800 to fit orbits.",
            "每个方块的边长是一趟的误差，面积是误差的平方。\n这些面积的平均就是均方误差（MSE）。\n误差 4 算 16，误差 2 算 4，所以差得最远的那几趟最要紧。\n\n1800 年前后，高斯和勒让德都用这个规则拟合星体轨道。",
        ),
        Tr::new(
            "Shrink the hot square first, then nudge slope and intercept in turn while the error keeps dropping.",
            "先把发烫的那个方块缩小，再轮流微调斜率和截距，只要误差还在降就继续。",
        ),
        Tr::new("Slope about 0.68, intercept about 0.12.", "斜率约 0.68，截距约 0.12。"),
    ),
    x(
        "c03-lsq",
        Tr::new(
            "Five of these ten points lie exactly on one line. Find the line with the smallest sum of squared residuals.",
            "这十个点里有五个恰好在一条直线上。找出残差平方和最小的那条线。",
        ),
        Tr::new(
            "The line through the most points is not the best fit: the points it misses pay squared errors.\nThe error bowl shows the sum of squares for every slope and intercept, and the best line sits at its lowest point.\nSweep one dial to the bottom, then the other, and repeat; this is coordinate descent.\n\nFor a line the bottom can also be solved exactly; that formula is ordinary least squares.",
            "穿过点最多的线并不是拟合最好的线：没穿过的点都要交平方误差。\n误差碗画出每个斜率和截距对应的平方和，最好的线在碗底。\n先把一个旋钮扫到最低，再扫另一个，反复几次，这叫坐标下降。\n\n对直线来说碗底也能直接解出来，那个公式就是普通最小二乘。",
        ),
        Tr::new(
            "The line through five points is not the answer. Watch the bowl, not the count of points passed.",
            "穿过五个点的那条线不是答案。盯着误差碗，别盯着穿过了几个点。",
        ),
        Tr::new("Slope about 0.43, intercept about 0.30.", "斜率约 0.43，截距约 0.30。"),
    ),
    x(
        "c03-mae",
        Tr::new(
            "Three sandstorm detours used two and a half times the usual water. Keep them from raising the forecast for ordinary days.",
            "三次沙暴绕路用掉了平时两倍半的水。别让它们把平日的预估抬高。",
        ),
        Tr::new(
            "Squared error pays a miss of 10 a hundred times more than a miss of 1, so a few extreme days pull the whole line.\nAbsolute error (MAE) pays only ten times more, and its best line follows the middle of the data, like a median.\n\nWhich loss is right depends on whether the extreme days are the ones you need to predict.",
            "平方误差里差 10 比差 1 贵一百倍，几天极端日就能把整条线拽走。\n绝对误差（MAE）只贵十倍，它的最优线跟着数据的中间走，像中位数。\n\n该用哪种损失，要看那些极端日是不是你需要预测的。",
        ),
        Tr::new(
            "Compare the dashed squared-error line with the detours. Case B has no detours, so both losses do well there.",
            "把虚线（平方误差的线）和绕路日对照着看。案例 B 没有绕路日，两种损失在那里都不错。",
        ),
        Tr::new("Choose absolute error (MAE).", "选绝对误差（MAE）。"),
    ),
    x(
        "c03-bad-day",
        Tr::new(
            "Since day 23 the forecast has been too high every day. Find the day that bent it, then fix the fit.",
            "从第 23 日起，预估天天偏高。找出把它拽弯的那一日，再修好拟合。",
        ),
        Tr::new(
            "On day 23 a lost caravan was resupplied, and the log shows the water for both.\nUnder squared error that one day weighs more than all the others, and a big network simply bends to meet it.\nA point's influence is how far the fit moves when the point is left out.\n\nLeave it out, lower its weight, or switch to a loss that pays less for big misses.",
            "第 23 日给一支走失的驼队补了给，记录里是两队的水。\n在平方误差下，这一天比其余所有日子都重，大网络干脆弯过去贴着它。\n一个点的影响力，就是去掉它以后拟合挪了多远。\n\n可以把它剔除、调低它的权重，或换一种对大误差罚得轻的损失。",
        ),
        Tr::new(
            "Look for the point the curve bulges towards. A bigger model only bends closer to it.",
            "找曲线朝哪个点鼓起来。模型越大，只会贴得越紧。",
        ),
        Tr::new("Click day 23, then choose absolute error.", "点第 23 日，再选绝对误差。"),
    ),
    x(
        "c03-logloss",
        Tr::new(
            "Three of these sixty days were written down wrong. Set the neuron so its test cross-entropy stays low anyway.",
            "这六十天里有三天记错了。调好神经元，让测试交叉熵依然够低。",
        ),
        Tr::new(
            "Cross-entropy charges −ln p, where p is the confidence given to the true answer.\nWrong at 0.6 costs about 0.9; wrong at 0.99 costs about 4.6, five times more.\nA very steep neuron is sure of everything, so each mislabelled day costs it dearly.\n\nThis loss rewards a model that says how sure it really is.",
            "交叉熵收的是 −ln p，p 是给正确答案的置信度。\n以 0.6 判错约罚 0.9；以 0.99 判错约罚 4.6，是五倍多。\n坡太陡的神经元对什么都很确定，每个记错的日子都让它付出大代价。\n\n这个损失奖励的是如实报出把握有多大的模型。",
        ),
        Tr::new(
            "Watch the share of loss carried by the three mislabelled days as you lower the steepness.",
            "降低陡度时，盯着三个错标日占的损失比例。",
        ),
        Tr::new("θ = 5.0 and w = 1.5.", "θ 取 5.0，w 取 1.5。"),
    ),
    x(
        "c03-softmax",
        Tr::new(
            "Every caravan takes exactly one of three routes. Make the model's three answers add up to one.",
            "每支驼队只走三条路线中的一条。让模型的三个答案加起来等于 1。",
        ),
        Tr::new(
            "Three separate sigmoids each answer yes or no on their own, so two routes can both be \"likely\".\nSoftmax turns the three scores into e^z / Σe^z, which is always positive and always sums to 1.\nFor scores (2, 1, 0) the top route gets about 0.67.\n\nEvery classifier with more than two classes ends this way.",
            "三个独立的 sigmoid 各答各的是与否，两条路线可能同时“很可能”。\nsoftmax 把三个分数变成 e^z / Σe^z，永远为正，加起来永远是 1。\n分数为 (2, 1, 0) 时，最高那条路线约得 0.67。\n\n类别多于两个的分类器，最后一层都这样收尾。",
        ),
        Tr::new(
            "Accuracy is already high with sigmoids. Look at the readout for the sum of probabilities.",
            "用 sigmoid 时准确率已经很高。看看概率之和那一栏。",
        ),
        Tr::new("Choose one softmax with 0 hidden units.", "选一个 softmax，隐藏单元取 0。"),
    ),
    x(
        "c03-flat",
        Tr::new(
            "The neuron starts out confidently wrong and barely learns in 300 steps. Find where the loss stalls, then fix the training.",
            "神经元一开始就错得很有把握，300 步里几乎没学到东西。找出损失停住的地方，再修训练。",
        ),
        Tr::new(
            "With squared error on a sigmoid, the gradient carries a factor σ(z)(1 − σ(z)).\nWhen the neuron is sure and wrong, z is large and that factor is nearly 0, so the worst mistakes teach the least.\nCross-entropy cancels the factor: its gradient is simply p − y.\n\nThat is why sigmoid and softmax outputs are trained with cross-entropy.",
            "平方误差配 sigmoid 时，梯度里带着因子 σ(z)(1 − σ(z))。\n神经元很确定又错了时，z 很大，这个因子接近 0，错得越离谱学得越少。\n交叉熵把这个因子消掉了：它的梯度就是 p − y。\n\n所以 sigmoid 和 softmax 输出都配交叉熵来训练。",
        ),
        Tr::new(
            "Click a point on the loss curve where it is still high and flat. A ten times larger learning rate does not escape it.",
            "在损失曲线上点一个还很高又很平的点。学习率乘十也逃不出去。",
        ),
        Tr::new("Click an early flat point, then choose cross-entropy.", "点前面一个平的点，再选交叉熵。"),
    ),
    x(
        "c03-forge",
        Tr::new(
            "Forecast water for Uncle Ju's trips. Ordinary days within 10%, and short on water no more than one day in ten.",
            "给橘爷的驼队预估用水。平日误差不超过 10%，缺水的日子不超过十分之一。",
        ),
        Tr::new(
            "Water depends on people times days, plus heat and camels, and storm days use far more.\nRobust losses, leaving storms out, a product column and a small hidden layer each fix part of it.\nA safety margin trades a little accuracy for fewer short days.\n\nNext season is three degrees warmer, so the forecast has to hold there too.",
            "用水量取决于人数乘天数，再加上气温和骆驼，沙暴日用得多得多。\n稳健的损失、剔除沙暴日、乘积列和一个小隐藏层，各解决一部分问题。\n安全余量用一点准确度换更少的缺水日。\n\n下一季热三度，预估在那里也得站得住。",
        ),
        Tr::new(
            "First get the ordinary-day error down, then raise the margin until the short days fall under 10%.",
            "先把平日误差压下来，再加安全余量，直到缺水日少于 10%。",
        ),
        Tr::new(
            "Leave storm days out, use 4 hidden units and an 8% margin.",
            "训练时剔除沙暴日，隐藏单元取 4，安全余量 8%。",
        ),
    ),
];
