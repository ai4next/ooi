//! 第 5 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c05-chain",
        Tr::new(
            "Granny Yin's sandstorm caller is a chain of small steps. Work out how much the loss moves when the first weight moves, for all four chains.",
            "银婆的沙暴号是一串小步骤连成的链。算出第一个权重动一下、损失跟着动多少，四条链都要算。",
        ),
        Tr::new(
            "Each link has its own local slope: dz/dw is x, da/dz is the activation's slope, dL/da is a − y.\nA small change passes through every link in turn and gets scaled by each one.\nSo the slopes multiply: dL/dw = dz/dw · da/dz · dL/da. This is the chain rule.\n\nBackpropagation is the chain rule applied to every weight at once, from the loss backwards.",
            "每一环都有自己的局部斜率：dz/dw 是 x，da/dz 是激活函数的斜率，dL/da 是 a − y。\n一个小变化依次穿过每一环，每过一环就被缩放一次。\n所以斜率相乘：dL/dw = dz/dw · da/dz · dL/da。这就是链式法则。\n\n反向传播就是从损失往回，把链式法则一次用到所有权重上。",
        ),
        Tr::new(
            "Read z and a from the forward pass. tanh's slope is 1 − a², sigmoid's is a(1 − a), ReLU's is 1 or 0.",
            "从前向数值里读出 z 和 a。tanh 的斜率是 1 − a²，sigmoid 的是 a(1 − a)，ReLU 的是 1 或 0。",
        ),
        Tr::new(
            "Set the three local slopes of every chain and choose \"multiply the links\".",
            "给每条链填好三个局部斜率，再选“各环相乘”。",
        ),
    ),
    x(
        "c05-fan",
        Tr::new(
            "Some hidden units feed several units above them. Work out each unit's total dL/dh, and the rule that holds for any unit.",
            "有的隐藏单元同时连着上面好几个单元。算出每个单元的总 dL/dh，再选一条对任何单元都成立的规则。",
        ),
        Tr::new(
            "When h feeds three units, a small change in h reaches the loss along three paths at once.\nEach path brings back its own share, and the shares add up.\nBranches can cancel: +0.7 and −0.7 leave h with no gradient at all.\n\nIn backprop code this is the sum over the units above, and it is the line most often forgotten.",
            "h 连着三个单元时，h 的一点变化会同时沿三条路传到损失。\n每条路带回自己那一份，几份加在一起。\n支路也会相互抵消：+0.7 和 −0.7 让 h 完全没有梯度。\n\n在反向传播代码里，这就是对上面各单元的求和，也是最常被漏掉的一行。",
        ),
        Tr::new(
            "Look for a hidden unit where the largest branch and the sum give different answers.",
            "想想有没有哪个单元，取最大支路和直接相加给的答案不一样。",
        ),
        Tr::new("Add the branches of each unit, and choose \"add the branches\".", "把每个单元的支路加起来，再选“各支路相加”。"),
    ),
    x(
        "c05-gradcheck",
        Tr::new(
            "Granny Yin wrote her own backprop. It trains, but the books do not balance. Find a weight whose gradient disagrees with the numeric one, then fix the code.",
            "银婆自己写了反向传播。能训练，账却对不上。找出一个梯度和数值梯度对不上的权重，再修好代码。",
        ),
        Tr::new(
            "A gradient check compares backprop with a central difference, weight by weight.\nIf the two agree within a few percent everywhere, the backprop is right; one cell far off means a bug.\nA buggy gradient often still lowers the loss, so a falling curve proves nothing.\n\nCheck on a small net and a few rows before trusting the code on a big one.",
            "梯度对账就是把反向传播和中心差分逐个权重比一比。\n处处只差几个百分点，反向传播就是对的；有一格差得远，就有错。\n错的梯度往往也能让损失下降，所以曲线在降说明不了什么。\n\n先在小网络、几行数据上对完账，再拿代码去训大网络。",
        ),
        Tr::new(
            "The hot cells sit in the first layer. Patching only that layer may not hold for a deeper net.",
            "发烫的格子都在第一层。只补这一层，换个更深的网络未必还对。",
        ),
        Tr::new(
            "Click a hot cell, then choose \"sum every fan-out\" with learning rate 0.03.",
            "点一个发烫的格子，再选“每处扇出都求和”，学习率取 0.03。",
        ),
    ),
    x(
        "c05-act",
        Tr::new(
            "Six layers of eight units must untangle two sand spirals in 150 steps. Choose the switch between layers.",
            "六层、每层八个单元，要在 150 步内分开两条沙旋。选层与层之间的开关。",
        ),
        Tr::new(
            "Without an activation, stacked layers collapse into one straight cut.\nSigmoid's slope is at most 0.25, so six layers of it can shrink the gradient by a thousand times before it reaches the first layer.\ntanh's slope reaches 1 and ReLU's is exactly 1 wherever it is on, so the signal survives the trip.\n\nThis is why deep nets moved from sigmoid to ReLU around 2010.",
            "没有激活函数，叠多少层都只是一刀直线。\nsigmoid 的斜率最多 0.25，六层叠下来，梯度传到第一层时可能缩了上千倍。\ntanh 的斜率能到 1，ReLU 开着时斜率正好是 1，信号一路传下去不怎么缩。\n\n2010 年前后，深网络就是这样从 sigmoid 换到了 ReLU。",
        ),
        Tr::new(
            "Compare the first and last bars of the gradient view for each switch. Hidden tasks are deeper and have larger inputs.",
            "换着开关，比一比梯度视图里第一根和最后一根条。隐藏任务更深，输入也更大。",
        ),
        Tr::new("Choose ReLU with learning rate 0.01.", "选 ReLU，学习率取 0.01。"),
    ),
    x(
        "c05-explode",
        Tr::new(
            "Granny Yin's ten-layer dune model turns into NaN at once. Find the layer where the gradient first blows up, then fix the start.",
            "银婆的十层沙丘模型一开训就变成 NaN。找出梯度最先爆掉的那一层，再修好起点。",
        ),
        Tr::new(
            "Going backwards, each layer multiplies the signal by its weights and its activation's slope.\nIf that factor is 5, ten layers make it about ten million; if it is 0.5, the signal fades away.\nScaling each weight by 1/√n keeps the factor near 1; ReLU switches off half its units, so it needs √2/√n.\n\nThese are the Xavier (2010) and He (2015) initialisations.",
            "往回走时，每一层都把信号乘上它的权重和激活斜率。\n这个倍数是 5，十层下来就是一千万左右；是 0.5，信号就渐渐没了。\n把每个权重按 1/√n 缩放，倍数就接近 1；ReLU 关掉一半单元，所以要用 √2/√n。\n\n这就是 Xavier（2010）和 He（2015）初始化。",
        ),
        Tr::new(
            "Count back from the output until a layer passes ×1000. A smaller learning rate does not stop the overflow.",
            "从输出往回数，直到某一层超过 ×1000。学习率调小也挡不住溢出。",
        ),
        Tr::new(
            "Click L6, then choose \"scaled by width (√2/√n)\" with learning rate 0.03.",
            "点 L6，再选“按层宽缩放（√2/√n）”，学习率取 0.03。",
        ),
    ),
];
