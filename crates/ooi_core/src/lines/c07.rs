//! 第 7 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c07-roles",
        Tr::new(
            "Mint must choose how many neighbours to consult out of twenty settings, using 160 records. Split them into three baskets so the choice holds for new patients.",
            "薄荷要用 160 份记录，从二十组设置里选出参考几个邻居。把记录分进三只篮子，让这个选择对新病人也成立。",
        ),
        Tr::new(
            "Training records are what the model learns from, so its score there is always flattering.\nValidation records pick among settings; trying many settings on them flatters a little too.\nTest records are looked at once, after everything is chosen, to say how good the choice really is.\n\nPicking by the test basket turns it into a second validation set, and then nothing is left to tell the truth.",
            "训练记录是模型学的东西，在上面的分数总是好看。\n验证记录用来在设置之间挑；在上面试得多了，也会好看一点。\n测试记录在一切都选定之后只看一次，说出这个选择到底有多好。\n\n拿测试篮子来挑，它就成了第二个验证集，再没有谁能说真话。",
        ),
        Tr::new(
            "Watch the dashed new-patient curve. The basket you pick with should rise and fall with it.",
            "看虚线的新病人曲线。用来挑的那只篮子，应该跟它一起起落。",
        ),
        Tr::new("Pick the setting by validation, with 40 validation records.", "按验证集挑设置，验证记录取 40。"),
    ),
    x(
        "c07-kfold",
        Tr::new(
            "Mint has forty records and two models. Model B really is better, by a few points. Choose a validation plan that says so every time, however the records are shuffled.",
            "薄荷只有四十份记录和两个模型。模型乙确实更好，好几个百分点。选一种验证方式，不管记录怎么打乱，每次都这么说。",
        ),
        Tr::new(
            "With one 75 / 25 split, ten records decide the verdict, and a different ten could reverse it.\nK-fold validation lets every record take one turn in validation and averages the folds.\nReshuffling and repeating averages away which records happened to share a fold.\n\nEach extra fold or repeat costs another training run, so small data is where it pays.",
            "一次 75 / 25 划分，只有十份记录在下结论，换十份就可能翻过来。\nK 折验证让每份记录轮流进一次验证集，再把各折平均。\n重新打乱再重复一遍，就把“哪几份恰好分在一折”的运气也平均掉了。\n\n每多一折、多重复一次就多训练一遍，所以数据少的时候才最划算。",
        ),
        Tr::new(
            "Watch the wobble readout. More folds alone still leave it high; repeating is what brings it down.",
            "盯着晃动读数。只加折数，它还是偏高；靠重复才压得下来。",
        ),
        Tr::new("Use 5 folds and reshuffle 3 times.", "用 5 折，重新打乱 3 次。"),
    ),
    x(
        "c07-time",
        Tr::new(
            "Mint's return-visit rule slowly shifts over the year. Estimate next month's accuracy from this year's 300 days of records, within 5 points.",
            "薄荷诊所的回访规律一年里慢慢在变。用今年 300 天的记录估出下个月的准确率，误差不超过 5 个百分点。",
        ),
        Tr::new(
            "A random shuffle puts June records in validation and their July neighbours in training.\nThe model then answers questions about a time it has already seen, so the estimate is too kind.\nSplitting by date makes validation look like the future: everything after the cut is new.\n\nAny data that drifts over time, from prices to weather, has to be split this way.",
            "随机打乱会把六月的记录放进验证集，七月的邻居放进训练集。\n模型回答的是它已经见过的那段时间，估计自然偏高。\n按日期切分，验证集才像未来：切点之后的全是新的。\n\n凡是随时间漂移的数据，从价格到天气，都得这样分。",
        ),
        Tr::new(
            "Compare the dashed estimate with the last block of the chart. The model never gets to see next month.",
            "把虚线估计和图上最后一格比一比。模型永远看不到下个月。",
        ),
        Tr::new("Split by date and train on the first 75%.", "按日期先后划分，用前 75% 训练。"),
    ),
    x(
        "c07-acc",
        Tr::new(
            "Only 2 in 100 screened patients need a return visit. Train a model that calls back at least nine in ten of them, without calling people at random.",
            "筛查的病人里，一百个只有两个需要回访。训练一个模型，把这些人至少叫回十之八九，又不是随便乱叫。",
        ),
        Tr::new(
            "Saying \"no visit\" to everyone is 98% accurate and helps no one.\nWhen one class is rare, the loss barely notices it, so the model learns to ignore it.\nWeighting each rare record by 1 / its share makes both classes count equally in the loss.\n\nRecall asks how many in need were found; precision asks how many called really needed it.",
            "对谁都说“无需回访”，准确率 98%，却谁也帮不上。\n一类很少见时，损失几乎感觉不到它，模型就学会了无视它。\n给每条少见的记录乘上 1 / 它的占比，两类在损失里就一样重了。\n\n召回问的是需要的人找到了几个；精确率问的是叫来的人里有几个真需要。",
        ),
        Tr::new(
            "Hidden clinics have 1% and 5% in need. A weight that suits 2% will be too strong or too weak there.",
            "隐藏的诊所有 1% 和 5% 需要回访。适合 2% 的权重，到那里不是太重就是太轻。",
        ),
        Tr::new("Choose \"1 / share in need\".", "选“1 / 需要回访的比例”。"),
    ),
    x(
        "c07-gate",
        Tr::new(
            "Missing a patient who needs a visit costs ten times as much as an unneeded call. Set the threshold with the lowest total cost, and a rule that carries it to other clinics.",
            "漏掉一位需要回访的病人，代价是多叫一位的十倍。把门槛放在总代价最低的地方，再定一条规则带到别的诊所。",
        ),
        Tr::new(
            "The model gives each patient a score; the threshold decides who gets called.\nLowering it raises recall and lowers precision. Neither is wrong; the costs decide.\nIf the scores are honest probabilities, call when p × miss cost > (1 − p) × call cost, that is, when p > 1 / (1 + miss ÷ call).\n\nWhen the scores are not calibrated, sweep the threshold on validation records instead.",
            "模型给每位病人一个分数，门槛决定叫谁。\n门槛放低，召回升、精确率降。两者都没错，看代价定。\n如果分数是可信的概率，p × 漏掉代价 > (1 − p) × 多叫代价 时就该叫，也就是 p > 1 / (1 + 漏掉 ÷ 多叫)。\n\n分数不可信时，就在验证记录上把门槛扫一遍。",
        ),
        Tr::new(
            "Follow the dashed cost curve to its lowest point. The default 0.5 is far from it. One clinic pays 20 : 1, another 5 : 1.",
            "顺着虚线代价曲线找最低点，默认的 0.5 离它很远。有家诊所是 20 : 1，另一家是 5 : 1。",
        ),
        Tr::new(
            "Set the threshold to 0.08, and let other clinics use 1 ÷ (1 + miss cost ÷ call cost).",
            "门槛取 0.08，别的诊所用 1 ÷ (1 + 漏掉代价 ÷ 多叫代价)。",
        ),
    ),
    x(
        "c07-luck",
        Tr::new(
            "Mint compared five pairs of models on 50 test patients and crowned a winner every time. Find a pair the test cannot really tell apart, then fix the rule.",
            "薄荷在 50 位测试病人上比了五对模型，每对都判出了胜负。找出一对测试其实分不出高下的模型，再修好判定规则。",
        ),
        Tr::new(
            "A score on 50 patients is itself a guess; another 50 would give a different one.\nResampling the test patients with replacement shows how far the gap could wander.\nIf the 95% interval of B − A crosses zero, the honest verdict is \"can't tell\".\n\nA fixed margin like 5 points is too strict on big test sets and too loose on small ones.",
            "50 位病人上的分数本身就是一次估计，换 50 位就会变。\n对测试病人有放回地重采样，就能看出差距能晃多远。\n如果 乙 − 甲 的 95% 区间跨过 0，诚实的结论就是“分不出”。\n\n写死 5 个百分点之类的门槛，测试集大时太严，小时又太松。",
        ),
        Tr::new(
            "Look for a pair whose interval crosses the dashed zero line. Hidden test sets have 200 patients.",
            "找一对区间跨过虚线零线的模型。隐藏测试集有 200 位病人。",
        ),
        Tr::new(
            "Click pair 2, then call a winner only when the resampling intervals say so.",
            "点第 2 对，再改成只在重采样区间不跨 0 时判胜负。",
        ),
    ),
];
