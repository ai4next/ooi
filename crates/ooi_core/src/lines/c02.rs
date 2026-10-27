//! 第 2 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c02-missing",
        Tr::new(
            "A-Li's old log has holes in the sand column, and the heavy days are the ones most often missing. Choose how to fill them.",
            "阿砾的旧记录里沙量列有缺漏，偏偏沙大的日子最容易漏记。选一种填补方式。",
        ),
        Tr::new(
            "A gap is information too.\nFilling with 0 tells the neuron the day was calm; filling with the mean hides that anything was missing.\nA separate 0/1 column that says \"this was missing\" lets the model learn what a gap usually means.\n\nStatisticians call data like this \"missing not at random\".",
            "缺漏本身也是信息。\n填 0 等于告诉神经元那天风平沙静；填均值则把“缺过”这件事藏了起来。\n另加一列 0/1 写明“这里缺了”，模型就能学到缺漏通常意味着什么。\n\n统计学里把这种情况叫“非随机缺失”。",
        ),
        Tr::new(
            "Look at where the hot points sit when you fill with 0: sandy days that were missing now look calm.",
            "填 0 时看看发烫的点在哪：缺了沙量的大沙日，现在看起来风平沙静。",
        ),
        Tr::new("Choose \"mean + missing flag\".", "选“均值 + 缺失标记”。"),
    ),
    x(
        "c02-outlier",
        Tr::new(
            "Four days say the wind blew at 999 m/s. The sensor was stuck. Keep the neuron from being dragged by them.",
            "有四天的风速写着 999 米 / 秒，是传感器卡死了。别让它们把神经元拽歪。",
        ),
        Tr::new(
            "One impossible reading can outweigh a hundred honest ones.\nTo fit 999, the wind weight shrinks until the real range 0–12 barely matters.\nClipping caps a column at τ: values above it become τ, values below stay as they are.\n\nPick τ just above the honest readings; too low and you erase real storms.",
            "一个不可能的读数，能压过一百个老实的读数。\n为了迁就 999，风速权重会缩到 0–12 的真实范围几乎没用。\n截断给一列设上限 τ：高于它的变成 τ，低于它的原样不动。\n\nτ 取在老实读数刚好之上；压得太低，真正的大风也被抹平。",
        ),
        Tr::new(
            "Watch the wind weight readout as you switch clipping on, then move τ until only the stuck readings are clipped.",
            "打开截断时盯着风速权重那一栏，再挪 τ，直到只有卡死的读数被截掉。",
        ),
        Tr::new("Switch on clipping and set τ to 13 m/s.", "打开截断，τ 取 13 米 / 秒。"),
    ),
    x(
        "c02-scale",
        Tr::new(
            "Wind runs 0–12, sand runs 0–4800. With 60 steps and a fixed learning rate, get the neuron to the target.",
            "风速在 0–12，沙量在 0–4800。只有 60 步、学习率固定，让神经元达标。",
        ),
        Tr::new(
            "A learning rate that suits a 0–12 column is far too big for a 0–4800 one.\nTraining either explodes along the big column or crawls along the small one.\nStandardising subtracts each column's mean and divides by its spread, using the training set only.\n\nAfter that one step size fits every column.",
            "适合 0–12 那一列的学习率，对 0–4800 的列大得离谱。\n训练要么在大列上来回乱跳，要么在小列上慢慢爬。\n标准化把每一列减去均值、除以离散度，统计量只取训练集。\n\n这样一个步长就能同时适合所有列。",
        ),
        Tr::new(
            "Compare how far each weight moved with raw numbers. The test set is also shifted, so squeezing by min and max is not enough.",
            "用原始数值时，比较两个权重各挪了多远。测试集还整体偏移了，只按最小最大值压到 0–1 不够。",
        ),
        Tr::new("Choose \"standardise (z-score)\".", "选“标准化（z 分数）”。"),
    ),
    x(
        "c02-units",
        Tr::new(
            "Two stations fed this log, and one of them is always wrong. Find which batch, then fix the column.",
            "这份记录来自两个驿站，其中一个总出错。先找出是哪一批，再修这一列。",
        ),
        Tr::new(
            "Station A writes m/s; station B writes km/h, which is 3.6 times larger.\nTo the neuron a 10 at B looks like a storm that never came.\nA bigger model only learns the mix more carefully; converting the unit removes it.\n\nIn 1999 a mix of pound-seconds and newton-seconds cost NASA the Mars Climate Orbiter.",
            "A 站记米 / 秒，B 站记公里 / 时，数字大 3.6 倍。\n在神经元眼里，B 站的 10 像一场从没来过的大风。\n模型再大也只是把混乱学得更细；换算单位才能把它去掉。\n\n1999 年，磅秒和牛秒混用让 NASA 丢了火星气候探测器。",
        ),
        Tr::new(
            "Compare the batches' accuracy, and look at the highest wind each station ever wrote.",
            "比较各批的准确率，再看看两个站各自记下的最大风速。",
        ),
        Tr::new(
            "Click a station B batch, switch on \"divide by 3.6\", and one neuron is enough.",
            "点一批 B 站的记录，打开“除以 3.6”，一个神经元就够了。",
        ),
    ),
    x(
        "c02-angle",
        Tr::new(
            "North winds bring the sand. Teach one neuron which directions are dangerous.",
            "北风带沙。教一个神经元认出哪些风向危险。",
        ),
        Tr::new(
            "As a plain number, 359° and 1° are 358 apart, though they are the same north wind.\nA single line cannot cut out a sector that wraps around 0.\nWriting the angle as (sin, cos) puts every direction on a circle, where neighbours stay neighbours and any sector is one straight cut.\n\nClocks, seasons and weekdays are encoded the same way.",
            "当普通数字看，359° 和 1° 差了 358，可它们是同一阵北风。\n一条直线切不出一个跨过 0 的扇区。\n把角度写成 (sin, cos)，所有方向排在一个圆上，相邻的仍然相邻，任何扇区都只要一刀直线。\n\n钟点、季节、星期几也都这样编码。",
        ),
        Tr::new(
            "Check the distance between 359° and 1° in each form. Hidden logs move the sector, so memorising one is not enough.",
            "看看两种写法下 359° 和 1° 的距离。隐藏记录会挪扇区，背下一个扇区没用。",
        ),
        Tr::new("Write the direction as sin and cos, with 0 hidden units.", "风向写成 sin 与 cos，隐藏单元取 0。"),
    ),
    x(
        "c02-useful",
        Tr::new(
            "Twelve columns, only 60 training days. Tick at most six that actually tell stay from go.",
            "十二列，只有 60 个训练日。最多勾六列，挑真正能分出走与留的。",
        ),
        Tr::new(
            "A column is useful when its values differ between stay days and go days.\nThe separation bar measures that gap in units of the column's own spread.\nWith few days, every useless column is another chance to fit noise.\n\nMore columns help only when there is enough data to tell which ones matter.",
            "一列有用，是因为它在留守日和出发日取值不同。\n区分度条把这个差距按该列自己的离散度来量。\n日子少的时候，每多一列无用的列，就多一次拟合噪声的机会。\n\n只有数据够多、分得清哪些列要紧时，列多才有帮助。",
        ),
        Tr::new(
            "Sort the columns by their bars. Noise and the day number are long only by luck.",
            "按区分度条给各列排个序。噪声列和日期编号偶尔条长，只是碰巧。",
        ),
        Tr::new("Tick wind, sand, direction cos and pressure.", "勾风速、沙量、风向 cos 和气压。"),
    ),
    x(
        "c02-twins",
        Tr::new(
            "Five training runs, five very different sets of weights, yet the same accuracy. Find the cause and steady them.",
            "训练五次，五套权重差得很远，准确率却一样。找出原因，让权重稳下来。",
        ),
        Tr::new(
            "When two columns are one number written twice, only their combined weight matters.\nThe neuron can put +5 on one and −1 on the other, or the reverse, and fit the data equally well.\nA large weight then says nothing about importance.\n\nDrop one of the pair or merge them, and the weights settle.",
            "两列其实是同一个数写了两遍时，起作用的只有它们权重之和。\n神经元可以一列给 +5、另一列给 −1，反过来也一样，拟合得一样好。\n这时权重大，并不说明这一列重要。\n\n删掉一列或把两列合成一列，权重就稳了。",
        ),
        Tr::new(
            "Read the correlation of every pair. Hidden logs shuffle the columns and use a different pair.",
            "读每一对列的相关系数。隐藏记录会打乱列序，还换了另一对。",
        ),
        Tr::new(
            "Click the pair with r ≥ 0.98, then choose \"drop the second\".",
            "点 r ≥ 0.98 的那一对，再选“删掉后一列”。",
        ),
    ),
    x(
        "c02-forge",
        Tr::new(
            "Four hundred days of A-Li's messiest log. Clean it so no dangerous day is ever sent out, in 30 parameters or fewer.",
            "阿砾最乱的 400 日记录。把它整理干净，危险日一次也不放行，参数量不超过 30。",
        ),
        Tr::new(
            "Everything from this chapter is in one log: holes, stuck readings, two units, angles, a twin column and noise.\nEach fix removes one way for the model to be fooled.\nOnce the data is clean, one neuron is usually enough.\n\nNext year's log is different again, so the recipe has to hold beyond this one.",
            "这一章的问题都在这份记录里：缺漏、卡死值、两种单位、角度、双胞胎列和噪声。\n每一项修补，都去掉一种骗过模型的办法。\n数据干净了，通常一个神经元就够。\n\n明年的记录又不一样，所以这套做法得经得起换一年。",
        ),
        Tr::new(
            "Turn one fix off at a time and watch which readout falls.",
            "一次关掉一项修补，看哪一栏掉下来。",
        ),
        Tr::new("Switch on all six fixes and keep 0 hidden units.", "六项修补全部打开，隐藏单元保持 0。"),
    ),
];
