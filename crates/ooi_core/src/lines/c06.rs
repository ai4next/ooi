//! 第 6 章的关卡文案。

use oo_base::Tr;

use super::{Text, x};

pub(super) const TEXT: &[Text] = &[
    x(
        "c06-memo",
        Tr::new(
            "Mint's clinic has sixty return-visit records, and about one in seven was written down wrong. The big net scores 100% on them. Find where it starts memorising, then fix it.",
            "薄荷的诊所有六十份回访记录，约七份里有一份记错。大网络在这些记录上拿了满分。找出它从哪一步开始背答案，再修好它。",
        ),
        Tr::new(
            "Training loss keeps falling as long as the net can still bend around one more record.\nValidation loss is measured on records the net never trains on, so it rises once the bending fits noise.\nThe step where it turns up is where learning became memorising.\n\nFewer units or an L2 penalty leave the net too stiff to chase single records.",
            "只要网络还能再绕过一份记录，训练损失就会一直降。\n验证损失量在网络从没训练过的记录上，一旦弯曲开始拟合噪声，它就往上走。\n它抬头的那一步，就是学习变成了背答案的地方。\n\n单元少一些，或者加 L2 惩罚，网络就僵硬得追不上单份记录了。",
        ),
        Tr::new(
            "Click the validation curve where it stops falling. Adding layers makes the gap wider, not narrower.",
            "在验证曲线不再下降的地方点一下。多加几层只会让差距更大。",
        ),
        Tr::new(
            "Click the lowest point of the validation curve, then use 6 units, 1 layer and L2 0.01.",
            "点验证曲线的最低点，再选 6 个单元、1 层、L2 取 0.01。",
        ),
    ),
    x(
        "c06-augment",
        Tr::new(
            "Only forty points trace two sand spirals. Make more training data out of them so the net finds the spirals.",
            "两条沙旋只描了四十个点。用它们造出更多训练数据，让网络认出这两条沙旋。",
        ),
        Tr::new(
            "A point nudged a little is still almost certainly the same class.\nJittered copies fill the gaps between the forty points and tell the net the boundary is smooth.\nToo large a nudge carries points across into the other spiral, and the classes blur together.\n\nImage models do the same with crops, rotations and colour shifts.",
            "一个点挪一点点，几乎肯定还是同一类。\n抖动出来的副本填满了四十个点之间的空隙，告诉网络边界是平滑的。\n挪得太远，点会跑进另一条沙旋，两类就糊在一起了。\n\n图像模型用裁剪、旋转和调色做的是同一件事。",
        ),
        Tr::new(
            "The dashed rings show how far copies wander. Keep them smaller than the gap between the two spirals.",
            "虚线圈画出副本会跑多远。让它们小于两条沙旋之间的空隙。",
        ),
        Tr::new("Set σ to 0.08 with 8 copies per point.", "σ 取 0.08，每点 8 个副本。"),
    ),
    x(
        "c06-flip",
        Tr::new(
            "Every wind record came from a northerly day. Mint mirrored them to get more, and now the net is no better than a coin. Find a record the mirror got wrong, then fix the augmentation.",
            "所有风向记录都来自北风天。薄荷把它们镜像了一遍凑数，结果网络跟抛硬币差不多。找出一份被镜像弄错的记录，再修好增强。",
        ),
        Tr::new(
            "An augmentation is only safe if it cannot change the answer.\nWhether a patient is called back depends on the wind leaning left, so a left–right mirror turns every \"yes\" into a fake \"no\".\nThe rule is the same for north and south winds, so a north–south mirror adds true records the log never had.\n\nBefore augmenting, ask which changes the label truly ignores.",
            "增强只有在不会改变答案时才安全。\n要不要回访，看的是风是否偏左，所以左右镜像把每个“要”都变成了假的“不要”。\n规则对南风北风都一样，所以南北镜像补上了记录里从没有过的真实样本。\n\n增强之前先问：标签真正不在乎的是哪些变化。",
        ),
        Tr::new(
            "Look for a point sitting on the wrong side of the dashed rule. Training longer will not fix contradicting labels.",
            "找一个落在虚线规则错误一侧的点。训练再久也修不好互相矛盾的标签。",
        ),
        Tr::new(
            "Click a mirrored point on the wrong side, then switch to the north ↔ south mirror only.",
            "点一个落错边的镜像点，再改成只用南北镜像。",
        ),
    ),
    x(
        "c06-forge",
        Tr::new(
            "Mint has only thirty patients this year. Give return-visit advice that holds for new patients, with at most 100 parameters.",
            "薄荷今年只有三十位病人。给出对新病人也站得住的回访建议，参数量不超过 100。",
        ),
        Tr::new(
            "With thirty records every tool in this chapter has a price.\nA small net or L2 keeps the fit from chasing mistakes; jitter fills in the gaps; holding records out for early stopping leaves fewer to learn from.\nA model that scores much better on its own records than on new patients has memorised.\n\nNext year's patients are noisier and have shifted a little, so the recipe has to hold there too.",
            "只有三十份记录时，这一章的每样工具都有代价。\n小网络或 L2 让拟合不去追错标；抖动填补空隙；为早停留出记录，能学的就更少了。\n在自己的病历上比在新病人身上好得多的模型，就是背了答案。\n\n明年的病人错标更多、整体还偏移了一点，所以这套做法在那里也得站得住。",
        ),
        Tr::new(
            "Compare early stopping on and off. With thirty records, giving up a quarter of them costs more than it saves.",
            "对比早停开和关。只有三十份记录时，拿出四分之一作验证，损失比省下的多。",
        ),
        Tr::new(
            "Use two layers of 6 units, L2 0.003 and jitter, without early stopping or mirroring.",
            "用两层、每层 6 个单元，L2 取 0.003，打开抖动，不用早停和镜像。",
        ),
    ),
];
