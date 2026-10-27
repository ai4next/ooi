//! 关卡表：序幕 + 16 章 × 8 关 = 129 项（syllabus.md）。
//!
//! 每章固定排布：第 1–3、5–6 关为谜，第 4、7 关为障，第 8 关为托。
//! 原有 48 个 id 原样保留（`chN_` 里的 N 是旧章号），新增 80 个写成 `cNN-slug`；
//! 章归属只读 `chapter` 字段。`index` 只是表内位置，存档按 id 记。

use oo_base::{Islander, Lang, LevelKind, Tr};

use crate::puzzle::PuzzleKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelDef {
    pub id: &'static str,
    pub index: u16,
    pub chapter: u8,
    /// Interaction mechanism.
    pub kind: PuzzleKind,
    /// Puzzle / fault / commission (bible §3).
    pub class: LevelKind,
    pub name: Tr,
}

impl LevelDef {
    pub fn title(&self, lang: Lang) -> &'static str {
        self.name.get(lang)
    }

    /// Position inside the chapter, 1..=8 (0 for the prologue).
    pub fn slot(&self) -> u16 {
        match CHAPTERS.iter().find(|c| c.number == self.chapter) {
            Some(c) if self.chapter > 0 => self.index - c.first + 1,
            _ => 0,
        }
    }

    /// The `章-序` tag shown on cards, e.g. "4-7".
    pub fn tag(&self) -> String {
        if self.chapter == 0 { "P".into() } else { format!("{}-{}", self.chapter, self.slot()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChapterDef {
    pub number: u8,
    pub name: Tr,
    /// Hub column label (the column is narrow).
    pub short: &'static str,
    /// `None` = the whole town (chapter 16) or nobody (prologue).
    pub client: Option<Islander>,
    pub first: u16,
    pub count: u16,
}

impl ChapterDef {
    pub fn title(&self, lang: Lang) -> &'static str {
        self.name.get(lang)
    }
}

const fn ch(number: u8, name: Tr, short: &'static str, client: Option<Islander>) -> ChapterDef {
    let (first, count) = if number == 0 { (0, 1) } else { (1 + (number as u16 - 1) * 8, 8) };
    ChapterDef { number, name, short, client, first, count }
}

use Islander as I;

pub const CHAPTERS: &[ChapterDef] = &[
    ch(0, Tr::new("PROLOGUE · THE FIRST SIGNAL", "序幕 · 第一束信号"), "P", None),
    ch(1, Tr::new("I · ONE NEURON", "第一章 · 一个神经元"), "I", Some(I::De)),
    ch(2, Tr::new("II · DATA AND FEATURES", "第二章 · 数据与特征"), "II", Some(I::De)),
    ch(3, Tr::new("III · LOSS AND REGRESSION", "第三章 · 损失与回归"), "III", Some(I::Zhou)),
    ch(4, Tr::new("IV · DOWNHILL", "第四章 · 下山"), "IV", Some(I::Su)),
    ch(5, Tr::new("V · LAYERS", "第五章 · 多层网络"), "V", Some(I::Su)),
    ch(6, Tr::new("VI · GENERALISATION", "第六章 · 泛化"), "VI", Some(I::Lina)),
    ch(7, Tr::new("VII · VALIDATION", "第七章 · 验证与评测"), "VII", Some(I::Lina)),
    ch(8, Tr::new("VIII · CONVOLUTION", "第八章 · 卷积"), "VIII", Some(I::Man)),
    ch(9, Tr::new("IX · SEEING", "第九章 · 看见"), "IX", Some(I::Man)),
    ch(10, Tr::new("X · EMBEDDINGS AND SEQUENCES", "第十章 · 嵌入与序列"), "X", Some(I::Ke)),
    ch(11, Tr::new("XI · ATTENTION", "第十一章 · 注意力"), "XI", Some(I::Ke)),
    ch(12, Tr::new("XII · TOKENS AND GENERATION", "第十二章 · 分词与生成"), "XII", Some(I::Zhou)),
    ch(13, Tr::new("XIII · REINFORCEMENT", "第十三章 · 强化学习"), "XIII", Some(I::Kessler)),
    ch(14, Tr::new("XIV · PREFERENCE AND ALIGNMENT", "第十四章 · 偏好与对齐"), "XIV", Some(I::Kessler)),
    ch(15, Tr::new("XV · CHANGE OF SEASON", "第十五章 · 换季"), "XV", Some(I::De)),
    ch(16, Tr::new("XVI · SMALL AND DEPLOYED", "第十六章 · 变小与部署"), "XVI", None),
];

const P: LevelKind = LevelKind::Puzzle;
const F: LevelKind = LevelKind::Fault;
const C: LevelKind = LevelKind::Commission;

const fn lv(id: &'static str, index: u16, chapter: u8, kind: PuzzleKind, class: LevelKind, name: Tr) -> LevelDef {
    LevelDef { id, index, chapter, kind, class, name }
}

use PuzzleKind as K;

pub const LEVELS: &[LevelDef] = &[
    lv("p0", 0, 0, K::Wake, P, Tr::new("The First Signal", "第一束信号")),
    // 第 1 章
    lv("ch1_l1", 1, 1, K::Threshold, P, Tr::new("The Hand of Threshold", "阈值之手")),
    lv("ch1_l2", 2, 1, K::Boundary, P, Tr::new("The Weight of Weights", "权重的重量")),
    lv("c01-soft", 3, 1, K::Bench, P, Tr::new("The Soft Switch", "软的开关")),
    lv("c01-origin", 4, 1, K::Bench, F, Tr::new("A Line Through Zero", "过原点的线")),
    lv("ch1_l3", 5, 1, K::Bench, P, Tr::new("The Shape of Learning", "学习的形状")),
    lv("ch1_l5", 6, 1, K::Wire, P, Tr::new("The Second Layer", "第二层")),
    lv("ch1_l4", 7, 1, K::Boundary, F, Tr::new("The XOR Wall", "异或之墙")),
    lv("ch1_forge", 8, 1, K::Bench, C, Tr::new("Departure Forecast", "出发预报")),
    // 第 2 章
    lv("c02-missing", 9, 2, K::Bench, P, Tr::new("The Missing Days", "缺漏的日子")),
    lv("c02-outlier", 10, 2, K::Bench, P, Tr::new("Wind Speed 999", "风速九九九")),
    lv("c02-scale", 11, 2, K::Bench, P, Tr::new("Two Rulers", "两把尺子")),
    lv("c02-units", 12, 2, K::Bench, F, Tr::new("Metres and Kilometres", "米与公里")),
    lv("c02-angle", 13, 2, K::Bench, P, Tr::new("Three Hundred and Sixty", "三百六十度")),
    lv("c02-useful", 14, 2, K::Bench, P, Tr::new("The Useful Columns", "有用的列")),
    lv("c02-twins", 15, 2, K::Bench, F, Tr::new("Twin Columns", "双胞胎列")),
    lv("c02-forge", 16, 2, K::Bench, C, Tr::new("Tidy the Log", "整理日志")),
    // 第 3 章
    lv("c03-mse", 17, 3, K::Bench, P, Tr::new("The Price of a Square", "平方的价钱")),
    lv("c03-lsq", 18, 3, K::Bench, P, Tr::new("Least Squares", "最小二乘")),
    lv("c03-mae", 19, 3, K::Bench, P, Tr::new("The Price of Distance", "绝对值的价钱")),
    lv("c03-bad-day", 20, 3, K::Bench, F, Tr::new("One Bad Day", "一个坏日子")),
    lv("c03-logloss", 21, 3, K::Bench, P, Tr::new("The Cost of Confidence", "自信的代价")),
    lv("c03-softmax", 22, 3, K::Bench, P, Tr::new("One of Many", "多选一")),
    lv("c03-flat", 23, 3, K::Bench, F, Tr::new("Flat Loss", "平坦的损失")),
    lv("c03-forge", 24, 3, K::Bench, C, Tr::new("Water Estimate", "水量预估")),
    // 第 4 章
    lv("ch2_l1", 25, 4, K::Descent, P, Tr::new("Hills and Valleys", "山丘与谷底")),
    lv("ch2_l2", 26, 4, K::Gradient, P, Tr::new("The Hand of Gradient", "梯度之手")),
    lv("c04-numeric", 27, 4, K::Bench, P, Tr::new("Measuring the Slope", "用尺子量坡")),
    lv("c04-stuck", 28, 4, K::Bench, F, Tr::new("Stuck Halfway", "卡在半山")),
    lv("c04-minibatch", 29, 4, K::Bench, P, Tr::new("A Handful of Samples", "抓一把样本")),
    lv("c04-momentum", 30, 4, K::Bench, P, Tr::new("Carrying Momentum", "带着惯性")),
    lv("ch2_l3", 31, 4, K::Bench, F, Tr::new("How Big a Step", "一步多大")),
    lv("c04-forge", 32, 4, K::Bench, C, Tr::new("Training on a Budget", "省电的训练")),
    // 第 5 章
    lv("c05-chain", 33, 5, K::Bench, P, Tr::new("Link by Link", "一环扣一环")),
    lv("ch2_l4", 34, 5, K::Bench, P, Tr::new("Send the Error Back", "把错误送回去")),
    lv("c05-fan", 35, 5, K::Bench, P, Tr::new("One Into Two", "一分为二")),
    lv("c05-gradcheck", 36, 5, K::Bench, F, Tr::new("The Wrong Gradient", "算错的梯度")),
    lv("ch2_l5", 37, 5, K::Bench, P, Tr::new("The Spark of Nonlinearity", "非线性的火花")),
    lv("c05-act", 38, 5, K::Bench, P, Tr::new("Three Switches", "三种开关")),
    lv("c05-explode", 39, 5, K::Bench, F, Tr::new("Bigger and Bigger", "越传越大")),
    lv("ch2_forge", 40, 5, K::Bench, C, Tr::new("The Sandstorm Horn", "沙暴号")),
    // 第 6 章
    lv("ch3_l1", 41, 6, K::Bench, P, Tr::new("Memorize or Understand", "死记与理解")),
    lv("ch3_l4", 42, 6, K::Bench, P, Tr::new("Too Little, Too Much", "太少与太多")),
    lv("ch3_l3", 43, 6, K::Bench, P, Tr::new("Occam's Blade", "奥卡姆的刀")),
    lv("c06-memo", 44, 6, K::Bench, F, Tr::new("The Network That Memorised", "背答案的网络")),
    lv("ch3_l5", 45, 6, K::Timeline, P, Tr::new("The Rhythm of Forgetting", "遗忘的节奏")),
    lv("c06-augment", 46, 6, K::Bench, P, Tr::new("More Data from Less", "把数据变多")),
    lv("c06-flip", 47, 6, K::Bench, F, Tr::new("The Flipped Wind", "翻过来的风")),
    lv("c06-forge", 48, 6, K::Bench, C, Tr::new("Thirty Patients", "三十位病人")),
    // 第 7 章
    lv("c07-roles", 49, 7, K::Bench, P, Tr::new("Three Baskets", "三只篮子")),
    lv("c07-kfold", 50, 7, K::Bench, P, Tr::new("Taking Turns", "轮流当考官")),
    lv("c07-time", 51, 7, K::Bench, P, Tr::new("No Going Back", "不能回到过去")),
    lv("ch3_l2", 52, 7, K::Allocate, F, Tr::new("Signal in the Noise", "噪声里的信号")),
    lv("c07-acc", 53, 7, K::Bench, P, Tr::new("The Lie of Accuracy", "准确率的谎")),
    lv("c07-gate", 54, 7, K::Bench, P, Tr::new("The Threshold Gate", "门槛")),
    lv("c07-luck", 55, 7, K::Bench, F, Tr::new("A Lucky Run", "运气好的一次")),
    lv("ch3_forge", 56, 7, K::Bench, C, Tr::new("The Call List", "回访名单")),
    // 第 8 章
    lv("ch4_l1", 57, 8, K::Grid, P, Tr::new("The Eye of Edges", "边缘的眼睛")),
    lv("c08-slide", 58, 8, K::Bench, P, Tr::new("The Sliding Dot Product", "滑动的点积")),
    lv("ch4_l4", 59, 8, K::Bench, P, Tr::new("A Chorus of Channels", "通道的交响")),
    lv("c08-stride", 60, 8, K::Bench, F, Tr::new("Too Big a Jump", "跳得太大")),
    lv("ch4_l2", 61, 8, K::Wire, P, Tr::new("The Tower of Features", "特征的塔")),
    lv("ch4_l3", 62, 8, K::Bench, P, Tr::new("Where It Sits", "位置不重要")),
    lv("c08-cut", 63, 8, K::Bench, F, Tr::new("The Cropped Stroke", "被裁掉的笔画")),
    lv("c08-forge", 64, 8, K::Bench, C, Tr::new("Stamp Detector", "盖章检测")),
    // 第 9 章
    lv("c09-digits", 65, 9, K::Bench, P, Tr::new("Ten Digits", "十个字")),
    lv("c09-saliency", 66, 9, K::Bench, P, Tr::new("Lit Pixels", "点亮的像素")),
    lv("c09-occlude", 67, 9, K::Bench, P, Tr::new("Cover It Up", "遮一遮")),
    lv("ch4_l5", 68, 9, K::Bench, F, Tr::new("What It Sees", "它看见了什么")),
    lv("c09-bn", 69, 9, K::Bench, P, Tr::new("Normalise the Layers", "卷积后的归一化")),
    lv("c09-skip", 70, 9, K::Bench, P, Tr::new("The Shortcut", "抄近路")),
    lv("c09-degrade", 71, 9, K::Bench, F, Tr::new("Deeper but Worse", "更深却更差")),
    lv("ch4_forge", 72, 9, K::Bench, C, Tr::new("The Mail Sorter", "分拣器")),
    // 第 10 章
    lv("c10-onehot", 73, 10, K::Bench, P, Tr::new("The One-Hot Wall", "独热的墙")),
    lv("ch5_l1", 74, 10, K::Vector, P, Tr::new("The Coordinates of Words", "词的坐标")),
    lv("c10-cosine", 75, 10, K::Bench, P, Tr::new("Angle and Distance", "夹角与距离")),
    lv("c10-poly", 76, 10, K::Bench, F, Tr::new("One Word, Two Meanings", "一字多义")),
    lv("c10-ngram", 77, 10, K::Bench, P, Tr::new("Longer Context", "更长的上下文")),
    lv("c10-rnn", 78, 10, K::Bench, P, Tr::new("Carrying Memory", "带着记忆走")),
    lv("c10-lost", 79, 10, K::Bench, F, Tr::new("The Forgotten Subject", "记不住的主语")),
    lv("c10-forge", 80, 10, K::Bench, C, Tr::new("Riddle Chain", "谜语接龙")),
    // 第 11 章
    lv("c11-qkv", 81, 11, K::Bench, P, Tr::new("Three Roles", "三重身份")),
    lv("ch5_l2", 82, 11, K::Attention, P, Tr::new("Who Refers to Whom", "谁在指谁")),
    lv("ch5_l4", 83, 11, K::Attention, P, Tr::new("Reading in Parallel", "并行地阅读")),
    lv("c11-flat", 84, 11, K::Bench, F, Tr::new("The Even Gaze", "平均的目光")),
    lv("ch5_l5", 85, 11, K::Nucleus, P, Tr::new("The Weight of a Sentence", "一句话的重量")),
    lv("c11-block", 86, 11, K::Bench, P, Tr::new("One Block", "一个块")),
    lv("ch5_l3", 87, 11, K::Bench, F, Tr::new("The Meaning of Order", "位置的意义")),
    lv("ch5_forge", 88, 11, K::Bench, C, Tr::new("Nursery Rhymes", "童谣")),
    // 第 12 章
    lv("c12-bpe", 89, 12, K::Bench, P, Tr::new("Merge the Common Pairs", "合并高频对")),
    lv("ch6_l1", 90, 12, K::Bench, P, Tr::new("The Next Word", "下一个词")),
    lv("ch6_l2", 91, 12, K::Bench, P, Tr::new("The Temperature Dial", "温度之计")),
    lv("c12-cut", 92, 12, K::Bench, F, Tr::new("The Truth That Was Cut", "被截掉的真话")),
    lv("ch6_l4", 93, 12, K::Bench, P, Tr::new("The Prompt Is the Program", "提示即程序")),
    lv("ch6_l5", 94, 12, K::Bench, P, Tr::new("The Edge of Knowledge", "知识的边界")),
    lv("ch6_l3", 95, 12, K::Bench, F, Tr::new("Confidently Wrong", "自信地胡说")),
    lv("ch6_forge", 96, 12, K::Bench, C, Tr::new("The Enquiry Desk", "问询台")),
    // 第 13 章
    lv("c13-wells", 97, 13, K::Bench, P, Tr::new("Three Wells", "三口井")),
    lv("c13-epsilon", 98, 13, K::Bench, P, Tr::new("A Little Curiosity", "留一点好奇")),
    lv("c13-grid", 99, 13, K::Bench, P, Tr::new("Walking the Grid", "走格子")),
    lv("c13-dry", 100, 13, K::Bench, F, Tr::new("The Dry Well", "干涸的井")),
    lv("c13-qlearn", 101, 13, K::Bench, P, Tr::new("Learning on the Way", "边走边学")),
    lv("ch7_l1", 102, 13, K::Bench, P, Tr::new("The Trap of Reward", "奖励的陷阱")),
    lv("c13-loop", 103, 13, K::Bench, F, Tr::new("The Caravan in Circles", "绕圈的驼队")),
    lv("c13-forge", 104, 13, K::Bench, C, Tr::new("Caravan Dispatcher", "驼队调度员")),
    // 第 14 章
    lv("ch7_l2", 105, 14, K::Rank, P, Tr::new("Humans in the Loop", "人类在回路")),
    lv("c14-pair", 106, 14, K::Bench, P, Tr::new("Odds of Winning", "谁赢的概率")),
    lv("c14-long", 107, 14, K::Bench, P, Tr::new("The Long Answer", "冗长的回答")),
    lv("ch7_sycophant", 108, 14, K::Bench, F, Tr::new("Telling Them What They Want", "顺着说")),
    lv("ch7_l3", 109, 14, K::Bench, P, Tr::new("The Price of Honesty", "诚实的代价")),
    lv("ch7_l4", 110, 14, K::Bench, P, Tr::new("The Edge of Values", "价值的边界")),
    lv("c14-reword", 111, 14, K::Bench, F, Tr::new("Say It Differently", "换个说法")),
    lv("ch7_l5", 112, 14, K::Bench, C, Tr::new("What Do You Want It to Be", "你希望它成为什么")),
    // 第 15 章
    lv("ch8_drift", 113, 15, K::Bench, P, Tr::new("Change of Season", "换季")),
    lv("c15-alarm", 114, 15, K::Bench, P, Tr::new("Early Warning", "提前报警")),
    lv("c15-online", 115, 15, K::Bench, P, Tr::new("Learning on the Job", "边用边学")),
    lv("c15-rule", 116, 15, K::Bench, F, Tr::new("The Rules Changed", "规则变了")),
    lv("ch8_heads", 117, 15, K::Bench, P, Tr::new("One Body, Many Jobs", "一身多用")),
    lv("c15-mix", 118, 15, K::Bench, P, Tr::new("The Weight of Each Task", "任务的分量")),
    lv("ch8_forget", 119, 15, K::Bench, F, Tr::new("Forgotten", "忘了")),
    lv("c15-forge", 120, 15, K::Bench, C, Tr::new("Winter Changeover", "冬季换装")),
    // 第 16 章
    lv("c16-ledger", 121, 16, K::Bench, P, Tr::new("Three Ledgers", "预算的账")),
    lv("c16-prune", 122, 16, K::Bench, P, Tr::new("Prune the Small Weights", "剪掉小权重")),
    lv("ch8_distill", 123, 16, K::Bench, P, Tr::new("Into the Small Machine", "装进小机器")),
    lv("c16-bias", 124, 16, K::Bench, F, Tr::new("The Student Learned the Bias", "学生学走了偏见")),
    lv("c16-bits", 125, 16, K::Bench, P, Tr::new("The Bit Ledger", "位数的账")),
    lv("ch8_quant", 126, 16, K::Bench, P, Tr::new("Eight Bits", "八位")),
    lv("c16-winter", 127, 16, K::Bench, F, Tr::new("Winter Calibration", "冬天的校准")),
    lv("finale", 128, 16, K::Bench, C, Tr::new("Origin", "起源")),
];

/// v0.1 table order, used to migrate index-based saves.
pub const V01_ORDER: [&str; 37] = [
    "p0", "ch1_l1", "ch1_l2", "ch1_l3", "ch1_l4", "ch1_l5", "ch2_l1", "ch2_l2", "ch2_l3",
    "ch2_l4", "ch2_l5", "ch3_l1", "ch3_l2", "ch3_l3", "ch3_l4", "ch3_l5", "ch4_l1", "ch4_l2",
    "ch4_l3", "ch4_l4", "ch4_l5", "ch5_l1", "ch5_l2", "ch5_l3", "ch5_l4", "ch5_l5", "ch6_l1",
    "ch6_l2", "ch6_l3", "ch6_l4", "ch6_l5", "ch7_l1", "ch7_l2", "ch7_l3", "ch7_l4", "ch7_l5",
    "finale",
];

pub const TOTAL: u16 = LEVELS.len() as u16;

/// The fixed class of each slot 1..=8 (syllabus §约定).
pub const SLOT_CLASSES: [LevelKind; 8] = [P, P, P, F, P, P, F, C];

pub fn level(index: u16) -> Option<&'static LevelDef> {
    LEVELS.get(index as usize)
}

pub fn level_by_id(id: &str) -> Option<&'static LevelDef> {
    LEVELS.iter().find(|l| l.id == id)
}

pub fn chapter_of(index: u16) -> Option<&'static ChapterDef> {
    let chapter = level(index)?.chapter;
    CHAPTERS.iter().find(|c| c.number == chapter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn is_legacy(id: &str) -> bool {
        id.starts_with("ch") || id == "finale" || id == "p0"
    }

    #[test]
    fn table_is_complete_and_ordered() {
        assert_eq!(LEVELS.len(), 129);
        for (i, l) in LEVELS.iter().enumerate() {
            assert_eq!(l.index as usize, i, "index mismatch at {}", l.id);
        }
    }

    #[test]
    fn ids_are_unique_and_keep_v01() {
        let mut seen = HashSet::new();
        for l in LEVELS {
            assert!(seen.insert(l.id), "duplicate id {}", l.id);
        }
        for id in V01_ORDER {
            assert!(level_by_id(id).is_some(), "lost v0.1 id {id}");
        }
    }

    #[test]
    fn syllabus_counts_hold() {
        let legacy = LEVELS.iter().filter(|l| l.chapter > 0 && is_legacy(l.id)).count();
        assert_eq!(legacy, 48);
        for l in LEVELS.iter().filter(|l| !is_legacy(l.id)) {
            let prefix = format!("c{:02}-", l.chapter);
            assert!(l.id.starts_with(&prefix), "{} is not in chapter {}", l.id, l.chapter);
            assert!(l.id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "{}", l.id);
        }
        let count = |k| LEVELS.iter().filter(|l| l.chapter > 0 && l.class == k).count();
        assert_eq!((count(P), count(F), count(C)), (80, 32, 16));
    }

    #[test]
    fn chapters_follow_the_slot_pattern() {
        let mut covered = 0;
        for c in CHAPTERS {
            assert_eq!(LEVELS[c.first as usize].index, c.first);
            for i in 0..c.count {
                let l = &LEVELS[(c.first + i) as usize];
                assert_eq!(l.chapter, c.number, "{}", l.id);
                if c.number > 0 {
                    assert_eq!(l.slot(), i + 1);
                    assert_eq!(l.class, SLOT_CLASSES[i as usize], "{} in slot {}", l.id, i + 1);
                }
            }
            covered += c.count;
        }
        assert_eq!(covered, LEVELS.len() as u16);
        assert_eq!(CHAPTERS.len(), 17);
    }

    #[test]
    fn no_client_three_chapters_running() {
        for w in CHAPTERS[1..].windows(3) {
            let same = w[0].client.is_some() && w[0].client == w[1].client && w[1].client == w[2].client;
            assert!(!same, "chapter {} starts a run of three", w[0].number);
        }
    }

    #[test]
    fn every_title_is_bilingual() {
        for l in LEVELS {
            assert!(l.name.is_complete(), "{}", l.id);
        }
        for c in CHAPTERS {
            assert!(c.name.is_complete());
        }
    }

    #[test]
    fn lookup_works() {
        assert_eq!(level(0).unwrap().id, "p0");
        assert_eq!(level_by_id("ch1_l4").unwrap().class, LevelKind::Fault);
        assert_eq!(level_by_id("ch1_l4").unwrap().tag(), "1-7");
        assert_eq!(level_by_id("finale").unwrap().tag(), "16-8");
        assert!(level(129).is_none());
    }
}
