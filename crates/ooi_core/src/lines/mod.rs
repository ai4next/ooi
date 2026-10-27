//! 按章拆开的关卡文案。`text::level_prompt` 等先查这里，查不到再回退到 `text.rs` 里的旧表。
//!
//! 一章一个文件，每关一条 [`Text`]；章归属只读 `content::LevelDef::chapter`，不按 id 前缀推。

mod c01;
mod c02;
mod c03;
mod c04;
mod c05;
mod c06;
mod c07;
mod c08;
mod c09;
mod c10;
mod c11;
mod c12;
mod c13;
mod c14;
mod c15;
mod c16;

use oo_base::{Lang, Tr};

/// One level's text: the goal, the concept card, and two hints (a direction, then the exact move).
pub(crate) struct Text {
    pub id: &'static str,
    pub prompt: Tr,
    pub card: Tr,
    pub hints: [Tr; 2],
}

const fn x(id: &'static str, prompt: Tr, card: Tr, hint1: Tr, hint2: Tr) -> Text {
    Text { id, prompt, card, hints: [hint1, hint2] }
}

const CHAPTERS: [&[Text]; 16] = [
    c01::TEXT, c02::TEXT, c03::TEXT, c04::TEXT, c05::TEXT, c06::TEXT, c07::TEXT, c08::TEXT,
    c09::TEXT, c10::TEXT, c11::TEXT, c12::TEXT, c13::TEXT, c14::TEXT, c15::TEXT, c16::TEXT,
];

fn find(id: &str) -> Option<&'static Text> {
    let c = crate::content::level_by_id(id)?.chapter as usize;
    let table = CHAPTERS.get(c.checked_sub(1)?)?;
    table.iter().find(|e| e.id == id)
}

pub fn prompt(lang: Lang, id: &str) -> Option<&'static str> {
    find(id).map(|e| e.prompt.get(lang))
}

pub fn card(lang: Lang, id: &str) -> Option<&'static str> {
    find(id).map(|e| e.card.get(lang))
}

/// Stage ≤ 1 gives a direction; stage 2 names the exact move.
pub fn hint(lang: Lang, id: &str, stage: u8) -> Option<&'static str> {
    find(id).map(|e| e.hints[usize::from(stage > 1)].get(lang))
}

/// Every entry, for content tests.
#[cfg(test)]
pub(crate) fn all() -> impl Iterator<Item = &'static Text> {
    CHAPTERS.into_iter().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_complete_and_in_their_chapter() {
        for e in all() {
            let def = crate::content::level_by_id(e.id).unwrap_or_else(|| panic!("{} is not a level", e.id));
            assert!(find(e.id).is_some_and(|f| std::ptr::eq(f, e)), "{} is in the wrong chapter file", e.id);
            assert!(def.chapter >= 1);
            for tr in [e.prompt, e.card, e.hints[0], e.hints[1]] {
                assert!(tr.is_complete(), "{}", e.id);
            }
            assert_ne!(e.hints[0].en, e.hints[1].en, "{}", e.id);
            assert_ne!(e.hints[0].zh, e.hints[1].zh, "{}", e.id);
        }
    }
}
