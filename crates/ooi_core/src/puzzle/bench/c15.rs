//! 第 15 章新增关卡（syllabus.md §3）。

use super::Spec;

pub(super) const IDS: &[&str] = &[];

pub(super) fn spec(id: &str) -> Option<&'static Spec> {
    let _ = id;
    None
}
