//! Fonts for the symbols in the interface.

use egui::{FontData, FontDefinitions, FontFamily};

/// The default fonts, with [`FontFamily::Proportional`] falling back to the symbols in the
/// monospace font and to the icons of the profiler.
///
/// `egui`'s emoji fonts have all of these, but are most of a megabyte.
pub(super) fn with_symbols() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "icons".to_owned(),
        FontData::from_static(include_bytes!("../../assets/icons.ttf")).into(),
    );
    let monospace = fonts.families[&FontFamily::Monospace].clone();
    let proportional = fonts.families.get_mut(&FontFamily::Proportional).unwrap();
    for font in monospace {
        if !proportional.contains(&font) {
            proportional.push(font);
        }
    }
    for family in fonts.families.values_mut() {
        family.push("icons".to_owned());
    }
    fonts
}
