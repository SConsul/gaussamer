use egui::{Align2, Color32, FontId, Pos2, Stroke, Vec2};
use glam::Mat4;

const GIZMO_SIZE: f32 = 70.0;
const AXIS_LEN: f32 = 28.0;
const MARGIN: f32 = 12.0;
const LABEL_OFFSET: f32 = 10.0;

const X_COLOR: Color32 = Color32::from_rgb(230, 60, 60);
const Y_COLOR: Color32 = Color32::from_rgb(60, 200, 60);
const Z_COLOR: Color32 = Color32::from_rgb(80, 120, 255);

struct Axis {
    label: &'static str,
    color: Color32,
    screen_dx: f32,
    screen_dy: f32,
    depth: f32,
}

pub fn draw(ui: &mut egui::Ui, view: Mat4, control_frame_label: &str) {
    let screen = ui.ctx().content_rect();
    let center = Pos2::new(
        screen.left() + MARGIN + GIZMO_SIZE * 0.5,
        screen.bottom() - MARGIN - GIZMO_SIZE * 0.5 - 30.0,
    );

    let rot = view_rotation(view);
    let mut axes = project_axes(rot);
    axes.sort_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap());

    let painter = ui.painter();
    painter.circle_filled(center, GIZMO_SIZE * 0.5, Color32::from_black_alpha(80));

    for axis in &axes {
        let tip = center + Vec2::new(axis.screen_dx, axis.screen_dy) * AXIS_LEN;
        painter.line_segment([center, tip], Stroke::new(2.5_f32, axis.color));
        painter.circle_filled(tip, 4.0, axis.color);
        let label_pos =
            center + Vec2::new(axis.screen_dx, axis.screen_dy) * (AXIS_LEN + LABEL_OFFSET);
        painter.text(
            label_pos,
            Align2::CENTER_CENTER,
            axis.label,
            FontId::monospace(12.0),
            axis.color,
        );
    }

    let badge_pos = Pos2::new(center.x, center.y + GIZMO_SIZE * 0.5 + 10.0);
    painter.text(
        badge_pos,
        Align2::CENTER_CENTER,
        control_frame_label,
        FontId::proportional(10.0),
        Color32::from_white_alpha(180),
    );
}

const fn view_rotation(view: Mat4) -> Mat4 {
    let cols = view.to_cols_array_2d();
    Mat4::from_cols_array_2d(&[
        [cols[0][0], cols[0][1], cols[0][2], 0.0],
        [cols[1][0], cols[1][1], cols[1][2], 0.0],
        [cols[2][0], cols[2][1], cols[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn project_axes(rot: Mat4) -> [Axis; 3] {
    let dirs = [
        ([1.0_f32, 0.0, 0.0, 0.0], "X", X_COLOR),
        ([0.0, 1.0, 0.0, 0.0], "Y", Y_COLOR),
        ([0.0, 0.0, 1.0, 0.0], "Z", Z_COLOR),
    ];
    dirs.map(|(dir, label, color)| {
        let v = rot * glam::Vec4::from(dir);
        Axis {
            label,
            color,
            screen_dx: v.x,
            screen_dy: -v.y,
            depth: v.z,
        }
    })
}
