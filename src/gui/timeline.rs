//! Interactive `egui` timeline widget with filmstrip thumbnails, audio waveform peaks,
//! draggable Start/End trim handles, keyframe tick markers, and playhead scrubbing.

use egui::{
    Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Vec2,
};

use crate::units::Seconds;

/// Events emitted by one frame of timeline interaction.
#[derive(Debug, PartialEq)]
pub struct TimelineEvents {
    /// Updated trim positions, playhead, and pointer drag target.
    pub edit: TimelineEdit,
    /// True if trim start or end changed this frame.
    pub trim_changed: bool,
    /// Requested scrub timestamp if user dragged or clicked the timeline.
    pub scrub_to: Option<f64>,
    /// True while actively dragging a handle or playhead.
    pub is_dragging: bool,
}

/// Interactive drag state for the timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineDrag {
    /// Dragging the start trim handle.
    StartHandle,
    /// Dragging the end trim handle.
    EndHandle,
    /// Dragging the playhead.
    Playhead,
}

/// Editable positions and pointer state for a timeline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimelineEdit {
    /// Active trim start in seconds.
    pub trim_start: f64,
    /// Active trim end in seconds.
    pub trim_end: f64,
    /// Current playhead timestamp in seconds.
    pub playhead: f64,
    /// Current pointer drag target.
    pub active_drag: Option<TimelineDrag>,
}

/// State backing the timeline widget.
#[derive(Default)]
pub struct TimelineState {
    /// Total media duration in seconds.
    pub duration: f64,
    /// Editable timeline positions and drag state.
    pub edit: TimelineEdit,
    /// Filmstrip thumbnail textures indexed by slot.
    pub filmstrip: Vec<Option<TextureHandle>>,
    /// Audio waveform peak buckets `(min, max)` normalized to `-1.0..=1.0`.
    pub waveform: Vec<(f32, f32)>,
    /// Probed keyframe timestamps (rendered when stream copy mode is active).
    pub keyframes: Vec<f64>,
}

impl TimelineState {
    /// Initialize timeline state for a newly loaded clip of `duration` seconds.
    pub fn reset(&mut self, duration: f64, filmstrip_slots: usize) {
        self.duration = duration.max(0.05);
        self.edit.trim_start = 0.0;
        self.edit.trim_end = self.duration;
        self.edit.playhead = 0.0;
        self.filmstrip = vec![None; filmstrip_slots];
        self.waveform.clear();
        self.keyframes.clear();
        self.edit.active_drag = None;
    }

    /// Return true if trim bounds differ from the full clip.
    pub fn is_trimmed(&self) -> bool {
        self.edit.trim_start > 0.01 || (self.duration - self.edit.trim_end) > 0.01
    }

    /// Draw the timeline strip and return any user interactions from this frame.
    pub fn ui(
        &self,
        ui: &mut egui::Ui,
        show_keyframes: bool,
        snapped_start: Option<f64>,
    ) -> TimelineEvents {
        let mut ev = TimelineEvents {
            edit: self.edit,
            trim_changed: false,
            scrub_to: None,
            is_dragging: false,
        };
        let dur = self.duration.max(0.05);

        let desired_h = 74.0_f32;
        let avail_w = ui.available_width().max(180.0);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(avail_w, desired_h), Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        // Background track.
        painter.rect(
            rect,
            CornerRadius::same(6),
            Color32::from_rgb(18, 21, 28),
            Stroke::new(1.0, Color32::from_rgb(48, 56, 72)),
            StrokeKind::Inside,
        );

        let inner = rect.shrink2(Vec2::new(4.0, 4.0));
        let time_to_x = |t: f64| -> f32 {
            let frac = (t / dur).clamp(0.0, 1.0) as f32;
            inner.left() + frac * inner.width()
        };
        let x_to_time = |x: f32| -> f64 {
            let frac = ((x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 1.0);
            f64::from(frac) * dur
        };

        // 1. Filmstrip strip across inner rect.
        let slot_count = self.filmstrip.len().max(1);
        let slot_w = inner.width() / slot_count as f32;
        for (i, tex_opt) in self.filmstrip.iter().enumerate() {
            if let Some(tex) = tex_opt {
                let x0 = inner.left() + i as f32 * slot_w;
                let tile = Rect::from_min_max(
                    Pos2::new(x0, inner.top()),
                    Pos2::new(x0 + slot_w + 0.5, inner.bottom()),
                );
                painter.image(
                    tex.id(),
                    tile,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::from_rgba_unmultiplied(255, 255, 255, 200),
                );
            }
        }

        // 2. Overlaid waveform peaks.
        if !self.waveform.is_empty() {
            let mid_y = inner.center().y;
            let half_h = inner.height() * 0.42;
            let n = self.waveform.len();
            let step = inner.width() / n as f32;
            let wave_color = Color32::from_rgba_unmultiplied(112, 196, 255, 145);
            for (i, &(lo, hi)) in self.waveform.iter().enumerate() {
                let x = inner.left() + (i as f32 + 0.5) * step;
                let y0 = mid_y - hi.abs().clamp(0.0, 1.0) * half_h;
                let y1 = mid_y + lo.abs().clamp(0.0, 1.0) * half_h;
                painter.line_segment(
                    [Pos2::new(x, y0), Pos2::new(x, y1)],
                    Stroke::new(1.2, wave_color),
                );
            }
        }

        // 3. Keyframe markers when lossless stream copy is enabled.
        if show_keyframes && !self.keyframes.is_empty() {
            let kf_color = Color32::from_rgba_unmultiplied(245, 196, 86, 170);
            for &kf in &self.keyframes {
                let x = time_to_x(kf);
                painter.line_segment(
                    [
                        Pos2::new(x, inner.bottom() - 8.0),
                        Pos2::new(x, inner.bottom()),
                    ],
                    Stroke::new(1.5, kf_color),
                );
            }
            if let Some(snap) = snapped_start {
                let sx = time_to_x(snap);
                painter.line_segment(
                    [Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())],
                    Stroke::new(2.0, Color32::from_rgb(245, 196, 86)),
                );
            }
        }

        let start_x = time_to_x(ev.edit.trim_start);
        let end_x = time_to_x(ev.edit.trim_end);

        // 4. Shaded masks outside the active trim range.
        let mask_fill = Color32::from_rgba_unmultiplied(6, 8, 12, 175);
        if start_x > inner.left() {
            painter.rect_filled(
                Rect::from_min_max(inner.min, Pos2::new(start_x, inner.bottom())),
                CornerRadius::ZERO,
                mask_fill,
            );
        }
        if end_x < inner.right() {
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(end_x, inner.top()), inner.max),
                CornerRadius::ZERO,
                mask_fill,
            );
        }

        // 5. Active trim window border + draggable handles.
        let active_rect = Rect::from_min_max(
            Pos2::new(start_x, inner.top()),
            Pos2::new(end_x, inner.bottom()),
        );
        let accent = Color32::from_rgb(98, 174, 255);
        painter.rect_stroke(
            active_rect,
            CornerRadius::same(2),
            Stroke::new(2.0, accent),
            StrokeKind::Inside,
        );

        let handle_w = 8.0_f32;
        let left_handle = Rect::from_center_size(
            Pos2::new(start_x, inner.center().y),
            Vec2::new(handle_w, inner.height()),
        );
        let right_handle = Rect::from_center_size(
            Pos2::new(end_x, inner.center().y),
            Vec2::new(handle_w, inner.height()),
        );
        painter.rect_filled(left_handle, CornerRadius::same(2), accent);
        painter.rect_filled(right_handle, CornerRadius::same(2), accent);

        // 6. Playhead needle.
        let play_x = time_to_x(ev.edit.playhead);
        painter.line_segment(
            [
                Pos2::new(play_x, inner.top() - 2.0),
                Pos2::new(play_x, inner.bottom() + 2.0),
            ],
            Stroke::new(2.0, Color32::from_rgb(255, 108, 108)),
        );
        painter.circle_filled(
            Pos2::new(play_x, inner.top() + 3.0),
            4.0,
            Color32::from_rgb(255, 108, 108),
        );

        // Pointer interaction (start drag / update drag / click to scrub).
        if response.drag_started()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let d_start = (pos.x - start_x).abs();
            let d_end = (pos.x - end_x).abs();
            if d_start <= 12.0 && d_start <= d_end {
                ev.edit.active_drag = Some(TimelineDrag::StartHandle);
            } else if d_end <= 12.0 {
                ev.edit.active_drag = Some(TimelineDrag::EndHandle);
            } else {
                ev.edit.active_drag = Some(TimelineDrag::Playhead);
            }
        }

        if response.dragged()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let t = x_to_time(pos.x);
            ev.is_dragging = true;
            match ev.edit.active_drag {
                Some(TimelineDrag::StartHandle) => {
                    let clamped = t.clamp(0.0, (ev.edit.trim_end - 0.1).max(0.0));
                    if (clamped - ev.edit.trim_start).abs() > 1e-4 {
                        ev.edit.trim_start = clamped;
                        ev.edit.playhead = clamped;
                        ev.trim_changed = true;
                        ev.scrub_to = Some(clamped);
                    }
                }
                Some(TimelineDrag::EndHandle) => {
                    let clamped = t.clamp((ev.edit.trim_start + 0.1).min(dur), dur);
                    if (clamped - ev.edit.trim_end).abs() > 1e-4 {
                        ev.edit.trim_end = clamped;
                        ev.edit.playhead = clamped;
                        ev.trim_changed = true;
                        ev.scrub_to = Some(clamped);
                    }
                }
                Some(TimelineDrag::Playhead) | None => {
                    let clamped = t.clamp(ev.edit.trim_start, ev.edit.trim_end);
                    ev.edit.playhead = clamped;
                    ev.scrub_to = Some(clamped);
                }
            }
        } else if response.clicked()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let clamped = x_to_time(pos.x).clamp(ev.edit.trim_start, ev.edit.trim_end);
            ev.edit.playhead = clamped;
            ev.scrub_to = Some(clamped);
        }

        if response.drag_stopped() {
            ev.edit.active_drag = None;
        }

        // Numeric trim readout + quick trim buttons underneath.
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!(
                    "In: {}   Out: {}   Clip: {}   Playhead: {}",
                    Seconds(ev.edit.trim_start),
                    Seconds(ev.edit.trim_end),
                    Seconds((ev.edit.trim_end - ev.edit.trim_start).max(0.0)),
                    Seconds(ev.edit.playhead)
                ))
                .monospace()
                .size(11.0),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Reset Trim").clicked() {
                    ev.edit.trim_start = 0.0;
                    ev.edit.trim_end = dur;
                    ev.trim_changed = true;
                }
                if ui.small_button("Set Out [O]").clicked() {
                    ev.edit.trim_end = ev.edit.playhead.max((ev.edit.trim_start + 0.1).min(dur));
                    ev.trim_changed = true;
                }
                if ui.small_button("Set In [I]").clicked() {
                    ev.edit.trim_start = ev.edit.playhead.min((ev.edit.trim_end - 0.1).max(0.0));
                    ev.trim_changed = true;
                }
            });
        });

        ev
    }
}
