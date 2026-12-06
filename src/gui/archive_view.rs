//! Archive Pack and Archive Extract workspaces for the `egui` interface.

use std::path::PathBuf;

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, Vec2};

use crate::archive::{
    ArchiveListing, collect_pack_items, default_extract_dest, default_pack_output_path,
};
use crate::config::{ArchiveFormat, Config};
use crate::units::Bytes;

/// Actions emitted by Archive Pack UI.
#[derive(Debug, Default, PartialEq)]
pub struct PackUiActions {
    /// Edited manual input path.
    pub add_path_text: Option<String>,
    /// Chosen archive format.
    pub format: Option<ArchiveFormat>,
    /// Chosen compression level.
    pub level: Option<u32>,
    /// Edited destination archive.
    pub output_path_text: Option<String>,
    /// Whether to overwrite an existing archive.
    pub overwrite: Option<bool>,
    /// Path submitted from the manual input.
    pub manual_input: Option<PathBuf>,
    /// Index of the input to remove.
    pub remove_input: Option<usize>,
    /// Clear the input list.
    pub clear_inputs: bool,
    /// Open multi-file picker.
    pub add_files: bool,
    /// Open folder picker.
    pub add_folder: bool,
    /// Open save-file picker for output archive.
    pub browse_output: bool,
    /// Run pack job.
    pub start_pack: bool,
    /// Cancel running job.
    pub cancel_job: bool,
}

/// State for Archive Pack workspace.
pub struct ArchivePackWorkspace {
    /// Selected files and folders to archive.
    pub inputs: Vec<PathBuf>,
    /// Manual path entry input.
    pub add_path_text: String,
    /// Output format (`.zip` or `.tar.gz`).
    pub format: ArchiveFormat,
    /// Compression level (`0..=9`).
    pub level: u32,
    /// Destination archive path.
    pub output_path_text: String,
    /// Allow overwriting existing destination archive.
    pub overwrite: bool,
    /// Cached summary `(file_count, total_uncompressed_bytes)`.
    pub cached_totals: (usize, u64),
}

impl ArchivePackWorkspace {
    /// Create an empty archive pack workspace from config defaults.
    pub fn new(cfg: &Config) -> Self {
        Self {
            inputs: Vec::new(),
            add_path_text: String::new(),
            format: ArchiveFormat::Zip,
            level: cfg.defaults.archive_level,
            output_path_text: String::new(),
            overwrite: false,
            cached_totals: (0, 0),
        }
    }

    /// Add one or more paths and refresh totals + default output path.
    pub fn add_paths(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for p in paths {
            if !self.inputs.contains(&p) {
                self.inputs.push(p);
            }
        }
        self.refresh_totals();
        if self.output_path_text.trim().is_empty() && !self.inputs.is_empty() {
            self.output_path_text = default_pack_output_path(&self.inputs, self.format)
                .to_string_lossy()
                .into_owned();
        }
    }

    /// Recalculate total files and bytes across selected inputs.
    pub fn refresh_totals(&mut self) {
        if self.inputs.is_empty() {
            self.cached_totals = (0, 0);
            return;
        }
        match collect_pack_items(&self.inputs) {
            Ok(items) => {
                let files = items.iter().filter(|i| !i.is_dir).count();
                let bytes: u64 = items.iter().map(|i| i.size_bytes).sum();
                self.cached_totals = (files, bytes);
            }
            Err(_) => {
                self.cached_totals = (self.inputs.len(), 0);
            }
        }
    }

    /// Render the Archive Pack workspace.
    pub fn ui(&self, ui: &mut egui::Ui, job_progress: Option<(f32, &str)>) -> PackUiActions {
        let mut actions = PackUiActions::default();

        let mut format = self.format;
        let mut level = self.level;
        let mut output_path_text = self.output_path_text.clone();
        let mut overwrite = self.overwrite;
        let mut add_path_text = self.add_path_text.clone();

        egui::Panel::right("clamp_pack_sidebar")
            .resizable(true)
            .default_size(320.0)
            .size_range(260.0..=440.0)
            .show(ui, |ui| {
                ui.label(
                    RichText::new("ARCHIVE SETTINGS")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("Format:");
                    ui.selectable_value(&mut format, ArchiveFormat::Zip, ".zip");
                    ui.selectable_value(&mut format, ArchiveFormat::TarGz, ".tar.gz");
                    if format != self.format && !self.inputs.is_empty() {
                        output_path_text = default_pack_output_path(&self.inputs, format)
                            .to_string_lossy()
                            .into_owned();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Level:");
                    ui.add(egui::Slider::new(&mut level, 0..=9));
                });

                ui.add_space(8.0);
                Frame::new()
                    .fill(Color32::from_rgb(17, 21, 30))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(56, 86, 130)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Items:  {} source(s) ({} files)\nTotal:  {}",
                                self.inputs.len(),
                                self.cached_totals.0,
                                Bytes(self.cached_totals.1).format_detailed()
                            ))
                            .monospace()
                            .size(11.5),
                        );
                    });

                ui.add_space(8.0);
                ui.label(
                    RichText::new("OUTPUT ARCHIVE")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut output_path_text)
                            .desired_width((ui.available_width() - 68.0).max(120.0)),
                    );
                    if ui.button("Save...").clicked() {
                        actions.browse_output = true;
                    }
                });
                ui.checkbox(&mut overwrite, "Allow overwriting destination");

                ui.add_space(10.0);
                if let Some((frac, label)) = job_progress {
                    ui.add(egui::ProgressBar::new(frac).text(label));
                    ui.add_space(4.0);
                    if ui.button("Cancel").clicked() {
                        actions.cancel_job = true;
                    }
                } else {
                    let ready = !self.inputs.is_empty() && !output_path_text.trim().is_empty();
                    if ui
                        .add_enabled(
                            ready,
                            egui::Button::new(RichText::new("Create Archive").size(14.0).strong())
                                .min_size(Vec2::new(ui.available_width(), 34.0)),
                        )
                        .clicked()
                    {
                        actions.start_pack = true;
                    }
                }
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("+ Add Files...").clicked() {
                    actions.add_files = true;
                }
                if ui.button("+ Add Folder...").clicked() {
                    actions.add_folder = true;
                }
                if ui.button("Clear All").clicked() {
                    actions.clear_inputs = true;
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut add_path_text)
                        .hint_text("Or type a file/folder path and press Add")
                        .desired_width((ui.available_width() - 64.0).max(140.0)),
                );
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button("Add").clicked() || enter) && !add_path_text.trim().is_empty() {
                    actions.manual_input = Some(PathBuf::from(add_path_text.trim()));
                    add_path_text.clear();
                }
            });

            ui.add_space(8.0);
            egui::ScrollArea::vertical().show(ui, |ui| {
                if self.inputs.is_empty() {
                    ui.label(
                        RichText::new("No files or folders queued for packing.")
                            .color(Color32::from_rgb(138, 150, 170)),
                    );
                }
                for (i, path) in self.inputs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let tag = if path.is_dir() { "[DIR ]" } else { "[FILE]" };
                        ui.label(
                            RichText::new(tag)
                                .monospace()
                                .color(Color32::from_rgb(122, 186, 255)),
                        );
                        ui.label(path.to_string_lossy());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Remove").clicked() {
                                actions.remove_input = Some(i);
                            }
                        });
                    });
                }
            });
        });

        actions.format = (format != self.format).then_some(format);
        actions.level = (level != self.level).then_some(level);
        actions.output_path_text =
            (output_path_text != self.output_path_text).then_some(output_path_text);
        actions.overwrite = (overwrite != self.overwrite).then_some(overwrite);
        actions.add_path_text = (add_path_text != self.add_path_text).then_some(add_path_text);
        actions
    }
}

/// Actions emitted by Archive Extract UI.
#[derive(Debug, Default, PartialEq)]
pub struct ExtractUiActions {
    /// Edited destination directory.
    pub dest_dir_text: Option<String>,
    /// Edited unpacked size limit.
    pub max_size_text: Option<String>,
    /// Whether to overwrite an existing file.
    pub overwrite: Option<bool>,
    /// Open archive file picker.
    pub browse_archive: bool,
    /// Open destination folder picker.
    pub browse_dest: bool,
    /// Start extraction job.
    pub start_extract: bool,
    /// Cancel running job.
    pub cancel_job: bool,
}

/// State for Archive Extract workspace.
pub struct ArchiveExtractWorkspace {
    /// Archive path on disk.
    pub archive_path: Option<PathBuf>,
    /// Inspected archive entries and statistics.
    pub listing: Option<ArchiveListing>,
    /// Destination directory path string.
    pub dest_dir_text: String,
    /// Zip-bomb unpacked size cap string.
    pub max_size_text: String,
    /// Allow overwriting existing destination files.
    pub overwrite: bool,
}

impl ArchiveExtractWorkspace {
    /// Create an empty archive extract workspace from config defaults.
    pub fn new(cfg: &Config) -> Self {
        Self {
            archive_path: None,
            listing: None,
            dest_dir_text: String::new(),
            max_size_text: cfg.defaults.max_extract_bytes.clone(),
            overwrite: false,
        }
    }

    /// Populate state from an inspected archive listing.
    pub fn set_listing(&mut self, path: PathBuf, listing: ArchiveListing) {
        self.dest_dir_text = default_extract_dest(&path).to_string_lossy().into_owned();
        self.archive_path = Some(path);
        self.listing = Some(listing);
    }

    /// Render the Archive Extract workspace.
    pub fn ui(&self, ui: &mut egui::Ui, job_progress: Option<(f32, &str)>) -> ExtractUiActions {
        let mut actions = ExtractUiActions::default();

        let Some(listing) = &self.listing else {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.label(
                        RichText::new("Open a .zip or .tar.gz archive to inspect & extract")
                            .size(16.0)
                            .color(Color32::from_rgb(190, 200, 218)),
                    );
                    ui.add_space(12.0);
                    if ui.button("Open Archive...").clicked() {
                        actions.browse_archive = true;
                    }
                });
            });
            return actions;
        };

        let mut dest_dir_text = self.dest_dir_text.clone();
        let mut max_size_text = self.max_size_text.clone();
        let mut overwrite = self.overwrite;

        egui::Panel::right("clamp_extract_sidebar")
            .resizable(true)
            .default_size(320.0)
            .size_range(260.0..=440.0)
            .show(ui, |ui| {
                Frame::new()
                    .fill(Color32::from_rgb(17, 21, 30))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(56, 86, 130)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Format:   .{}\nArchive:  {}\nUnpacked: {}\nEntries:  {}",
                                listing.format.extension(),
                                listing.archive_bytes.format_detailed(),
                                listing.total_uncompressed_bytes.format_detailed(),
                                listing.entries.len()
                            ))
                            .monospace()
                            .size(11.5),
                        );
                        if listing.skipped_unsafe_entries > 0 {
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(format!(
                                    "Warning: {} symlink/unsafe entry(s) will be blocked.",
                                    listing.skipped_unsafe_entries
                                ))
                                .color(Color32::from_rgb(245, 196, 86))
                                .size(11.5),
                            );
                        }
                    });

                ui.add_space(8.0);
                ui.label(
                    RichText::new("DESTINATION FOLDER")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut dest_dir_text)
                            .desired_width((ui.available_width() - 74.0).max(120.0)),
                    );
                    if ui.button("Folder...").clicked() {
                        actions.browse_dest = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Max unpacked:");
                    ui.add(egui::TextEdit::singleline(&mut max_size_text).desired_width(90.0));
                });
                ui.checkbox(&mut overwrite, "Allow overwriting existing files");

                ui.add_space(10.0);
                if let Some((frac, label)) = job_progress {
                    ui.add(egui::ProgressBar::new(frac).text(label));
                    ui.add_space(4.0);
                    if ui.button("Cancel").clicked() {
                        actions.cancel_job = true;
                    }
                } else if ui
                    .add(
                        egui::Button::new(RichText::new("Extract Archive").size(14.0).strong())
                            .min_size(Vec2::new(ui.available_width(), 34.0)),
                    )
                    .clicked()
                {
                    actions.start_extract = true;
                }
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.label(
                RichText::new(format!("ARCHIVE ENTRIES ({})", listing.entries.len()))
                    .size(10.5)
                    .color(Color32::from_rgb(130, 146, 170)),
            );
            ui.add_space(4.0);
            egui::ScrollArea::vertical().show(ui, |ui| {
                for entry in &listing.entries {
                    ui.horizontal(|ui| {
                        let (tag, col) = if entry.is_symlink {
                            ("[LINK]", Color32::from_rgb(245, 196, 86))
                        } else if entry.is_dir {
                            ("[DIR ]", Color32::from_rgb(122, 186, 255))
                        } else {
                            ("[FILE]", Color32::from_rgb(160, 172, 190))
                        };
                        ui.label(RichText::new(tag).monospace().color(col));
                        ui.label(
                            RichText::new(format!("{:>10}", Bytes(entry.uncompressed_bytes)))
                                .monospace()
                                .size(11.0),
                        );
                        ui.label(&entry.path);
                    });
                }
            });
        });

        actions.dest_dir_text = (dest_dir_text != self.dest_dir_text).then_some(dest_dir_text);
        actions.max_size_text = (max_size_text != self.max_size_text).then_some(max_size_text);
        actions.overwrite = (overwrite != self.overwrite).then_some(overwrite);
        actions
    }
}
