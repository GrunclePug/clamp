//! `clamp` core library: probing, size-budget planning, media encoding, image optimization, and archiving.

pub mod archive;
pub mod cli;
pub mod config;
pub mod encode;
pub mod ffmpeg;
#[cfg(feature = "gui")]
pub mod gui;
pub mod image;
pub mod plan;
#[cfg(feature = "gui")]
pub mod preview;
pub mod probe;
pub mod units;
