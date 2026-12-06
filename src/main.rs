//! Thin binary entry point for `clamp`.

use anyhow::Result;
#[cfg(not(feature = "gui"))]
use anyhow::bail;
use clap::Parser;

#[cfg(feature = "gui")]
use clamp::cli::gui_initial_path;
use clamp::cli::{Cli, run_cli, should_launch_gui};
use clamp::config::Config;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let cli = Cli::parse();
    let cfg = Config::load_default()?;

    #[cfg(feature = "gui")]
    if let Some(png_path) = &cli.headless {
        let state = clamp::gui::headless::run(cfg, cli.headless_frames.get(), png_path.as_deref())?;
        print!("{state}");
        return Ok(());
    }

    if should_launch_gui(&cli) {
        #[cfg(feature = "gui")]
        {
            return clamp::gui::window::run_gui(cfg, gui_initial_path(&cli));
        }
        #[cfg(not(feature = "gui"))]
        {
            bail!(
                "this binary was built without the `gui` feature; pass CLI arguments or run `clamp --help`"
            );
        }
    }

    run_cli(cli, &cfg)
}
