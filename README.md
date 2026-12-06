# clamp

CLI and GUI media compressor, trimmer, and archiver targeting exact file sizes.

## Overview

`clamp` compresses and trims video, audio, and images to fit strictly under a target file size (such as Discord upload caps), and packs or extracts `.zip` and `.tar.gz` archives for arbitrary files and folders. It ships as a single Rust binary that opens an `egui` desktop interface when launched without arguments, or runs headlessly when given CLI arguments or subcommands. Building with `--no-default-features` omits the GUI, Vulkan, Wayland, and audio dependencies for a lean pure-Rust CLI binary.

## Features

* **Strict size budgeting**: Plans video, audio, and image bitrates/quality before encoding, shows the planned output specs up front, and retries proportionally on overshoot so outputs land under target.
* **BPP-guided video squeeze ladder**: Preserves resolution first before stepping down FPS, audio bitrate, and resolution, with explicit overrides for codec (`h264`, `hevc`, `av1`, `vp9`), resolution, FPS, audio, hardware encoding, and lossless `-c copy` trimming.
* **In-process image optimization**: Uses pure-Rust progressive JPEG binary search, PNG lossless reductions plus RGBA palette quantization, SIMD Lanczos3 downscaling, EXIF orientation normalization, and `ffmpeg` routing for lossy WebP, AVIF, HEIC, and animated images.
* **Interactive preview and timeline**: Extracts filmstrip thumbnails and audio waveform peaks in the background, supports draggable trim handles with live bitrate recalculation, and loops trimmed playback synced to a latency-compensated audio clock.
* **Safe pure-Rust archives**: Creates and extracts `.zip` and `.tar.gz`/`.tgz` archives with entry preview, zip-slip protection, symlink rejection, unpacked size limits, and non-overwriting defaults.
* **Single binary with optional GUI**: Defaults to `egui-wgpu` / `egui-winit` on Vulkan with `cpal` audio playback, or compiles completely headless via `--no-default-features`.

## Installation

### Requirements

* Rust `1.100` or newer (`edition = "2024"`)
* GNU Make
* `ffmpeg` and `ffprobe` on `PATH` (for video, audio, preview decoding, and lossy WebP/AVIF/animated images)
* Default GUI build: a Vulkan driver (or software `lavapipe`), `alsa-lib` for audio preview, and an `xdg-desktop-portal` file chooser backend for native dialogs

### Build

```sh
git clone https://github.com/grunclepug/clamp.git
cd clamp
make build
```

For a headless CLI-only binary without Vulkan, windowing, or audio dependencies:

```sh
make build-cli
```

Install into `/usr/local/bin` (override with `PREFIX=...`):

```sh
sudo make install
```

## Usage

Launch the desktop GUI (or preload a file/folder):

```sh
clamp
clamp --gui clip.mp4
```

To render the starting GUI without a window or audio device, use a GUI build with
Mesa's lavapipe Vulkan driver. `--headless` prints the GUI state to stdout and
can write the final frame to a new PNG. It renders three frames by default and
opens user preferences read-only.

```sh
clamp --headless
clamp --headless start.png --headless-frames 5
```

Compress or trim media from the CLI (top-level shorthand or explicit `compress` subcommand):

```sh
clamp clip.mp4 -s 10MB --dry-run
clamp clip.mp4 -s 20MB -o clip_small.mp4
clamp clip.mp4 --preset discord --start 00:05 --end 00:25
clamp clip.mp4 --start 10 --end 30 --copy
clamp photo.png -s 2MB --auto-format
clamp voice.wav -s 500KB --audio-codec opus --mono
```

Pack, inspect, or extract archives:

```sh
clamp pack folder/ notes.txt -o bundle.zip --level 6
clamp pack folder/ -o bundle.tar.gz
clamp extract bundle.zip --list
clamp extract bundle.zip -C ./out
```

Inspect probed metadata:

```sh
clamp probe clip.mp4
clamp probe clip.mp4 --json
```

### GUI Keybindings

| Key | Action |
| --- | --- |
| `Space` | Play or pause trimmed preview |
| `I` | Set trim start at playhead |
| `O` | Set trim end at playhead |
| `Left` / `Right` | Step playhead back or forward 1 second |

### Configuration

Settings and reusable presets live in `$XDG_CONFIG_HOME/clamp/config.toml` (fallback `~/.config/clamp/config.toml`) and can be edited directly or from the GUI Settings drawer. Unknown keys cause a startup error that identifies the offending field.

| Variable | Flag | Default | Description |
| --- | --- | --- | --- |
| `defaults.video_codec` | `--codec` | `h264` | Default video codec (`h264`, `hevc`, `av1`, `vp9`) |
| `defaults.audio_codec` | `--audio-codec` | `aac` | Default audio codec (`aac`, `opus`, `mp3`) |
| `defaults.hw_encode` | `--hw` / `--no-hw` | `false` | Prefer hardware video encoding over software 2-pass |
| `defaults.hw_backend` | `--hw-backend` | `auto` | Hardware backend (`auto`, `nvenc`, `vaapi`, `qsv`, `amf`, `vulkan`) |
| `defaults.strip_metadata` | `--keep-metadata` | `true` | Strip EXIF/GPS metadata while preserving color profiles |
| `defaults.archive_level` | `--level` | `6` | Default `.zip` / `.tar.gz` compression level (`0..=9`) |
| `defaults.max_extract_bytes` | `--max-size` | `4GiB` | Maximum unpacked bytes allowed during archive extraction |
| `defaults.image_quality_floor` | `--quality-floor` | `60` | Minimum JPEG/WebP quality (`1..=100`) before downscaling |
| `preview.max_height` | — | `720` | Preview playback vertical resolution cap (`0` for native) |
| `preview.max_fps` | — | `30` | Preview playback frame-rate cap |
| `preview.filmstrip_frames` | — | `24` | Number of timeline filmstrip thumbnails |
| `preview.waveform_buckets` | — | `600` | Number of timeline waveform amplitude buckets |
| `preview.volume` | — | `1.0` | Initial preview audio volume (`0.0..=2.0`) |
| `preview.loop_trim` | — | `true` | Loop preview playback inside the active trim window |
| `presets.<name>` | `--preset` | `discord` (10MB), `discord-20mb` (20MB), `discord-nitro` (50MB) | Named target-size and codec presets |

## Development

* `make run ARGS="..."`: run debug build with optional arguments.
* `make test`: run unit, doc, integration, headless lavapipe GUI, and `--no-default-features` tests.
* `make lint`: run `clippy` with `-D warnings` for both default and `--no-default-features` builds.
* `make fmt`: format all Rust source files with `cargo fmt`.
* `make fmt-check` checks formatting without modifying files.
* `make vuln` audits `Cargo.lock` against RustSec (requires `cargo-audit`).
* `make ci` runs the format check, Clippy, tests, and audit.
* `make build`: build the release binary (`make build-cli` for headless CLI-only).
* `make clean`: remove build artifacts.

The audit reports the unmaintained `paste` macro crate. It appears in the lockfile
through `image`'s optional AVIF encoder. The features used by clamp omit that
encoder. RustSec lists no fixed release. [RUSTSEC-2024-0436](https://rustsec.org/advisories/RUSTSEC-2024-0436.html)

## Contributing

Fork the repository and open a pull request.

## License

MIT. See [LICENSE](LICENSE).

## Author

Chad Humphries | [Website](https://grunclepug.com/) | [GitHub](https://github.com/GrunclePug) | [More projects](https://github.com/GrunclePug?tab=repositories)
