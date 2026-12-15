//! Run the host image preprocessing as `usmith-serve` does and write every output to files, for
//! `tests/test_vision_preprocess.py` to compare against the HF processor and `usmith.models.vision`.
//!
//!   vision_preprocess image <png-or-jpeg> <out-dir>
//!   vision_preprocess raw <rgb8-file> <height> <width> <out-dir>
//!   vision_preprocess resize <rgb8-file> <height> <width> <out-height> <out-width> <out-file>
//!   vision_preprocess smart <sizes-file>
//!
//! `image` and `raw` write `decoded.u8` (RGB8 after decode, HWC), `pixels.f32` ([n, patch_dim]),
//! `pos_idx.i32` / `pos_w.f32` ([n, 4]), `cos.f32` / `sin.f32` ([n, head_dim]), all little endian, and
//! `meta.json`. `resize` writes the resized RGB8 only. `smart` reads `height width` lines and prints
//! the `smart_resize` result of each (or `error`) with the qwen4 factor and pixel bounds.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::json;
use usmith_serve::vision::{self, Rgb, VisionCfg};

fn le<T: Copy>(v: &[T], to: fn(T) -> [u8; 4]) -> Vec<u8> {
    v.iter().flat_map(|&x| to(x)).collect()
}

fn read_raw(path: &str, h: &str, w: &str) -> Result<Rgb> {
    let (height, width): (usize, usize) = (h.parse()?, w.parse()?);
    let data = fs::read(path).with_context(|| format!("reading {path}"))?;
    if data.len() != height * width * 3 {
        bail!("{path}: {} bytes, expected {height}x{width}x3", data.len());
    }
    Ok(Rgb { width, height, data })
}

fn write_all(img: &Rgb, out: &Path) -> Result<()> {
    let cfg = VisionCfg::qwen4();
    fs::create_dir_all(out)?;
    fs::write(out.join("decoded.u8"), &img.data)?;
    let p = vision::preprocess(img, &cfg)?;
    fs::write(out.join("pixels.f32"), le(&p.pixels, f32::to_le_bytes))?;
    let (idx, w) = vision::pos_taps(&cfg, p.grid_h, p.grid_w);
    fs::write(out.join("pos_idx.i32"), le(&idx, i32::to_le_bytes))?;
    fs::write(out.join("pos_w.f32"), le(&w, f32::to_le_bytes))?;
    let (cos, sin) = vision::rope_cos_sin(&cfg, p.grid_h, p.grid_w);
    fs::write(out.join("cos.f32"), le(&cos, f32::to_le_bytes))?;
    fs::write(out.join("sin.f32"), le(&sin, f32::to_le_bytes))?;
    let meta = json!({
        "height": img.height, "width": img.width,
        "grid_thw": [p.grid_t, p.grid_h, p.grid_w],
        "n": p.n(), "tokens": p.tokens(cfg.merge),
        "patch_dim": cfg.patch_dim(), "head_dim": cfg.head_dim,
    });
    fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["image", file, out] => {
            let bytes = fs::read(file).with_context(|| format!("reading {file}"))?;
            write_all(&vision::decode_image(&bytes)?, &PathBuf::from(out))
        }
        ["raw", file, h, w, out] => write_all(&read_raw(file, h, w)?, &PathBuf::from(out)),
        ["resize", file, h, w, oh, ow, out] => {
            let r = vision::resize_bicubic(&read_raw(file, h, w)?, oh.parse()?, ow.parse()?);
            Ok(fs::write(out, &r.data)?)
        }
        ["smart", file] => {
            let cfg = VisionCfg::qwen4();
            for line in fs::read_to_string(file)?.lines().filter(|l| !l.trim().is_empty()) {
                let v: Vec<usize> = line.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
                let (h, w) = (v[0], v[1]);
                match vision::smart_resize(h, w, cfg.patch * cfg.merge, cfg.min_pixels, cfg.max_pixels) {
                    Ok((rh, rw)) => println!("{rh} {rw}"),
                    Err(_) => println!("error"),
                }
            }
            Ok(())
        }
        _ => bail!(
            "usage: vision_preprocess image <file> <out-dir> | raw <file> <h> <w> <out-dir> | resize <file> <h> <w> <oh> <ow> <out> | smart <file>"
        ),
    }
}
