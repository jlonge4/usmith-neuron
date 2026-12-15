//! Host image preprocessing for the Qwen-VL vision encoder: image bytes to the encoder's step inputs.
//!
//! Same result, bit for bit, as HF `transformers.models.qwen2_vl.Qwen2VLImageProcessor` (5.27.1, the
//! torchvision backend, torch 2.15 on CPU) fed a PIL image, with the checkpoint kwargs (size
//! {shortest_edge: min_pixels, longest_edge: max_pixels}, BICUBIC, rescale 1/255, normalize):
//!
//! * decode: PIL `Image.open` then HF `convert_to_rgb`. An image with an alpha band or a PNG
//!   transparency entry is composited onto opaque white with PIL `Image.alpha_composite` (its integer
//!   formula, below), not just stripped of alpha. 16-bit PNGs follow PIL: RGB(A) keeps the high byte,
//!   gray (`I;16`) is clipped to 255. EXIF orientation is not applied (neither does PIL `Image.open`).
//! * [`smart_resize`]: HF `smart_resize` with factor `patch * merge`. Python `round` rounds half to even.
//! * [`resize_bicubic`]: torch's native uint8 antialiased bicubic (`_upsample_bicubic2d_aa`, which
//!   torchvision uses for uint8 CPU tensors, no float cast): per axis, double weights of the cubic
//!   filter with a = -0.5 stretched by the scale when downsampling, normalized, scaled to int16 with the
//!   largest precision that keeps the largest weight under 2^15; integer sums with a +0.5 bias, shift,
//!   clamp to [0, 255]. Width first, then height, into uint8; an unchanged axis is skipped.
//! * rescale and normalize fused: mean and std times 255, then `(x - mean) / std` in fp32.
//! * patchify: patches in spatial-merge-block order `(grid_h/m, grid_w/m, m, m)`, each patch
//!   `(C, T, P, P)` with the single frame repeated `T` times.
//!
//! [`pos_taps`] and [`rope_cos_sin`] are `usmith.models.vision.pos_taps` / `rope_cos_sin` (float64 math,
//! cast to fp32 at the end).

use std::io::Cursor;

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use image::{DynamicImage, ImageFormat, ImageReader};

/// Vision preprocessing and position constants of one checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionCfg {
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub in_channels: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// `sqrt(num_position_embeddings)`: side of the learned position grid.
    pub grid_side: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
}

impl VisionCfg {
    pub fn qwen4() -> Self {
        Self {
            patch: 16,
            temporal: 2,
            merge: 2,
            in_channels: 3,
            min_pixels: 65536,
            max_pixels: 16777216,
            mean: [0.5; 3],
            std: [0.5; 3],
            grid_side: 48,
            head_dim: 72,
            rope_theta: 10000.0,
        }
    }

    /// `C * T * P * P`: values per patch.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal * self.patch * self.patch
    }
}

/// An 8-bit RGB image, rows top to bottom, `[height, width, 3]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// `"data:image/<fmt>;base64,<payload>"` to the raw image bytes. Anything else is an error.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>> {
    let rest = url
        .strip_prefix("data:")
        .context("image url: only data: urls are supported")?;
    let (header, payload) = rest.split_once(',').context("image data url: missing ','")?;
    let mut parts = header.split(';');
    let media = parts.next().unwrap_or("");
    let subtype = media
        .strip_prefix("image/")
        .with_context(|| format!("image data url: not an image type: {media:?}"))?;
    ensure!(!subtype.is_empty(), "image data url: empty image subtype");
    let params: Vec<&str> = parts.collect();
    ensure!(
        params.last() == Some(&"base64"),
        "image data url: only base64 payloads are supported"
    );
    let payload: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(payload.as_bytes())
        .context("image data url: bad base64")
}

/// PIL `Image.alpha_composite(white, rgba)` for one 8-bit channel value `c` with alpha `a`
/// (libImaging/AlphaComposite.c, PRECISION_BITS 7, destination alpha 255).
fn over_white(c: u8, a: u8) -> u8 {
    if a == 0 {
        return 255;
    }
    const PREC: u32 = 7;
    let (c, a) = (c as u32, a as u32);
    let blend = 255 * (255 - a);
    let outa255 = a * 255 + blend;
    let coef1 = a * 255 * 255 * (1 << PREC) / outa255;
    let coef2 = 255 * (1 << PREC) - coef1;
    let tmp = c * coef1 + 255 * coef2 + (0x80 << PREC);
    ((((tmp >> 8) + tmp) >> 8) >> PREC) as u8
}

/// Gray, gray+alpha, RGB or RGBA samples (already 8-bit) to RGB, alpha composited onto white.
fn to_rgb(width: usize, height: usize, channels: usize, s: &[u8]) -> Rgb {
    let n = width * height;
    let mut data = Vec::with_capacity(n * 3);
    for p in s.chunks_exact(channels).take(n) {
        match channels {
            1 => data.extend_from_slice(&[p[0]; 3]),
            2 => data.extend_from_slice(&[over_white(p[0], p[1]); 3]),
            3 => data.extend_from_slice(p),
            _ => data.extend(p[..3].iter().map(|&c| over_white(c, p[3]))),
        }
    }
    Rgb { width, height, data }
}

/// JPEG bytes to RGB8 through libjpeg-turbo with the settings PIL uses (`JpegDecode.c`): accurate integer
/// IDCT (`JDCT_ISLOW`) and fancy upsampling, output RGB; grayscale is replicated to RGB, as PIL's
/// `convert("RGB")` of mode `L`. CMYK / YCCK and 12-bit JPEGs are rejected.
pub fn decode_jpeg(bytes: &[u8]) -> Result<Rgb> {
    use std::ffi::{CStr, c_int};
    use turbojpeg_sys as tj;

    struct Handle(tj::tjhandle);
    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { tj::tj3Destroy(self.0) }
        }
    }
    let h = Handle(unsafe { tj::tj3Init(tj::TJINIT_TJINIT_DECOMPRESS as c_int) });
    ensure!(!h.0.is_null(), "libjpeg-turbo: tj3Init failed");
    let err = |what: &str| {
        let m = unsafe { CStr::from_ptr(tj::tj3GetErrorStr(h.0)) };
        anyhow::anyhow!("decoding JPEG ({what}): {}", m.to_string_lossy())
    };
    if unsafe { tj::tj3DecompressHeader(h.0, bytes.as_ptr(), bytes.len() as _) } != 0 {
        return Err(err("header"));
    }
    let get = |p: tj::TJPARAM| unsafe { tj::tj3Get(h.0, p as c_int) };
    let (width, height) = (get(tj::TJPARAM_TJPARAM_JPEGWIDTH), get(tj::TJPARAM_TJPARAM_JPEGHEIGHT));
    ensure!(width > 0 && height > 0, "JPEG without a size");
    let cs = get(tj::TJPARAM_TJPARAM_COLORSPACE);
    ensure!(
        cs != tj::TJCS_TJCS_CMYK as c_int && cs != tj::TJCS_TJCS_YCCK as c_int,
        "CMYK JPEGs are not supported"
    );
    ensure!(
        get(tj::TJPARAM_TJPARAM_PRECISION) == 8,
        "only 8-bit JPEGs are supported"
    );
    // defaults, set explicitly: fancy upsampling and the accurate IDCT
    for p in [tj::TJPARAM_TJPARAM_FASTUPSAMPLE, tj::TJPARAM_TJPARAM_FASTDCT] {
        if unsafe { tj::tj3Set(h.0, p as c_int, 0) } != 0 {
            return Err(err("set"));
        }
    }
    let (w, hh) = (width as usize, height as usize);
    let mut data = vec![0u8; w * hh * 3];
    let rc = unsafe {
        tj::tj3Decompress8(
            h.0,
            bytes.as_ptr(),
            bytes.len() as _,
            data.as_mut_ptr(),
            (w * 3) as c_int,
            tj::TJPF_TJPF_RGB,
        )
    };
    if rc != 0 {
        return Err(err("data"));
    }
    Ok(Rgb {
        width: w,
        height: hh,
        data,
    })
}

/// PNG or JPEG bytes to RGB8, as HF does for a PIL image: `Image.open(...)` then `convert_to_rgb`.
pub fn decode_image(bytes: &[u8]) -> Result<Rgb> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("reading image header")?;
    match reader.format() {
        Some(ImageFormat::Png) => {}
        Some(ImageFormat::Jpeg) => return decode_jpeg(bytes),
        f => bail!("unsupported image format {f:?} (PNG or JPEG only)"),
    }
    let img = reader.decode().context("decoding image")?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let hi = |v: &[u16]| v.iter().map(|&x| (x >> 8) as u8).collect::<Vec<u8>>();
    Ok(match &img {
        DynamicImage::ImageLuma8(b) => to_rgb(w, h, 1, b.as_raw()),
        DynamicImage::ImageLumaA8(b) => to_rgb(w, h, 2, b.as_raw()),
        DynamicImage::ImageRgb8(b) => to_rgb(w, h, 3, b.as_raw()),
        DynamicImage::ImageRgba8(b) => to_rgb(w, h, 4, b.as_raw()),
        // PIL opens 16-bit gray as `I;16`; convert("RGB") clips it to 255
        DynamicImage::ImageLuma16(b) => {
            let s: Vec<u8> = b.as_raw().iter().map(|&x| x.min(255) as u8).collect();
            to_rgb(w, h, 1, &s)
        }
        // PIL opens 16-bit gray+alpha and RGB(A) as 8-bit modes from the high byte
        DynamicImage::ImageLumaA16(b) => to_rgb(w, h, 2, &hi(b.as_raw())),
        DynamicImage::ImageRgb16(b) => to_rgb(w, h, 3, &hi(b.as_raw())),
        DynamicImage::ImageRgba16(b) => to_rgb(w, h, 4, &hi(b.as_raw())),
        other => bail!("unsupported pixel type {:?}", other.color()),
    })
}

/// HF `smart_resize`: the `(height, width)` nearest the input that are multiples of `factor` with
/// `min_pixels <= h * w <= max_pixels` (except where the rounding pushes past them, as in HF).
pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    ensure!(
        h > 0 && w > 0 && factor > 0,
        "smart_resize: empty image {h}x{w} or factor {factor}"
    );
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    let ratio = hf.max(wf) / hf.min(wf);
    ensure!(
        ratio <= 200.0,
        "absolute aspect ratio must be smaller than 200, got {ratio}"
    );
    let mut h_bar = (hf / f).round_ties_even() as usize * factor;
    let mut w_bar = (wf / f).round_ties_even() as usize * factor;
    let area = (h * w) as f64;
    if h_bar * w_bar > max_pixels {
        let beta = (area / max_pixels as f64).sqrt();
        h_bar = factor.max((hf / beta / f).floor() as usize * factor);
        w_bar = factor.max((wf / beta / f).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / area).sqrt();
        h_bar = (hf * beta / f).ceil() as usize * factor;
        w_bar = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// torch `HelperInterpCubic::aa_filter<double, true>`: Keys cubic, a = -0.5.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// One axis of torch's uint8 antialiased resampling: for each output index the first input index, the
/// tap count and `taps` int16 weights, plus the weight precision in bits
/// (`_compute_index_ranges_int16_weights`, `_compute_indices_min_size_weights_aa`).
struct Taps {
    start: Vec<usize>,
    size: Vec<usize>,
    taps: usize,
    weights: Vec<i16>,
    precision: u32,
}

fn aa_taps(in_size: usize, out_size: usize) -> Taps {
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let taps = support.ceil() as usize * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let (mut start, mut size) = (Vec::with_capacity(out_size), Vec::with_capacity(out_size));
    let mut w = vec![0f64; out_size * taps];
    let mut wt_max = 0f64;
    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let xsize = xsize.clamp(0, taps as i64) as usize;
        let row = &mut w[i * taps..i * taps + xsize];
        let mut total = 0f64;
        for (j, v) in row.iter_mut().enumerate() {
            *v = cubic(((j as i64 + xmin) as f64 - center + 0.5) * invscale);
            total += *v;
        }
        if total != 0.0 {
            for v in row.iter_mut() {
                *v /= total;
                wt_max = wt_max.max(*v);
            }
        }
        start.push(xmin as usize);
        size.push(xsize);
    }
    let mut precision = 0u32;
    while precision < 22 {
        if (0.5 + wt_max * (1u32 << (precision + 1)) as f64) as i32 >= 1 << 15 {
            break;
        }
        precision += 1;
    }
    let s = (1u32 << precision) as f64;
    let weights = w
        .iter()
        .map(|&x| {
            let v = x * s;
            (if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 }) as i16
        })
        .collect();
    Taps {
        start,
        size,
        taps,
        weights,
        precision,
    }
}

/// Resample `[outer, len, inner]` u8 along `len` to `[outer, out_len, inner]`.
fn resample_axis(src: &[u8], outer: usize, len: usize, inner: usize, out_len: usize) -> Vec<u8> {
    let t = aa_taps(len, out_len);
    let bias = 1i32 << (t.precision - 1);
    let mut out = vec![0u8; outer * out_len * inner];
    for o in 0..outer {
        let s = &src[o * len * inner..(o + 1) * len * inner];
        let d = &mut out[o * out_len * inner..(o + 1) * out_len * inner];
        for i in 0..out_len {
            let w = &t.weights[i * t.taps..i * t.taps + t.size[i]];
            for k in 0..inner {
                let mut acc = bias;
                for (j, &wj) in w.iter().enumerate() {
                    acc += s[(t.start[i] + j) * inner + k] as i32 * wj as i32;
                }
                d[i * inner + k] = (acc >> t.precision).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// torch uint8 antialiased bicubic resize (what torchvision `resize` runs on a uint8 CPU tensor).
pub fn resize_bicubic(img: &Rgb, out_h: usize, out_w: usize) -> Rgb {
    let (h, w) = (img.height, img.width);
    let mut data = img.data.clone();
    if out_w != w {
        data = resample_axis(&data, h, w, 3, out_w);
    }
    if out_h != h {
        data = resample_axis(&data, 1, h, out_w * 3, out_h);
    }
    Rgb {
        width: out_w,
        height: out_h,
        data,
    }
}

/// Encoder input patches of one image.
#[derive(Clone, Debug, PartialEq)]
pub struct Patches {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// `[grid_t * grid_h * grid_w, patch_dim]`, row major, merge-block order.
    pub pixels: Vec<f32>,
}

impl Patches {
    pub fn n(&self) -> usize {
        self.grid_t * self.grid_h * self.grid_w
    }

    /// Text tokens the image takes after the patch merger.
    pub fn tokens(&self, merge: usize) -> usize {
        self.n() / (merge * merge)
    }
}

/// Resize, rescale, normalize and patchify one image, as `Qwen2VLImageProcessor`.
pub fn preprocess(img: &Rgb, cfg: &VisionCfg) -> Result<Patches> {
    ensure!(
        cfg.in_channels == 3,
        "preprocess: {} input channels, only RGB is supported",
        cfg.in_channels
    );
    ensure!(
        img.data.len() == img.width * img.height * 3,
        "preprocess: pixel buffer size does not match"
    );
    let (p, m) = (cfg.patch, cfg.merge);
    let (rh, rw) = smart_resize(img.height, img.width, p * m, cfg.min_pixels, cfg.max_pixels)?;
    let resized;
    let img = if (rh, rw) == (img.height, img.width) {
        img
    } else {
        resized = resize_bicubic(img, rh, rw);
        &resized
    };
    // HF fuses rescale into normalize: mean / rescale_factor and std / rescale_factor (fp32 tensors)
    let inv = (1.0f64 / (1.0f64 / 255.0)) as f32;
    let mean: [f32; 3] = std::array::from_fn(|c| cfg.mean[c] * inv);
    let std: [f32; 3] = std::array::from_fn(|c| cfg.std[c] * inv);
    let (gh, gw) = (rh / p, rw / p);
    let dim = cfg.patch_dim();
    let mut pixels = Vec::with_capacity(gh * gw * dim);
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    let (y0, x0) = ((bh * m + mh) * p, (bw * m + mw) * p);
                    for c in 0..3 {
                        for _ in 0..cfg.temporal {
                            for y in y0..y0 + p {
                                let row = &img.data[(y * rw + x0) * 3..(y * rw + x0 + p) * 3];
                                pixels.extend(
                                    row.as_chunks::<3>()
                                        .0
                                        .iter()
                                        .map(|px| (px[c] as f32 - mean[c]) / std[c]),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches {
        grid_t: 1,
        grid_h: gh,
        grid_w: gw,
        pixels,
    })
}

/// `usmith.models.vision.merge_order`: (row, col) of each patch in merge-block order.
fn merge_order(grid_h: usize, grid_w: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(grid_h * grid_w);
    for bh in 0..grid_h / merge {
        for bw in 0..grid_w / merge {
            for mh in 0..merge {
                for mw in 0..merge {
                    v.push((bh * merge + mh, bw * merge + mw));
                }
            }
        }
    }
    v
}

/// Bilinear (align corners) taps of each patch into the learned position grid: idx and weights
/// `[n, 4]` each, = `usmith.models.vision.pos_taps`.
pub fn pos_taps(cfg: &VisionCfg, grid_h: usize, grid_w: usize) -> (Vec<i32>, Vec<f32>) {
    let side = cfg.grid_side;
    let axis = |i: usize, size: usize| {
        let src = (i * (side - 1)) as f64 / (size.max(2) - 1) as f64;
        let lo = src.floor();
        let t = src - lo;
        let lo = lo as usize;
        ([lo, (lo + 1).min(side - 1)], [1.0 - t, t])
    };
    let order = merge_order(grid_h, grid_w, cfg.merge);
    let (mut idx, mut w) = (Vec::with_capacity(order.len() * 4), Vec::with_capacity(order.len() * 4));
    for (r, c) in order {
        let ((hi, hw), (wi, ww)) = (axis(r, grid_h), axis(c, grid_w));
        for a in 0..2 {
            for b in 0..2 {
                idx.push((hi[a] * side + wi[b]) as i32);
                w.push((hw[a] * ww[b]) as f32);
            }
        }
    }
    (idx, w)
}

/// Axial 2D RoPE tables `[n, head_dim]` (cos, sin), = `usmith.models.vision.rope_cos_sin`.
pub fn rope_cos_sin(cfg: &VisionCfg, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
    let half = cfg.head_dim / 2;
    let inv: Vec<f64> = (0..half)
        .step_by(2)
        .map(|k| 1.0 / cfg.rope_theta.powf(k as f64 / half as f64))
        .collect();
    let order = merge_order(grid_h, grid_w, cfg.merge);
    let (mut cos, mut sin) = (Vec::with_capacity(order.len() * cfg.head_dim), Vec::new());
    sin.reserve(order.len() * cfg.head_dim);
    for (r, c) in order {
        let f: Vec<f64> = inv
            .iter()
            .map(|&v| r as f64 * v)
            .chain(inv.iter().map(|&v| c as f64 * v))
            .collect();
        for _ in 0..2 {
            cos.extend(f.iter().map(|x| x.cos() as f32));
            sin.extend(f.iter().map(|x| x.sin() as f32));
        }
    }
    (cos, sin)
}

/// fp32 to bf16 bits, round to nearest even (NaN stays a quiet NaN), as ml_dtypes and torch.
pub fn to_bf16_bits(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|v| {
            let b = v.to_bits();
            if v.is_nan() {
                ((b >> 16) | 0x40) as u16
            } else {
                (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: usize = 32;
    const MIN: usize = 65536;
    const MAX: usize = 16777216;

    #[test]
    fn smart_resize_cases() {
        // exact multiples stay
        assert_eq!(smart_resize(448, 448, F, MIN, MAX).unwrap(), (448, 448));
        assert_eq!(smart_resize(480, 640, F, MIN, MAX).unwrap(), (480, 640));
        // half to even: 48 / 32 = 1.5 -> 2, 80 / 32 = 2.5 -> 2, 112 / 32 = 3.5 -> 4 (area still >= MIN below)
        assert_eq!(smart_resize(1040, 1040, F, MIN, MAX).unwrap(), (1024, 1024)); // 32.5 -> 32
        assert_eq!(smart_resize(1072, 1072, F, MIN, MAX).unwrap(), (1088, 1088)); // 33.5 -> 34
        assert_eq!(smart_resize(1040, 1072, F, 0, MAX).unwrap(), (1024, 1088));
        assert_eq!(smart_resize(48, 80, F, 0, MAX).unwrap(), (64, 64));
        assert_eq!(smart_resize(112, 112, F, 0, MAX).unwrap(), (128, 128));
        // upscale past min_pixels: 200x300 rounds to 192x288 = 55296 < 65536
        let (h, w) = smart_resize(200, 300, F, MIN, MAX).unwrap();
        assert_eq!((h, w), (224, 320));
        assert!(h * w >= MIN && h % F == 0 && w % F == 0);
        // downscale past max_pixels
        let (h, w) = smart_resize(6000, 8000, F, MIN, MAX).unwrap();
        assert_eq!((h, w), (3520, 4704));
        assert!(h * w <= MAX && h % F == 0 && w % F == 0);
        // a side that rounds to 0 goes through the min branch
        assert_eq!(smart_resize(10, 1000, F, MIN, MAX).unwrap(), (32, 2560));
        // aspect ratio: 200 is allowed, above is rejected
        assert!(smart_resize(10, 2000, F, MIN, MAX).is_ok());
        assert!(smart_resize(10, 2001, F, MIN, MAX).is_err());
        assert!(smart_resize(3000, 14, F, MIN, MAX).is_err());
        assert!(smart_resize(0, 14, F, MIN, MAX).is_err());
    }

    #[test]
    fn patch_order_tiny() {
        // 4x4 image, patch 1, merge 2, temporal 2: grid 4x4, merge blocks of 2x2
        let cfg = VisionCfg {
            patch: 1,
            min_pixels: 0,
            mean: [0.0; 3],
            std: [1.0 / 255.0; 3],
            ..VisionCfg::qwen4()
        };
        let (w, h) = (4, 4);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[(10 * y + x) as u8, 100 + (10 * y + x) as u8, 200]);
            }
        }
        let p = preprocess(
            &Rgb {
                width: w,
                height: h,
                data,
            },
            &cfg,
        )
        .unwrap();
        assert_eq!((p.grid_t, p.grid_h, p.grid_w, p.n(), p.tokens(2)), (1, 4, 4, 16, 4));
        assert_eq!(cfg.patch_dim(), 6);
        assert_eq!(p.pixels.len(), 16 * 6);
        // with mean 0 and std 1/255 the value is the byte back (times 255 / 255)
        let rows: Vec<Vec<u8>> = p
            .pixels
            .chunks(6)
            .map(|r| r.iter().map(|v| v.round() as u8).collect())
            .collect();
        let order = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 0)];
        for (k, (y, x)) in order.iter().enumerate() {
            let v = (10 * y + x) as u8;
            assert_eq!(rows[k], vec![v, v, 100 + v, 100 + v, 200, 200], "patch {k}");
        }
        assert_eq!(merge_order(4, 4, 2)[..9], order);
    }

    #[test]
    fn patch_layout_c_t_p_p() {
        // one 2x2 patch, merge 1: the patch row is (C, T, P, P)
        let cfg = VisionCfg {
            patch: 2,
            merge: 1,
            min_pixels: 0,
            mean: [0.0; 3],
            std: [1.0 / 255.0; 3],
            ..VisionCfg::qwen4()
        };
        let data: Vec<u8> = (0..12).collect();
        let p = preprocess(
            &Rgb {
                width: 2,
                height: 2,
                data,
            },
            &cfg,
        )
        .unwrap();
        let got: Vec<u8> = p.pixels.iter().map(|v| v.round() as u8).collect();
        let c = |k: u8| [k, k + 3, k + 6, k + 9];
        let want: Vec<u8> = [c(0), c(0), c(1), c(1), c(2), c(2)].concat();
        assert_eq!(got, want);
    }

    #[test]
    fn normalize_values() {
        let cfg = VisionCfg {
            patch: 1,
            merge: 1,
            min_pixels: 0,
            ..VisionCfg::qwen4()
        };
        let p = preprocess(
            &Rgb {
                width: 1,
                height: 1,
                data: vec![0, 255, 128],
            },
            &cfg,
        )
        .unwrap();
        assert_eq!(p.pixels, vec![-1.0, -1.0, 1.0, 1.0, 0.5 / 127.5, 0.5 / 127.5]);
    }

    #[test]
    fn resize_identity_and_constant() {
        let img = Rgb {
            width: 5,
            height: 3,
            data: (0..45).map(|i| (i * 5) as u8).collect(),
        };
        assert_eq!(resize_bicubic(&img, 3, 5), img);
        let flat = Rgb {
            width: 7,
            height: 9,
            data: vec![77; 7 * 9 * 3],
        };
        for (oh, ow) in [(4, 3), (20, 30), (9, 2), (1, 1)] {
            let r = resize_bicubic(&flat, oh, ow);
            assert_eq!((r.height, r.width), (oh, ow));
            assert!(r.data.iter().all(|&v| v == 77), "{oh}x{ow}");
        }
    }

    #[test]
    fn alpha_composite_white() {
        assert_eq!(over_white(10, 255), 10);
        assert_eq!(over_white(10, 0), 255);
        assert_eq!(over_white(0, 128), 127);
        assert_eq!(over_white(200, 1), 255);
    }

    #[test]
    fn data_urls() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG abc");
        assert_eq!(
            decode_data_url(&format!("data:image/png;base64,{b64}")).unwrap(),
            b"\x89PNG abc"
        );
        assert_eq!(
            decode_data_url(&format!("data:image/jpeg;base64,{b64}")).unwrap(),
            b"\x89PNG abc"
        );
        assert!(decode_data_url(&format!("data:image/png,{b64}")).is_err());
        assert!(decode_data_url(&format!("data:text/plain;base64,{b64}")).is_err());
        assert!(decode_data_url(&format!("data:;base64,{b64}")).is_err());
        assert!(decode_data_url("https://example.com/a.png").is_err());
        assert!(decode_data_url("data:image/png;base64").is_err());
        assert!(decode_data_url("data:image/png;base64,!!!").is_err());
    }

    #[test]
    fn decode_rejects_other_formats() {
        assert!(decode_image(b"GIF89a....").is_err());
        assert!(decode_image(b"").is_err());
    }

    #[test]
    fn bf16_rounding() {
        let bits = |v: f32| to_bf16_bits(&[v])[0];
        assert_eq!(bits(1.0), 0x3f80);
        assert_eq!(bits(-2.0), 0xc000);
        // halfway cases round to even
        assert_eq!(bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bits(f32::from_bits(0x3f81_8000)), 0x3f82);
        // above and below halfway
        assert_eq!(bits(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bits(f32::from_bits(0x3f80_7fff)), 0x3f80);
        // overflow to inf, inf and nan
        assert_eq!(bits(f32::from_bits(0x7f7f_ffff)), 0x7f80);
        assert_eq!(bits(f32::INFINITY), 0x7f80);
        assert_eq!(bits(f32::NEG_INFINITY), 0xff80);
        assert_eq!(bits(f32::NAN) & 0x7fc0, 0x7fc0);
        assert_eq!(bits(-0.0), 0x8000);
    }

    #[test]
    fn pos_taps_and_rope_shapes() {
        let cfg = VisionCfg::qwen4();
        let (idx, w) = pos_taps(&cfg, 4, 6);
        assert_eq!((idx.len(), w.len()), (96, 96));
        // first patch is (0, 0): all weight on grid cell 0
        assert_eq!(&idx[..4], &[0, 1, 48, 49]);
        assert_eq!(&w[..4], &[1.0, 0.0, 0.0, 0.0]);
        for k in 0..24 {
            let s: f32 = w[4 * k..4 * k + 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        let (c, s) = rope_cos_sin(&cfg, 4, 6);
        assert_eq!((c.len(), s.len()), (24 * 72, 24 * 72));
        assert!(c[..72].iter().all(|&v| v == 1.0) && s[..72].iter().all(|&v| v == 0.0));
    }
}
