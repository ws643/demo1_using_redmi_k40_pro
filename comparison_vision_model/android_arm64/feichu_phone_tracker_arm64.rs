use std::collections::VecDeque;
use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Clone)]
struct RgbImage {
    w: usize,
    h: usize,
    data: Vec<u8>, // RGBRGB...
}

#[derive(Clone, Copy, Debug)]
struct RectI {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl RectI {
    fn clamp_to(&self, w: i32, h: i32) -> RectI {
        let x1 = self.x.max(0).min((w - 8).max(0));
        let y1 = self.y.max(0).min((h - 8).max(0));
        let rw = self.w.max(8).min(w - x1);
        let rh = self.h.max(8).min(h - y1);
        RectI { x: x1, y: y1, w: rw, h: rh }
    }
    fn iou(&self, o: &RectI) -> f32 {
        let ax2 = self.x + self.w;
        let ay2 = self.y + self.h;
        let bx2 = o.x + o.w;
        let by2 = o.y + o.h;
        let ix1 = self.x.max(o.x);
        let iy1 = self.y.max(o.y);
        let ix2 = ax2.min(bx2);
        let iy2 = ay2.min(by2);
        let iw = (ix2 - ix1).max(0) as f32;
        let ih = (iy2 - iy1).max(0) as f32;
        let inter = iw * ih;
        let union = (self.w * self.h + o.w * o.h) as f32 - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }
}

fn read_ppm_p6(path: &Path) -> Result<RgbImage, String> {
    let mut f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() < 16 || &buf[0..2] != b"P6" {
        return Err("Not a P6 PPM file".into());
    }
    let mut idx = 2;
    let mut tokens = Vec::new();
    while tokens.len() < 3 && idx < buf.len() {
        while idx < buf.len() && (buf[idx].is_ascii_whitespace() || buf[idx] == b'#') {
            if buf[idx] == b'#' {
                while idx < buf.len() && buf[idx] != b'\n' {
                    idx += 1;
                }
            } else {
                idx += 1;
            }
        }
        let start = idx;
        while idx < buf.len() && !buf[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx > start {
            let s = std::str::from_utf8(&buf[start..idx]).map_err(|e| e.to_string())?;
            tokens.push(s.parse::<usize>().map_err(|e| e.to_string())?);
        }
    }
    if tokens.len() < 3 {
        return Err("Incomplete PPM header".into());
    }
    idx += 1; // single whitespace after maxval (255)
    let (w, h) = (tokens[0], tokens[1]);
    let needed = w * h * 3;
    if buf.len() < idx + needed {
        return Err(format!("PPM truncated: have {}, need {}", buf.len() - idx, needed));
    }
    Ok(RgbImage { w, h, data: buf[idx..idx + needed].to_vec() })
}

// --- Minimalist IEEE CRC32 + Uncompressed ZIP (.npz) + NumPy v1.0 (.npy) ---
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn encode_npy_f32(shape: &[usize], vals: &[f32]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}", shape_str);
    let preamble_len = 10;
    while (preamble_len + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let hlen = dict.len() as u16;
    let mut out = Vec::with_capacity(10 + dict.len() + vals.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_npz(path: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<(), String> {
    let mut zip = Vec::new();
    let mut cd = Vec::new();
    let mut count = 0u16;
    for &(name, shape, vals) in tensors {
        let fname = if name.ends_with(".npy") { name.to_string() } else { format!("{}.npy", name) };
        let data = encode_npy_f32(shape, vals);
        let crc = crc32(&data);
        let size = data.len() as u32;
        let offset = zip.len() as u32;
        let nb = fname.as_bytes();
        let nlen = nb.len() as u16;

        // Local file header
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // store (no compression)
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&size.to_le_bytes());
        zip.extend_from_slice(&size.to_le_bytes());
        zip.extend_from_slice(&nlen.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(&data);

        // Central directory header
        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&nlen.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(nb);
        count += 1;
    }
    let cd_offset = zip.len() as u32;
    let cd_size = cd.len() as u32;
    zip.extend_from_slice(&cd);
    // EOCD
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());

    let mut f = File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?;
    f.write_all(&zip).map_err(|e| e.to_string())
}

fn parse_npy_bytes(npy: &[u8]) -> Option<Vec<f32>> {
    if npy.len() < 10 || &npy[0..6] != b"\x93NUMPY" {
        return None;
    }
    let major = npy[6];
    let (hlen, hstart) = if major == 1 {
        (u16::from_le_bytes([npy[8], npy[9]]) as usize, 10usize)
    } else {
        (u32::from_le_bytes([npy[8], npy[9], npy[10], npy[11]]) as usize, 12usize)
    };
    if npy.len() < hstart + hlen {
        return None;
    }
    let raw = &npy[hstart + hlen..];
    let mut vals = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some(vals)
}

fn read_npz_f32(path: &Path) -> Result<Vec<(String, Vec<f32>)>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() < 22 {
        return Err("NPZ too small".into());
    }
    // Locate EOCD (0x06054b50) from end of file
    let mut eocd = None;
    let min_off = buf.len().saturating_sub(65557);
    for i in (min_off..=buf.len() - 22).rev() {
        if u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) == 0x0605_4B50 {
            eocd = Some(i);
            break;
        }
    }
    let eocd_pos = eocd.ok_or("Missing ZIP EOCD in NPZ")?;
    let total_entries = u16::from_le_bytes([buf[eocd_pos + 10], buf[eocd_pos + 11]]) as usize;
    let mut cd_pos = u32::from_le_bytes([
        buf[eocd_pos + 16],
        buf[eocd_pos + 17],
        buf[eocd_pos + 18],
        buf[eocd_pos + 19],
    ]) as usize;

    let mut out = Vec::new();
    for _ in 0..total_entries {
        if cd_pos + 46 > buf.len() {
            break;
        }
        let sig = u32::from_le_bytes([buf[cd_pos], buf[cd_pos + 1], buf[cd_pos + 2], buf[cd_pos + 3]]);
        if sig != 0x0201_4B50 {
            break;
        }
        let method = u16::from_le_bytes([buf[cd_pos + 10], buf[cd_pos + 11]]);
        let csize = u32::from_le_bytes([buf[cd_pos + 20], buf[cd_pos + 21], buf[cd_pos + 22], buf[cd_pos + 23]]) as usize;
        let nlen = u16::from_le_bytes([buf[cd_pos + 28], buf[cd_pos + 29]]) as usize;
        let elen = u16::from_le_bytes([buf[cd_pos + 30], buf[cd_pos + 31]]) as usize;
        let clen = u16::from_le_bytes([buf[cd_pos + 32], buf[cd_pos + 33]]) as usize;
        let lhdr = u32::from_le_bytes([buf[cd_pos + 42], buf[cd_pos + 43], buf[cd_pos + 44], buf[cd_pos + 45]]) as usize;
        let name = String::from_utf8_lossy(&buf[cd_pos + 46..cd_pos + 46 + nlen]).to_string();
        cd_pos += 46 + nlen + elen + clen;

        let npy_bytes: Vec<u8> = if method == 0 && lhdr + 30 <= buf.len() {
            let lnlen = u16::from_le_bytes([buf[lhdr + 26], buf[lhdr + 27]]) as usize;
            let lelen = u16::from_le_bytes([buf[lhdr + 28], buf[lhdr + 29]]) as usize;
            let dstart = lhdr + 30 + lnlen + lelen;
            buf[dstart..dstart + csize].to_vec()
        } else {
            let u = Command::new("unzip")
                .arg("-p")
                .arg(path)
                .arg(&name)
                .output()
                .map_err(|e| format!("unzip {}: {}", name, e))?;
            u.stdout
        };
        if let Some(vals) = parse_npy_bytes(&npy_bytes) {
            out.push((name.trim_end_matches(".npy").to_string(), vals));
        }
    }
    Ok(out)
}

// Sample RGB crop -> model_sz x model_sz with ImageNet RGB normalization NCHW [1, 3, model_sz, model_sz] for VitTrack
fn sample_subwindow_vit_rgb_imagenet_nchw(
    img: &RgbImage,
    cx: f32,
    cy: f32,
    original_sz: i32,
    model_sz: usize,
    avg_rgb: [f32; 3],
) -> Vec<f32> {
    let c = (original_sz as f32 + 1.0) * 0.5;
    let xmin = (cx - c + 0.5).floor() as i32;
    let ymin = (cy - c + 0.5).floor() as i32;
    let scale = original_sz as f32 / model_sz as f32;
    let mean = [0.485f32, 0.456, 0.406];
    let stdv = [0.229f32, 0.224, 0.225];
    let mut tensor = vec![0.0f32; 3 * model_sz * model_sz];
    let plane = model_sz * model_sz;
    for oy in 0..model_sz {
        let sy = ymin as f32 + (oy as f32 + 0.5) * scale - 0.5;
        let iy = sy.round() as i32;
        for ox in 0..model_sz {
            let sx = xmin as f32 + (ox as f32 + 0.5) * scale - 0.5;
            let ix = sx.round() as i32;
            let (r, g, b) = if ix >= 0 && ix < img.w as i32 && iy >= 0 && iy < img.h as i32 {
                let off = (iy as usize * img.w + ix as usize) * 3;
                (img.data[off] as f32, img.data[off + 1] as f32, img.data[off + 2] as f32)
            } else {
                (avg_rgb[0], avg_rgb[1], avg_rgb[2])
            };
            let p = oy * model_sz + ox;
            tensor[p] = (r / 255.0 - mean[0]) / stdv[0];
            tensor[plane + p] = (g / 255.0 - mean[1]) / stdv[1];
            tensor[2 * plane + p] = (b / 255.0 - mean[2]) / stdv[2];
        }
    }
    tensor
}

fn mean_rgb(img: &RgbImage) -> [f32; 3] {
    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    let npx = (img.w * img.h).max(1);
    for c in img.data.chunks_exact(3) {
        sr += c[0] as u64;
        sg += c[1] as u64;
        sb += c[2] as u64;
    }
    [sr as f32 / npx as f32, sg as f32 / npx as f32, sb as f32 / npx as f32]
}

// Inner-box overexposure-guarded Laplacian sharpness (matches C++17 & Python contract)
fn inner_box_sharpness_and_overexp(img: &RgbImage, r: &RectI) -> (f32, f32) {
    let pad_x = (r.w as f32 * 0.12) as i32;
    let pad_y = (r.h as f32 * 0.12) as i32;
    let x1 = (r.x + pad_x).clamp(1, img.w as i32 - 2) as usize;
    let y1 = (r.y + pad_y).clamp(1, img.h as i32 - 2) as usize;
    let x2 = (r.x + r.w - pad_x).clamp(x1 as i32 + 1, img.w as i32 - 1) as usize;
    let y2 = (r.y + r.h - pad_y).clamp(y1 as i32 + 1, img.h as i32 - 1) as usize;

    let luma = |x: usize, y: usize| -> f32 {
        let o = (y * img.w + x) * 3;
        0.299 * img.data[o] as f32 + 0.587 * img.data[o + 1] as f32 + 0.114 * img.data[o + 2] as f32
    };

    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut over = 0usize;
    let mut cnt = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let c = luma(x, y);
            if c >= 245.0 {
                over += 1;
            }
            let lap = (luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1) - 4.0 * c) as f64;
            sum += lap;
            sum2 += lap * lap;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (0.0, 0.0);
    }
    let mean = sum / cnt as f64;
    let var = (sum2 / cnt as f64 - mean * mean).max(0.0) as f32;
    let over_ratio = over as f32 / cnt as f32;
    let guarded = if over_ratio < 0.45 { var } else { var * 0.15 };
    (guarded, over_ratio)
}

// Stage-0 on-phone U2-Netp zero-click auto-box via tract aarch64
fn stage0_u2netp_on_phone(bench_dir: &Path, img: &RgbImage) -> Result<(RectI, f64), String> {
    let sz = 320usize;
    let plane = sz * sz;
    let mut nchw = vec![0.0f32; 3 * plane];
    let mean = [0.485f32, 0.456, 0.406];
    let stdv = [0.229f32, 0.224, 0.225];
    for oy in 0..sz {
        let iy = (oy * img.h / sz).min(img.h - 1);
        for ox in 0..sz {
            let ix = (ox * img.w / sz).min(img.w - 1);
            let off = (iy * img.w + ix) * 3;
            let p = oy * sz + ox;
            for c in 0..3 {
                let v = (img.data[off + c] as f32 / 255.0 - mean[c]) / stdv[c];
                nchw[c * plane + p] = v;
            }
        }
    }
    let in_npz = bench_dir.join("arm64_u2_in.npz");
    let out_npz = bench_dir.join("arm64_u2_out.npz");
    write_npz(&in_npz, &[("input.1", &[1, 3, sz, sz], &nchw)])?;

    let t0 = Instant::now();
    let st = Command::new(bench_dir.join("tract"))
        .arg("--onnx-ignore-value-info")
        .arg("--onnx-ignore-output-shapes")
        .arg("-i")
        .arg("1,3,320,320,f32")
        .arg(bench_dir.join("u2netp.onnx"))
        .arg("-O")
        .arg("run")
        .arg("--input-from-npz")
        .arg(&in_npz)
        .arg("--save-outputs-npz")
        .arg(&out_npz)
        .output()
        .map_err(|e| format!("exec tract u2netp: {}", e))?;
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !st.status.success() {
        return Err(format!("tract u2netp failed: {}", String::from_utf8_lossy(&st.stderr)));
    }

    let outs = read_npz_f32(&out_npz)?;
    let sal = outs
        .iter()
        .find(|(k, v)| k == "1959" || v.len() == plane)
        .ok_or("Missing 320x320 saliency output")?
        .1
        .clone();

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &sal {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
    }
    let span = (max_v - min_v).max(1e-6);
    let mut mask = vec![0u8; plane];
    for i in 0..plane {
        if (sal[i] - min_v) / span >= 0.36 {
            mask[i] = 1;
        }
    }
    // 5x5 dilation to close gaps (matches morphological closing)
    let mut dil = vec![0u8; plane];
    for y in 0..sz {
        for x in 0..sz {
            let mut hit = 0u8;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let ny = y as i32 + dy;
                    let nx = x as i32 + dx;
                    if nx >= 0 && nx < sz as i32 && ny >= 0 && ny < sz as i32 && mask[ny as usize * sz + nx as usize] == 1 {
                        hit = 1;
                        break;
                    }
                }
                if hit == 1 { break; }
            }
            dil[y * sz + x] = hit;
        }
    }

    // 2D connected components BFS
    let mut vis = vec![false; plane];
    let mut best_rect = RectI {
        x: (img.w / 4) as i32,
        y: (img.h / 5) as i32,
        w: (img.w / 2) as i32,
        h: (img.h * 3 / 5) as i32,
    };
    let mut best_score = -1.0f64;
    let scx = img.w as f64 * 0.5;
    let scy = img.h as f64 * 0.5;

    for y in 0..sz {
        for x in 0..sz {
            let idx = y * sz + x;
            if dil[idx] == 1 && !vis[idx] {
                let mut q = VecDeque::new();
                q.push_back((x, y));
                vis[idx] = true;
                let (mut minx, mut maxx, mut miny, mut maxy) = (x, x, y, y);
                let mut area_px = 0usize;
                while let Some((cx, cy)) = q.pop_front() {
                    area_px += 1;
                    minx = minx.min(cx);
                    maxx = maxx.max(cx);
                    miny = miny.min(cy);
                    maxy = maxy.max(cy);
                    for (nx, ny) in [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ] {
                        if nx < sz && ny < sz {
                            let ni = ny * sz + nx;
                            if dil[ni] == 1 && !vis[ni] {
                                vis[ni] = true;
                                q.push_back((nx, ny));
                            }
                        }
                    }
                }
                let frac = area_px as f64 / plane as f64;
                if frac < 0.012 || frac > 0.94 {
                    continue;
                }
                let rx = (minx * img.w / sz) as i32;
                let ry = (miny * img.h / sz) as i32;
                let rw = ((maxx - minx + 1) * img.w / sz) as i32;
                let rh = ((maxy - miny + 1) * img.h / sz) as i32;
                let bcx = rx as f64 + rw as f64 * 0.5;
                let bcy = ry as f64 + rh as f64 * 0.5;
                let dist = ((bcx - scx).powi(2) + (bcy - scy).powi(2)).sqrt();
                let cw = 1.0 / (1.0 + dist / (img.w as f64 * 0.35));
                let score = (rw as f64 * rh as f64) * cw;
                if score > best_score {
                    best_score = score;
                    best_rect = RectI { x: rx, y: ry, w: rw, h: rh }.clamp_to(img.w as i32, img.h as i32);
                }
            }
        }
    }
    Ok((best_rect, dt_ms))
}

// Fast native in-process aarch64 tracker (ZNCC on 48x48 luma template + multi-scale local search)
struct NativeArm64FastTracker {
    tmpl: [f32; 48 * 48],
    rect: RectI,
}

impl NativeArm64FastTracker {
    fn extract_patch48(img: &RgbImage, r: &RectI) -> [f32; 48 * 48] {
        let mut p = [0.0f32; 48 * 48];
        let mut sum = 0.0f32;
        for oy in 0..48 {
            let iy = (r.y + (oy as i32 * r.h) / 48).clamp(0, img.h as i32 - 1) as usize;
            for ox in 0..48 {
                let ix = (r.x + (ox as i32 * r.w) / 48).clamp(0, img.w as i32 - 1) as usize;
                let o = (iy * img.w + ix) * 3;
                let l = 0.299 * img.data[o] as f32 + 0.587 * img.data[o + 1] as f32 + 0.114 * img.data[o + 2] as f32;
                p[oy * 48 + ox] = l;
                sum += l;
            }
        }
        let mean = sum / (48.0 * 48.0);
        let mut norm2 = 0.0f32;
        for v in &mut p {
            *v -= mean;
            norm2 += (*v) * (*v);
        }
        let inv = 1.0 / norm2.sqrt().max(1e-4);
        for v in &mut p {
            *v *= inv;
        }
        p
    }

    fn init(img: &RgbImage, r: RectI) -> Self {
        let safe = r.clamp_to(img.w as i32, img.h as i32);
        let tmpl = Self::extract_patch48(img, &safe);
        Self { tmpl, rect: safe }
    }

    fn update(&mut self, img: &RgbImage) -> (RectI, f32) {
        let mut best_score = -1.0f32;
        let mut best_r = self.rect;
        // Coarse-to-fine search in aarch64 registers
        for &(step, rad) in &[(12i32, 36i32), (4i32, 12i32), (1i32, 4i32)] {
            let base = best_r;
            for dy in (-rad..=rad).step_by(step as usize) {
                for dx in (-rad..=rad).step_by(step as usize) {
                    let cand = RectI { x: base.x + dx, y: base.y + dy, w: base.w, h: base.h }
                        .clamp_to(img.w as i32, img.h as i32);
                    let p = Self::extract_patch48(img, &cand);
                    let mut dot = 0.0f32;
                    for i in 0..(48 * 48) {
                        dot += self.tmpl[i] * p[i];
                    }
                    if dot > best_score {
                        best_score = dot;
                        best_r = cand;
                    }
                }
            }
        }
        if best_score > 0.72 {
            let p_new = Self::extract_patch48(img, &best_r);
            let mut n2 = 0.0f32;
            for i in 0..(48 * 48) {
                self.tmpl[i] = 0.94 * self.tmpl[i] + 0.06 * p_new[i];
                n2 += self.tmpl[i] * self.tmpl[i];
            }
            let inv = 1.0 / n2.sqrt().max(1e-4);
            for v in &mut self.tmpl {
                *v *= inv;
            }
        }
        self.rect = best_r;
        (best_r, best_score.clamp(0.0, 1.0))
    }
}

// On-phone VitTrack (0.68 MB) neural frame update via tract aarch64
fn vittrack_update_on_phone(
    bench_dir: &Path,
    tmpl_128: &[f32],
    img: &RgbImage,
    prev: RectI,
    avg_rgb: [f32; 3],
) -> Result<(RectI, f32, f64), String> {
    // OpenCV TrackerVit crops 2x target area into 128 (template) and 4x target area into 256 (search)
    let cx = prev.x as f32 + prev.w as f32 * 0.5;
    let cy = prev.y as f32 + prev.h as f32 * 0.5;
    let base_sz = ((prev.w as f32 * prev.h as f32).sqrt() * 2.0).max(32.0);
    let search_sz = (base_sz * 2.0).round() as i32;
    let search_256 = sample_subwindow_vit_rgb_imagenet_nchw(img, cx, cy, search_sz, 256, avg_rgb);

    let in_npz = bench_dir.join("arm64_vit_in.npz");
    let out_npz = bench_dir.join("arm64_vit_out.npz");
    write_npz(
        &in_npz,
        &[
            ("template", &[1, 3, 128, 128], tmpl_128),
            ("search", &[1, 3, 256, 256], &search_256),
        ],
    )?;

    let t0 = Instant::now();
    let st = Command::new(bench_dir.join("tract"))
        .arg("-i")
        .arg("1,3,128,128,f32")
        .arg("-i")
        .arg("1,3,256,256,f32")
        .arg(bench_dir.join("vittrack_fp32.onnx"))
        .arg("-O")
        .arg("run")
        .arg("--input-from-npz")
        .arg(&in_npz)
        .arg("--save-outputs-npz")
        .arg(&out_npz)
        .output()
        .map_err(|e| format!("exec tract vittrack: {}", e))?;
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !st.status.success() {
        return Err(format!("tract vittrack failed: {}", String::from_utf8_lossy(&st.stderr)));
    }

    let outs = read_npz_f32(&out_npz)?;
    let cls = &outs.iter().find(|(k, _)| k == "output1").ok_or("no output1")?.1; // [1,1,16,16] score
    let reg_sz = &outs.iter().find(|(k, _)| k == "output2").ok_or("no output2")?.1; // [1,2,16,16] normalized (w, h)
    let reg_off = &outs.iter().find(|(k, _)| k == "output3").ok_or("no output3")?.1; // [1,2,16,16] grid offset (ox, oy)

    let pi = std::f32::consts::PI;
    let mut hann = [0.0f32; 16];
    for i in 0..16 {
        hann[i] = 0.5 * (1.0 - (2.0 * pi * i as f32 / 15.0).cos());
    }
    let mut best_i = 0usize;
    let mut best_ps = -1.0f32;
    let mut best_raw = 0.0f32;
    for r in 0..16 {
        for c in 0..16 {
            let idx = r * 16 + c;
            let w = hann[r] * hann[c];
            let s = cls[idx];
            let ps = s * 0.72 + w * 0.28;
            if ps > best_ps {
                best_ps = ps;
                best_i = idx;
                best_raw = s;
            }
        }
    }
    let gy = (best_i / 16) as f32;
    let gx = (best_i % 16) as f32;
    let ox = reg_off[best_i];
    let oy = reg_off[256 + best_i];
    let sw = reg_sz[best_i];
    let sh = reg_sz[256 + best_i];

    // Normalized [0..1] in 256x256 search patch (OpenCV TrackerVit convention)
    let pred_cx_norm = (gx + ox) / 16.0;
    let pred_cy_norm = (gy + oy) / 16.0;
    let new_cx = cx + (pred_cx_norm - 0.5) * search_sz as f32;
    let new_cy = cy + (pred_cy_norm - 0.5) * search_sz as f32;
    let new_w = (sw * search_sz as f32).clamp(24.0, img.w as f32);
    let new_h = (sh * search_sz as f32).clamp(24.0, img.h as f32);
    let next = RectI {
        x: (new_cx - new_w * 0.5).round() as i32,
        y: (new_cy - new_h * 0.5).round() as i32,
        w: new_w.round() as i32,
        h: new_h.round() as i32,
    }
    .clamp_to(img.w as i32, img.h as i32);
    Ok((next, best_raw, dt_ms))
}

fn read_sys_info() -> (String, String) {
    let arch = Command::new("uname")
        .arg("-m")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let soc = Command::new("getprop")
        .arg("ro.soc.model")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    (arch, soc)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let bench_dir = PathBuf::from(
        args.get(1).map(|s| s.as_str()).unwrap_or("/data/local/tmp/filming_bench"),
    );
    let frames_dir = bench_dir.join("live_ppm");
    let (arch, soc) = read_sys_info();
    println!(
        "[ARM64-NATIVE] Feichu Standalone On-Phone Autonomous Tracker | arch={} | soc={} | dir={:?}",
        arch, soc, bench_dir
    );

    let mut frame_paths: Vec<PathBuf> = fs::read_dir(&frames_dir)
        .map_err(|e| format!("read_dir {:?}: {}", frames_dir, e))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().map(|e| e == "ppm").unwrap_or(false))
        .collect();
    frame_paths.sort();
    if frame_paths.is_empty() {
        return Err("No .ppm frames found in live_ppm".into());
    }

    let f0 = read_ppm_p6(&frame_paths[0])?;
    println!("[ARM64-STAGE0] Running U2-Netp (4.36 MB) zero-click foreground auto-box on phone ({}x{})...", f0.w, f0.h);
    let (auto_roi, stage0_ms) = stage0_u2netp_on_phone(&bench_dir, &f0)?;
    println!(
        "[ARM64-STAGE0] U2-Netp On-Phone Auto-ROI = ({}, {}, {}, {}) in {:.2} ms (zero manual intervention!)",
        auto_roi.x, auto_roi.y, auto_roi.w, auto_roi.h, stage0_ms
    );

    // 1) Run VitTrack (0.68 MB) neural ONNX tracking directly on phone across sampled live frames
    let avg0 = mean_rgb(&f0);
    let tmpl_sz = (((auto_roi.w as f32 * auto_roi.h as f32).sqrt() * 2.0).max(32.0)).round() as i32;
    let tmpl_128 = sample_subwindow_vit_rgb_imagenet_nchw(
        &f0,
        auto_roi.x as f32 + auto_roi.w as f32 * 0.5,
        auto_roi.y as f32 + auto_roi.h as f32 * 0.5,
        tmpl_sz,
        128,
        avg0,
    );

    let udp = UdpSocket::bind("0.0.0.0:0").ok();
    let mut vit_rect = auto_roi;
    let mut fast_tracker = NativeArm64FastTracker::init(&f0, auto_roi);
    let mut fast_times_ms = Vec::new();
    let mut vit_records = Vec::new();
    let mut center_hits = 0usize;

    for (idx, fp) in frame_paths.iter().enumerate() {
        let img = read_ppm_p6(fp)?;
        // A) Pure in-process native aarch64 tracker loop timing
        let tf = Instant::now();
        let (fast_r, fast_sc) = fast_tracker.update(&img);
        let (sharp, over_ratio) = inner_box_sharpness_and_overexp(&img, &fast_r);
        let fast_ms = tf.elapsed().as_secs_f64() * 1000.0;
        fast_times_ms.push(fast_ms);

        // B) VitTrack ONNX neural inference directly on Snapdragon 7s Gen 3
        let (vr, vsc, v_cli_ms) = if idx == 0 {
            (auto_roi, 1.0f32, 0.0)
        } else {
            vittrack_update_on_phone(&bench_dir, &tmpl_128, &img, vit_rect, avg0)?
        };
        vit_rect = vr;

        let cx = vr.x as f32 + vr.w as f32 * 0.5;
        let cy = vr.y as f32 + vr.h as f32 * 0.5;
        let in_center_60 = cx >= img.w as f32 * 0.20
            && cx <= img.w as f32 * 0.80
            && cy >= img.h as f32 * 0.20
            && cy <= img.h as f32 * 0.80;
        if in_center_60 {
            center_hits += 1;
        }
        let yaw_delta = -((cx - img.w as f32 * 0.5) / (img.w as f32 * 0.5)) * 18.0;
        let pitch_delta = -((cy - img.h as f32 * 0.5) / (img.h as f32 * 0.5)) * 12.0;

        if let Some(ref sock) = udp {
            let pkt = format!(
                "{{\"cmd\":\"servo_delta\",\"seq\":{},\"yaw_delta\":{:.3},\"pitch_delta\":{:.3},\"score\":{:.3},\"sharp\":{:.1}}}\n",
                idx, yaw_delta, pitch_delta, vsc, sharp
            );
            let _ = sock.send_to(pkt.as_bytes(), "127.0.0.1:19555");
        }

        println!(
            "  [Frame {:02}] VitTrack_ARM64=({},{},{},{}) score={:.3} | FastARM64={:.2}ms (zncc={:.3}, iou_vs_vit={:.3}) | sharp={:.1} (overexp={:.3}) | center60={}",
            idx,
            vr.x,
            vr.y,
            vr.w,
            vr.h,
            vsc,
            fast_ms,
            fast_sc,
            fast_r.iou(&vr),
            sharp,
            over_ratio,
            in_center_60
        );

        vit_records.push(format!(
            "    {{\"frame\": {}, \"vittrack_bbox\": [{}, {}, {}, {}], \"vittrack_score\": {:.4}, \"fast_arm64_bbox\": [{}, {}, {}, {}], \"fast_arm64_ms\": {:.3}, \"vit_cli_spawn_ms\": {:.2}, \"guarded_sharpness\": {:.2}, \"overexposed_ratio\": {:.4}, \"center_60_hit\": {}, \"yaw_delta_deg\": {:.3}, \"pitch_delta_deg\": {:.3}}}",
            idx, vr.x, vr.y, vr.w, vr.h, vsc, fast_r.x, fast_r.y, fast_r.w, fast_r.h, fast_ms, v_cli_ms, sharp, over_ratio, in_center_60, yaw_delta, pitch_delta
        ));
    }

    fast_times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_fast = fast_times_ms[fast_times_ms.len() / 2];
    let center_rate = center_hits as f64 / frame_paths.len() as f64;

    let report_json = format!(
        "{{\n  \"binary\": \"feichu_phone_tracker_arm64\",\n  \"arch\": \"{}\",\n  \"soc\": \"{}\",\n  \"frames_evaluated_on_phone\": {},\n  \"stage0_auto_initializer\": \"u2netp_320_fp16_on_phone\",\n  \"stage0_auto_roi\": [{}, {}, {}, {}],\n  \"stage0_cli_ms\": {:.2},\n  \"in_process_arm64_fast_loop_p50_ms\": {:.3},\n  \"in_process_arm64_fast_loop_fps\": {:.1},\n  \"center_60x60_hit_rate\": {:.4},\n  \"frames\": [\n{}\n  ]\n}}\n",
        arch,
        soc,
        frame_paths.len(),
        auto_roi.x,
        auto_roi.y,
        auto_roi.w,
        auto_roi.h,
        stage0_ms,
        p50_fast,
        1000.0 / p50_fast.max(1e-3),
        center_rate,
        vit_records.join(",\n")
    );

    let out_report = bench_dir.join("on_phone_arm64_report.json");
    fs::write(&out_report, report_json).map_err(|e| e.to_string())?;
    println!("[ARM64-DONE] Saved on-phone autonomous report to {:?}", out_report);
    Ok(())
}
