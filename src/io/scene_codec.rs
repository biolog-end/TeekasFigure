//! One scene frame as a zlib record of quantized shapes (`frames.bin`, schema 2).
//!
//! Decompressed layout, little-endian: `u64 frame_index`, `u32 shape_count`,
//! then per shape bottom-to-top: `u64 id`, `u16 brush`, `u8 kind` (0 tinted,
//! 1 original colors, 2 two-tone), `i32 x, y, size_x, size_y` in 1/64 px,
//! `u16 rotation` (turn / 65536), `u8 opacity`, `u8 r, g, b`,
//! `u8 pattern r, g, b`, `u16 hue` (turn / 65536), `u16 saturation,
//! brightness` (/ 1000).
use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

use crate::types::CandidateParams;

pub const MAGIC: &[u8; 4] = b"TKFS";
pub const VERSION: u16 = 2;
pub const HEADER: [u8; 8] = [b'T', b'K', b'F', b'S', 2, 0, 0, 0];

const SHAPE_BYTES: usize = 8 + 2 + 1 + 16 + 2 + 1 + 3 + 3 + 2 + 4;
const SUBPIXEL: f32 = 64.0;
const TURN: f32 = std::f32::consts::TAU;
/// Decompressed records above this are corrupt, not real frames.
const MAX_RECORD: usize = 1 << 30;

fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn fixed(v: f32) -> i32 {
    (v * SUBPIXEL).round() as i32
}

fn turn_u16(radians_or_turns: f32, period: f32) -> u16 {
    let t = (radians_or_turns / period).rem_euclid(1.0);
    ((t * 65536.0).round() as u32 & 0xFFFF) as u16
}

pub fn encode_frame(frame_index: u64, shapes: &[(u64, CandidateParams)], resolution: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(12 + shapes.len() * SHAPE_BYTES);
    raw.extend_from_slice(&frame_index.to_le_bytes());
    raw.extend_from_slice(&(shapes.len() as u32).to_le_bytes());
    let res = resolution as f32;
    for (id, p) in shapes {
        let kind: u8 = if p.use_original_color > 1.5 {
            2
        } else if p.use_original_color > 0.5 {
            1
        } else {
            0
        };
        raw.extend_from_slice(&id.to_le_bytes());
        raw.extend_from_slice(&(p.shape_index as u16).to_le_bytes());
        raw.push(kind);
        for v in [p.x, p.y, p.scale * res, p.scale_y * res] {
            raw.extend_from_slice(&fixed(v).to_le_bytes());
        }
        raw.extend_from_slice(&turn_u16(p.rotation, TURN).to_le_bytes());
        raw.push(byte(p.alpha));
        raw.extend_from_slice(&[byte(p.r), byte(p.g), byte(p.b)]);
        let pc = p.pattern_color;
        raw.extend_from_slice(&[(pc >> 16) as u8, (pc >> 8) as u8, pc as u8]);
        raw.extend_from_slice(&turn_u16(p.hue_shift, 1.0).to_le_bytes());
        for v in [p.saturation_scale, p.brightness_scale] {
            raw.extend_from_slice(&((v * 1000.0).round().clamp(0.0, 65535.0) as u16).to_le_bytes());
        }
    }
    let mut z = ZlibEncoder::new(Vec::with_capacity(raw.len() / 3), Compression::new(6));
    z.write_all(&raw).expect("writing to a Vec cannot fail");
    z.finish().expect("writing to a Vec cannot fail")
}

pub fn decode_frame(record: &[u8], resolution: u32) -> Result<(u64, Vec<(u64, CandidateParams)>), String> {
    let mut raw = Vec::new();
    ZlibDecoder::new(record)
        .take(MAX_RECORD as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| format!("corrupt frame record: {e}"))?;
    if raw.len() < 12 || raw.len() > MAX_RECORD {
        return Err("corrupt frame record size".into());
    }
    let frame_index = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    if raw.len() != 12 + count * SHAPE_BYTES {
        return Err("frame record length disagrees with its shape count".into());
    }
    let res = resolution as f32;
    let shapes = raw[12..]
        .chunks_exact(SHAPE_BYTES)
        .map(|b| {
            let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
            let i32_at = |i: usize| i32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as f32 / SUBPIXEL;
            let id = u64::from_le_bytes(b[0..8].try_into().unwrap());
            let kind = b[10];
            let params = CandidateParams {
                shape_index: u16_at(8) as u32,
                x: i32_at(11),
                y: i32_at(15),
                scale: i32_at(19) / res,
                scale_y: i32_at(23) / res,
                rotation: u16_at(27) as f32 / 65536.0 * TURN,
                alpha: b[29] as f32 / 255.0,
                r: b[30] as f32 / 255.0,
                g: b[31] as f32 / 255.0,
                b: b[32] as f32 / 255.0,
                pattern_color: (b[33] as u32) << 16 | (b[34] as u32) << 8 | b[35] as u32,
                use_original_color: kind as f32,
                hue_shift: u16_at(36) as f32 / 65536.0,
                saturation_scale: u16_at(38) as f32 / 1000.0,
                brightness_scale: u16_at(40) as f32 / 1000.0,
                cover_layer: 0.0,
            };
            (id, params)
        })
        .collect();
    Ok((frame_index, shapes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(kind: f32) -> CandidateParams {
        CandidateParams {
            shape_index: 273,
            x: -12.34,
            y: 456.78,
            rotation: 7.0,
            scale: 1.5,
            scale_y: 0.75,
            r: 0.2,
            g: 0.4,
            b: 0.6,
            alpha: 0.35,
            use_original_color: kind,
            hue_shift: 0.3,
            saturation_scale: 1.25,
            brightness_scale: 0.8,
            cover_layer: 3.0,
            pattern_color: 0x1D1D21,
        }
    }

    #[test]
    fn v2_round_trip_keeps_every_field_within_quantization() {
        let shapes = [(5u64, shape(0.0)), (u64::MAX - 1, shape(1.0)), (9, shape(2.0))];
        let record = encode_frame(42, &shapes, 64);
        let (index, back) = decode_frame(&record, 64).unwrap();
        assert_eq!(index, 42);
        assert_eq!(back.len(), 3);
        for ((id, a), (bid, b)) in shapes.iter().zip(&back) {
            assert_eq!(id, bid);
            assert_eq!(a.shape_index, b.shape_index);
            assert_eq!(a.use_original_color, b.use_original_color);
            let near = |x: f32, y: f32, eps: f32| assert!((x - y).abs() <= eps, "{x} vs {y}");
            near(a.x, b.x, 1.0 / 128.0);
            near(a.y, b.y, 1.0 / 128.0);
            near(a.scale * 64.0, b.scale * 64.0, 1.0 / 128.0);
            near(a.scale_y * 64.0, b.scale_y * 64.0, 1.0 / 128.0);
            near(a.rotation.rem_euclid(TURN), b.rotation, 1e-4);
            near(a.alpha, b.alpha, 1.0 / 510.0);
            near(a.r, b.r, 1.0 / 510.0);
            near(a.g, b.g, 1.0 / 510.0);
            near(a.b, b.b, 1.0 / 510.0);
            near(a.hue_shift, b.hue_shift, 1e-4);
            near(a.saturation_scale, b.saturation_scale, 5e-4);
            near(a.brightness_scale, b.brightness_scale, 5e-4);
            assert_eq!(b.pattern_color, 0x1D1D21);
            assert_eq!(b.cover_layer, 0.0);
        }
    }

    #[test]
    fn corrupt_records_are_rejected() {
        let record = encode_frame(1, &[(1, shape(1.0))], 64);
        assert!(decode_frame(&record[..record.len() / 2], 64).is_err());
        assert!(decode_frame(b"junk", 64).is_err());
    }
}
