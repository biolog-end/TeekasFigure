//! Whole-canvas error in the scoring's own units, computed on the CPU.

/// OKLab of an 8-bit sRGB color.
pub fn oklab(rgb: [u8; 3]) -> [f64; 3] {
    let lin = rgb.map(|c| {
        let c = f64::from(c) / 255.0;
        if c > 0.04045 { ((c + 0.055) / 1.055).powf(2.4) } else { c / 12.92 }
    });
    let mix = |m: [f64; 3], v: [f64; 3]| m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    let root = [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
    .map(|m| mix(m, lin).cbrt());
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
    .map(|m| mix(m, root))
}

/// RGB RMSE and the scoring's weighted RMSE, both in 0..255 units.
pub fn errors(canvas: &[u8], target: &[u8], luma_weight: f32, oklab_scoring: bool) -> (f64, f64) {
    let (mut rgb, mut weighted) = (0.0_f64, 0.0_f64);
    for (c, t) in canvas.chunks_exact(4).zip(target.chunks_exact(4)) {
        let d = [0, 1, 2].map(|i| (f64::from(c[i]) - f64::from(t[i])) / 255.0);
        let plain = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        rgb += plain;
        weighted += if oklab_scoring {
            let (a, b) = (oklab([c[0], c[1], c[2]]), oklab([t[0], t[1], t[2]]));
            let d = [0, 1, 2].map(|i| a[i] - b[i]);
            let w = f64::from(luma_weight);
            6.0 * (w * d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (w + 2.0)
        } else if luma_weight <= 0.0 {
            plain
        } else {
            let w = f64::from(luma_weight);
            let y = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
            let cb = (d[2] - y) / 1.8556;
            let cr = (d[0] - y) / 1.5748;
            3.0 * (w * y * y + cb * cb + cr * cr) / (w + 2.0)
        };
    }
    let pixels = (canvas.len() / 4) as f64;
    (
        (rgb / pixels / 3.0).sqrt() * 255.0,
        (weighted / pixels / 3.0).sqrt() * 255.0,
    )
}

/// Sum over all pixels of the scoring's per-pixel error, the unit a
/// candidate's score is measured in (importance aside).
pub fn total_error(canvas: &[u8], target: &[u8], luma_weight: f32, oklab_scoring: bool) -> f64 {
    let (_, weighted) = errors(canvas, target, luma_weight, oklab_scoring);
    (weighted / 255.0).powi(2) * 3.0 * (canvas.len() / 4) as f64
}
