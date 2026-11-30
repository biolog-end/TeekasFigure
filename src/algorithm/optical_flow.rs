//! Dense optical flow between keyframes from NeuFlow v2, on the GPU through
//! DirectML.

use std::path::Path;

use ort::{session::Session, value::Tensor};
use rayon::prelude::*;

pub const FLOW_MODEL: &str = "neuflow.onnx";

/// The graph's fixed input; NeuFlow builds its grids for one size.
const NET_W: usize = 464;
const NET_H: usize = 272;

pub struct OpticalFlow {
    session: Session,
}

impl OpticalFlow {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let session = super::importance::ort_session(dir, &dir.join(FLOW_MODEL), &[])?;
        Ok(Self { session })
    }

    /// The model in `dir`, or None when it is missing or fails to load, so
    /// riding along falls back to block matching.
    pub fn from_models(dir: &Path) -> Option<Self> {
        if !dir.join(FLOW_MODEL).is_file() {
            return None;
        }
        match Self::load(dir) {
            Ok(model) => {
                log::info!("NeuFlow optical flow active");
                Some(model)
            }
            Err(error) => {
                log::warn!("NeuFlow unavailable, using block matching: {error}");
                None
            }
        }
    }

    /// Flow from `previous` to `next`, RGBA frames of `size`: the x plane, then
    /// the y plane, in canvas pixels.
    pub fn forward(&mut self, previous: &[u8], next: &[u8], size: (u32, u32)) -> Result<Vec<f32>, String> {
        let fit = Fit::new(size);
        let input = |rgba: &[u8]| Tensor::from_array(([1, 3, NET_H, NET_W], fit.input(rgba))).map_err(|e| e.to_string());
        let outputs = self
            .session
            .run(ort::inputs![input(previous)?, input(next)?])
            .map_err(|e| e.to_string())?;
        let (_, flow) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        Ok(fit.output(flow))
    }
}

/// How a frame sits in the network input: transposed when it is taller than
/// wide, scaled to fit, the rest filled with its edge pixels.
struct Fit {
    size: (u32, u32),
    transpose: bool,
    scale: f32,
}

impl Fit {
    fn new(size: (u32, u32)) -> Self {
        let transpose = size.1 > size.0;
        let (w, h) = if transpose { (size.1, size.0) } else { size };
        let scale = (NET_W as f32 / w as f32).min(NET_H as f32 / h as f32);
        Self { size, transpose, scale }
    }

    /// Frame pixel coordinates (centers at whole numbers) of a network one.
    fn to_frame(&self, x: f32, y: f32) -> (f32, f32) {
        let (u, v) = ((x + 0.5) / self.scale - 0.5, (y + 0.5) / self.scale - 0.5);
        if self.transpose {
            (v, u)
        } else {
            (u, v)
        }
    }

    /// Planar RGB in 0..255.
    fn input(&self, rgba: &[u8]) -> Vec<f32> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let mut planes = vec![0.0; 3 * NET_W * NET_H];
        planes.par_chunks_mut(NET_W).enumerate().for_each(|(row, out)| {
            let (channel, y) = (row / NET_H, row % NET_H);
            for (x, value) in out.iter_mut().enumerate() {
                let (fx, fy) = self.to_frame(x as f32, y as f32);
                *value = bilinear(w, h, fx, fy, |i| f32::from(rgba[4 * i + channel]));
            }
        });
        planes
    }

    /// Network flow `[1, 2, NET_H, NET_W]` back on the frame, in frame pixels.
    fn output(&self, flow: &[f32]) -> Vec<f32> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let mut planes = vec![0.0; 2 * w * h];
        planes.par_chunks_mut(w).enumerate().for_each(|(row, out)| {
            // Frame x moves along the network's y when the frame is transposed.
            let (along_y, y) = (row >= h, row % h);
            let plane = (along_y != self.transpose) as usize * NET_W * NET_H;
            for (x, value) in out.iter_mut().enumerate() {
                let (fx, fy) = if self.transpose { (y, x) } else { (x, y) };
                let (nx, ny) = ((fx as f32 + 0.5) * self.scale - 0.5, (fy as f32 + 0.5) * self.scale - 0.5);
                *value = bilinear(NET_W, NET_H, nx, ny, |i| flow[plane + i]) / self.scale;
            }
        });
        planes
    }
}

/// Bilinear sample of a `w`×`h` raster at pixel coordinates, clamped to its edges.
fn bilinear(w: usize, h: usize, x: f32, y: f32, at: impl Fn(usize) -> f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let top = at(y0 * w + x0) * (1.0 - tx) + at(y0 * w + x1) * tx;
    let bottom = at(y1 * w + x0) * (1.0 - tx) + at(y1 * w + x1) * tx;
    top * (1.0 - ty) + bottom * ty
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network flow of `(dx, dy)` network pixels everywhere.
    fn uniform(dx: f32, dy: f32) -> Vec<f32> {
        let n = NET_W * NET_H;
        (0..2 * n).map(|i| if i < n { dx } else { dy }).collect()
    }

    #[test]
    fn fit_places_frames_and_brings_flow_back() {
        // Wide frame: scaled up by 2, the bottom padded with the last row.
        let wide = Fit::new((232, 100));
        assert_eq!((wide.transpose, wide.scale), (false, 2.0));
        let rgba: Vec<u8> = (0..232 * 100).flat_map(|i| [(i % 232) as u8, (i / 232) as u8, 7, 255]).collect();
        let input = wide.input(&rgba);
        let red = |x: usize, y: usize| input[y * NET_W + x];
        let green = |x: usize, y: usize| input[NET_W * NET_H + y * NET_W + x];
        assert_eq!((red(201, 0), red(200, 0)), (100.25, 99.75));
        assert_eq!((green(0, 101), green(0, 271)), (50.25, 99.0));
        assert_eq!(input[2 * NET_W * NET_H + 5], 7.0);
        let flow = wide.output(&uniform(6.0, -4.0));
        assert_eq!((flow[0], flow[232 * 100]), (3.0, -2.0));

        // Tall frame: transposed, so its rows run along the network's x.
        let tall = Fit::new((100, 232));
        assert_eq!((tall.transpose, tall.scale), (true, 2.0));
        let rgba: Vec<u8> = (0..100 * 232).flat_map(|i| [(i % 100) as u8, (i / 100) as u8, 7, 255]).collect();
        let input = tall.input(&rgba);
        assert_eq!((input[201], input[NET_W * NET_H + 201]), (0.0, 100.25));
        let flow = tall.output(&uniform(6.0, -4.0));
        assert_eq!((flow[0], flow[100 * 232]), (-2.0, 3.0));
    }

    #[test]
    #[ignore = "needs models/neuflow.onnx and the DirectML runtime in MOBPAINTER_ONNX_DIR"]
    fn neuflow_finds_a_known_shift_on_wide_and_tall_frames() {
        let dir = std::path::PathBuf::from(std::env::var("MOBPAINTER_ONNX_DIR").unwrap_or_else(|_| "models".into()));
        let mut model = OpticalFlow::load(&dir).unwrap();
        // Smooth random texture moved by (6, -4) pixels.
        let texture = |x: f32, y: f32| {
            let v = (x * 0.11).sin() * (y * 0.07).cos() + (x * 0.031 + y * 0.047).sin() + ((x - y) * 0.023).cos();
            (v * 60.0 + 128.0).clamp(0.0, 255.0) as u8
        };
        for size in [(462u32, 259u32), (259, 462)] {
            let frame = |shift: (f32, f32)| -> Vec<u8> {
                (0..size.0 * size.1)
                    .flat_map(|i| {
                        let (x, y) = ((i % size.0) as f32 - shift.0, (i / size.0) as f32 - shift.1);
                        let v = texture(x, y);
                        [v, texture(y, x), 255 - v, 255]
                    })
                    .collect()
            };
            let (before, after) = (frame((0.0, 0.0)), frame((6.0, -4.0)));
            model.forward(&before, &after, size).unwrap();
            let started = std::time::Instant::now();
            let flow = model.forward(&before, &after, size).unwrap();
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            let n = (size.0 * size.1) as usize;
            let median = |plane: &[f32]| {
                let mut v = plane.to_vec();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            let (dx, dy) = (median(&flow[..n]), median(&flow[n..]));
            println!("{size:?}: median flow ({dx:.2}, {dy:.2}) in {elapsed:.1} ms");
            assert!((dx - 6.0).abs() < 0.5 && (dy + 4.0).abs() < 0.5, "{size:?}: ({dx}, {dy})");
        }
    }
}
