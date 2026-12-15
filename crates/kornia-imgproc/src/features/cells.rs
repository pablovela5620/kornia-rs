//! Layered FAST detector API: rectangle → grid of cells → multi-level pyramid.
//!
//! The four entry points here (`fast_detect_rect_u8`, `fast_detect_cells_u8`,
//! `fast_detect_cells_u8_into`, `fast_detect_pyramid_u8`) let a caller pick
//! the layer that matches their existing scaffolding:
//!
//! * **Rect** — zero-copy FAST over an arbitrary sub-rectangle. Basalt-style
//!   consumers that already own a grid walker plug in here.
//! * **Cells** — adaptive-threshold cell walker + NMS budget per cell. What
//!   both ORB-SLAM3 and Basalt build on top of the raw detector.
//!   `fast_detect_cells_u8_into` adds an ROI, a cell inset, a 3x3
//!   suppression per cell and reused buffers.
//! * **Pyramid** — run `cells` across a caller-supplied pyramid and rescale
//!   back to full-resolution coordinates. Pyramid geometry (scale factor,
//!   number of levels, u8 vs u16) is the caller's problem — we only care
//!   about `&[&Image<u8>]`.
//!
//! Returns are all named structs ([`FastCorner`], [`CellKeypoint`],
//! [`PyramidKeypoint`]) so adding fields later is non-breaking.
use crate::parallel::prelude::*;
use kornia_image::Image;
use std::ops::Range;

use super::fast::{
    fast_detect_rows_u8_serial, fast_detect_rows_u8_serial_all_into,
    fast_detect_rows_u8_serial_into,
};

/// Axis-aligned rectangle in image pixel coordinates.
///
/// Used to specify the region-of-interest for [`fast_detect_rect_u8`]. All
/// coordinates are in the coordinate system of the input image (no downscale).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Column of the top-left corner (inclusive).
    pub x: usize,
    /// Row of the top-left corner (inclusive).
    pub y: usize,
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
}

impl Rect {
    /// Right edge (exclusive).
    #[inline]
    pub fn x_end(&self) -> usize {
        self.x + self.w
    }

    /// Bottom edge (exclusive).
    #[inline]
    pub fn y_end(&self) -> usize {
        self.y + self.h
    }
}

/// A single FAST corner — position plus response score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastCorner {
    /// Position as `[col, row]` in image pixels.
    pub xy: [f32; 2],
    /// FAST response score (higher = stronger corner). Normalized to roughly
    /// `[0, 16)` — the sum of absolute intensity differences around the
    /// Bresenham ring divided by 255.
    pub response: f32,
}

/// A FAST corner annotated with the cell it was detected in.
///
/// Returned by [`fast_detect_cells_u8`] and [`fast_detect_cells_u8_into`]. The
/// `cell_id` is a row-major index into the grid of cells over the image, or
/// over the clipped ROI for [`fast_detect_cells_u8_into`]; downstream code can
/// use it to build occupancy masks, do per-cell top-k selection, etc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellKeypoint {
    /// Position as `[col, row]` in image pixels.
    pub xy: [f32; 2],
    /// FAST response score.
    pub response: f32,
    /// Row-major cell index the corner falls into.
    pub cell_id: u32,
}

/// A FAST corner detected in a pyramid level, with coordinates rescaled to
/// the full-resolution (level-0) image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyramidKeypoint {
    /// Full-resolution position as `[col, row]`.
    pub xy: [f32; 2],
    /// FAST response score at the detection level (not rescaled).
    pub response: f32,
    /// Pyramid level index (0 = full resolution).
    pub level: u8,
    /// Row-major cell index within the detection level.
    pub cell_id: u32,
}

/// Configuration for the cell-based adaptive-threshold FAST detector.
///
/// Mirrors the cell loop both ORB-SLAM3 and Basalt run around `cv::FAST`.
/// Setting `target_per_cell = 1` and a long threshold cascade reproduces
/// Basalt's `detectKeypoints`; setting `target_per_cell = usize::MAX` and a
/// two-step cascade reproduces ORB-SLAM3's ini/min-threshold pattern.
#[derive(Debug, Clone)]
pub struct CellDetectConfig {
    /// Side length of each square cell in pixels.
    pub cell_size: usize,
    /// Ordered thresholds (u8-scale, expressed as `f32` in `[0, 255]`) to
    /// try per cell. For each cell, the detector tries the first threshold;
    /// if fewer than `target_per_cell` corners emerge it falls through to
    /// the next, and so on. Must be non-empty.
    pub threshold_cascade: Vec<f32>,
    /// Maximum corners kept per cell. The top-`target_per_cell` by response
    /// are retained. `usize::MAX` disables per-cell clamping (keep all).
    pub target_per_cell: usize,
    /// Minimum arc length for the FAST segment test (9 or 12).
    pub arc_length: usize,
    /// Pixel border skipped at image edges (≥3, the Bresenham radius).
    pub border: usize,
}

impl Default for CellDetectConfig {
    fn default() -> Self {
        // Defaults target ORB-SLAM3's per-cell pattern: two-tier threshold,
        // keep all corners in a cell (downstream octree NMS picks the top-N).
        Self {
            cell_size: 35,
            threshold_cascade: vec![20.0, 7.0],
            target_per_cell: usize::MAX,
            arc_length: 9,
            border: 3,
        }
    }
}

/// Run FAST over a rectangular sub-region of an image without copying.
///
/// The `rect` is clipped to the image bounds (minus `border`); out-of-range
/// rects yield an empty result. Thresholding matches [`super::FastDetector`]
/// semantics: `threshold` is in the u8 intensity scale `[0, 255]`, converted
/// internally to normalized form.
///
/// This is **Layer 1** of the layered API: it produces a flat list of
/// corners inside the rect, with no cell bookkeeping or NMS. For the usual
/// ORB-SLAM / Basalt cell loop, prefer [`fast_detect_cells_u8`].
pub fn fast_detect_rect_u8(
    image: &Image<u8, 1>,
    rect: Rect,
    threshold: f32,
    arc_length: usize,
    border: usize,
) -> Vec<FastCorner> {
    let xs = fast_span(rect.x, rect.x_end(), image.width(), border);
    let ys = fast_span(rect.y, rect.y_end(), image.height(), border);
    if xs.is_empty() || ys.is_empty() {
        return Vec::new();
    }

    // Delegate the row-level NEON kernel. The existing function emits corners
    // over full rows; we filter by column range on the way out. Column
    // filtering is ~1 compare per emitted candidate — cheaper than duplicating
    // the ~600-line row kernel for a column bound.
    let t_norm = (threshold / 255.0).clamp(0.0, 1.0);
    let raw = fast_detect_rows_u8_serial(image, t_norm, arc_length, border, ys);

    let mut out = Vec::with_capacity(raw.len());
    for ([y, x], r) in raw {
        if xs.contains(&x) {
            out.push(FastCorner {
                xy: [x as f32, y as f32],
                response: r,
            });
        }
    }
    out
}

/// Grid dimensions — number of cells along each axis.
#[inline]
fn grid_dims(image_w: usize, image_h: usize, cell_size: usize) -> (usize, usize) {
    let nx = image_w.div_ceil(cell_size);
    let ny = image_h.div_ceil(cell_size);
    (nx, ny)
}

/// The part of `start..end` that FAST tests on an axis of `len` pixels: at
/// least `max(border, 3)` px (the ring radius) from both edges.
#[inline]
fn fast_span(start: usize, end: usize, len: usize, border: usize) -> Range<usize> {
    let margin = border.max(3);
    start.max(margin)..end.min(len.saturating_sub(margin))
}

/// Adaptive-threshold cell-based FAST detector.
///
/// Partitions the image into a grid of `cfg.cell_size` × `cfg.cell_size`
/// cells (the final row/column may be smaller). For each cell not flagged
/// in `occupancy`, runs FAST with the first threshold in
/// `cfg.threshold_cascade`; if fewer than `cfg.target_per_cell` corners
/// emerge, tries the next threshold in the cascade, and so on. The top-k by
/// response within each cell are retained.
///
/// `occupancy` (if `Some`) is a row-major boolean slice of length
/// `n_cells_x * n_cells_y`; `true` means "skip this cell". Used by
/// Basalt-style trackers to suppress cells that already contain tracked
/// points without rebuilding the image.
///
/// It returns [`fast_detect_cells_u8_into`] on the full image, by `cell_id`.
/// Cell rows are processed in parallel via rayon with the `rayon` feature (the
/// default), and one after the other on the calling thread without it.
pub fn fast_detect_cells_u8(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    occupancy: Option<&[bool]>,
) -> Vec<CellKeypoint> {
    assert!(
        !cfg.threshold_cascade.is_empty(),
        "threshold_cascade must be non-empty"
    );
    assert!(cfg.cell_size > 0, "cell_size must be positive");

    let w = image.width();
    let h = image.height();
    let (nx, ny) = grid_dims(w, h, cfg.cell_size);
    let total_cells = nx * ny;
    if let Some(occ) = occupancy {
        assert_eq!(
            occ.len(),
            total_cells,
            "occupancy length must match grid ({} × {} = {})",
            nx,
            ny,
            total_cells
        );
    }

    (0..ny)
        .into_par_iter()
        .flat_map_iter(|cy| {
            let rect = Rect {
                x: 0,
                y: cy * cfg.cell_size,
                w,
                h: cfg.cell_size,
            };
            let row_mask = occupancy.map(|occ| &occ[cy * nx..(cy + 1) * nx]);
            let mut scratch = CellDetectScratch::default();
            let mut row = Vec::new();
            let grid = CellGridOptions::new(rect);
            detect_cells(image, cfg, grid, row_mask, &mut scratch, &mut row);
            // Cells finish out of order; the stable sort keeps each cell's order.
            row.sort_by_key(|k| k.cell_id);
            row.into_iter().map(move |k| CellKeypoint {
                cell_id: (cy * nx) as u32 + k.cell_id,
                ..k
            })
        })
        .collect()
}

/// Errors of [`fast_detect_cells_u8_into`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CellDetectError {
    /// `threshold_cascade` has no threshold.
    #[error("threshold_cascade must hold at least one threshold")]
    EmptyThresholdCascade,
    /// `cell_size` is zero.
    #[error("cell_size must be positive")]
    ZeroCellSize,
    /// The inset leaves no pixel inside a cell.
    #[error("cell_inset {cell_inset} leaves no pixel in a {cell_size} px cell")]
    CellInsetTooLarge {
        /// The inset that was passed, in pixels.
        cell_inset: usize,
        /// The cell side, in pixels.
        cell_size: usize,
    },
    /// The occupancy mask does not have one entry per cell.
    #[error("occupancy has {got} entries, the cell grid has {expected} cells")]
    OccupancyLength {
        /// Number of cells in the grid.
        expected: usize,
        /// Length of the mask that was passed.
        got: usize,
    },
}

/// Cell grid of [`fast_detect_cells_u8_into`].
///
/// Build it with [`CellGridOptions::new`]. Outside this crate a struct
/// literal does not compile, so a new option is not a breaking change:
///
/// ```compile_fail,E0639
/// use kornia_imgproc::features::{CellGridOptions, Rect};
/// let roi = Rect { x: 0, y: 0, w: 64, h: 48 };
/// let grid = CellGridOptions { roi, cell_inset: 2 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CellGridOptions {
    /// Image region that the grid covers, in pixels. It is clipped to the
    /// image first; cell `0` starts at its top-left corner.
    pub roi: Rect,
    /// Pixels skipped along every edge of each cell, so corners of
    /// neighbouring cells are at least `2 * cell_inset + 1` pixels apart.
    pub cell_inset: usize,
    /// Keep only the corners whose response is strictly greater than that of
    /// every other corner in their 3x3 neighbourhood within the inset cell
    /// (equal neighbours suppress each other; pixels in the inset band and
    /// outside the cell count as no corner), before the per-cell count is
    /// checked against `target_per_cell`.
    pub suppress_non_maxima: bool,
}

impl CellGridOptions {
    /// A grid over `roi` with no cell inset and no suppression.
    pub fn new(roi: Rect) -> Self {
        Self {
            roi,
            cell_inset: 0,
            suppress_non_maxima: false,
        }
    }

    /// Sets the pixels skipped along every edge of each cell.
    pub fn with_cell_inset(self, cell_inset: usize) -> Self {
        Self { cell_inset, ..self }
    }

    /// Turns the 3x3 suppression in each inset cell on or off.
    pub fn with_suppress_non_maxima(self, suppress_non_maxima: bool) -> Self {
        Self {
            suppress_non_maxima,
            ..self
        }
    }
}

/// Reusable buffers of [`fast_detect_cells_u8_into`].
#[derive(Debug, Default)]
pub struct CellDetectScratch {
    raw: Vec<([usize; 2], f32)>,
    /// Per cell column of the current cell row: masked, empty or finished.
    done: Vec<bool>,
    /// Response per pixel of one cell; all zero between calls.
    scores: Vec<f32>,
    keep: Vec<bool>,
}

/// Adaptive-threshold cell FAST detector that reuses caller-owned buffers.
///
/// FAST is the segment test of Rosten and Drummond, "Machine learning for
/// high-speed corner detection" (ECCV 2006).
///
/// Splits `grid.roi` into `cfg.cell_size` cells (the last row and column may
/// be smaller) and keeps up to `cfg.target_per_cell` corners per cell with the
/// threshold cascade of [`fast_detect_cells_u8`]. A cell with no pixel left
/// to test gets no keypoint and no error, as [`fast_detect_rect_u8`] on an
/// empty rect: a last row or column `2 * grid.cell_inset` px or narrower, or a
/// cell inside the `cfg.border` margin of the image.
///
/// `occupancy` (if `Some`) has one entry per cell in row-major order; `true`
/// skips the cell. Its length is `nx * ny`, where
/// `nx = clipped_w.div_ceil(cfg.cell_size)`,
/// `ny = clipped_h.div_ceil(cfg.cell_size)`,
/// `clipped_w = min(roi.x + roi.w, image.width()).saturating_sub(roi.x)` and
/// `clipped_h = min(roi.y + roi.h, image.height()).saturating_sub(roi.y)`
/// for `roi = grid.roi`. The keypoints of one cell are contiguous and ordered
/// as in [`fast_detect_cells_u8`]; cells come grouped by cell row, not in
/// `cell_id` order.
///
/// With `grid.suppress_non_maxima`, the suppression sees every FAST corner of
/// the inset cell, at any image width. Without it, on images 800 px or wider,
/// the SIMD row kernel (AVX2 on x86_64, NEON on aarch64 unless
/// `KORNIA_FAST_NEON=0`) drops a corner whose score is not above both
/// neighbour scores in its 16 px block (a block edge counts as 0). The blocks
/// start `max(cfg.border, 3)` px from the left image edge and can cross cell,
/// ROI and inset edges; the scalar row-end columns are unfiltered.
/// Without suppression, `fast_detect_cells_u8_into` keeps this filtered
/// kernel, which [`fast_detect_cells_u8`] has always run, so that both
/// functions return the same keypoints on a full-image grid.
///
/// Cost: each threshold runs one FAST pass over the full image width per cell
/// row, whatever the ROI and the number of open cells; a row stops once each
/// of its cells has its corners. It runs on the calling thread. Once `scratch`
/// and `out` have grown it allocates nothing, except on aarch64 with
/// `KORNIA_FAST_NEON` set: the row kernel reads that variable into a `String`
/// on each pass.
///
/// # Errors
///
/// [`CellDetectError`] if the cascade is empty, `cell_size` is zero,
/// `2 * cell_inset >= cell_size`, or `occupancy` does not have one entry per
/// cell. `out` is cleared in every case.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::features::*;
///
/// let image = Image::<u8, 1>::from_size_val(ImageSize { width: 64, height: 48 }, 0).unwrap();
/// let roi = Rect { x: 0, y: 0, w: 64, h: 48 };
/// let grid = CellGridOptions::new(roi).with_cell_inset(2).with_suppress_non_maxima(true);
/// let cfg = CellDetectConfig { cell_size: 16, target_per_cell: 1, ..Default::default() };
/// let occupancy = vec![false; 4 * 3];
/// let mut scratch = CellDetectScratch::default();
/// let mut out = Vec::new();
/// fast_detect_cells_u8_into(&image, &cfg, grid, Some(&occupancy), &mut scratch, &mut out)?;
/// assert!(out.is_empty());
/// # Ok::<(), CellDetectError>(())
/// ```
pub fn fast_detect_cells_u8_into(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    grid: CellGridOptions,
    occupancy: Option<&[bool]>,
    scratch: &mut CellDetectScratch,
    out: &mut Vec<CellKeypoint>,
) -> Result<(), CellDetectError> {
    out.clear();
    if cfg.threshold_cascade.is_empty() {
        return Err(CellDetectError::EmptyThresholdCascade);
    }
    if cfg.cell_size == 0 {
        return Err(CellDetectError::ZeroCellSize);
    }
    if grid.cell_inset.saturating_mul(2) >= cfg.cell_size {
        return Err(CellDetectError::CellInsetTooLarge {
            cell_inset: grid.cell_inset,
            cell_size: cfg.cell_size,
        });
    }
    let [x_end, y_end] = clipped_ends(image, grid.roi);
    let (nx, ny) = grid_dims(x_end - grid.roi.x, y_end - grid.roi.y, cfg.cell_size);
    if let Some(occ) = occupancy.filter(|occ| occ.len() != nx * ny) {
        return Err(CellDetectError::OccupancyLength {
            expected: nx * ny,
            got: occ.len(),
        });
    }
    detect_cells(image, cfg, grid, occupancy, scratch, out);
    Ok(())
}

/// Right and bottom edges (exclusive) of `roi` clipped to the image.
fn clipped_ends(image: &Image<u8, 1>, roi: Rect) -> [usize; 2] {
    let x_end = roi.x.saturating_add(roi.w).min(image.width()).max(roi.x);
    let y_end = roi.y.saturating_add(roi.h).min(image.height()).max(roi.y);
    [x_end, y_end]
}

/// The cell loop of [`fast_detect_cells_u8_into`], appending to `out`. Its
/// callers check the arguments first, so it has no error to return.
fn detect_cells(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    grid: CellGridOptions,
    occupancy: Option<&[bool]>,
    scratch: &mut CellDetectScratch,
    out: &mut Vec<CellKeypoint>,
) {
    let w = image.width();
    let h = image.height();
    let roi = grid.roi;
    let [x_end, y_end] = clipped_ends(image, roi);
    let (nx, ny) = grid_dims(x_end - roi.x, y_end - roi.y, cfg.cell_size);
    // The wide-image kernel drops corners that are not a 1-D maximum in
    // their SIMD block, across cell edges; the per-cell suppression needs
    // every corner.
    let detect_rows = if grid.suppress_non_maxima {
        fast_detect_rows_u8_serial_all_into
    } else {
        fast_detect_rows_u8_serial_into
    };

    let columns = |cx: usize| {
        let x = roi.x + cx * cfg.cell_size;
        let x1 = (x + cfg.cell_size.min(x_end - x)).saturating_sub(grid.cell_inset);
        fast_span(x.saturating_add(grid.cell_inset), x1, w, cfg.border)
    };
    let column = |x: usize| (x - roi.x) / cfg.cell_size;
    let last_rung = cfg.threshold_cascade.len() - 1;
    let s = scratch;
    s.done.resize(nx, false);

    for cy in 0..ny {
        let y = roi.y + cy * cfg.cell_size;
        let y1 = (y + cfg.cell_size.min(y_end - y)).saturating_sub(grid.cell_inset);
        let rows = fast_span(y.saturating_add(grid.cell_inset), y1, h, cfg.border);
        if rows.is_empty() {
            continue;
        }
        for cx in 0..nx {
            let masked = occupancy.is_some_and(|occ| occ[cy * nx + cx]);
            s.done[cx] = masked || columns(cx).is_empty();
        }

        for (rung, &threshold) in cfg.threshold_cascade.iter().enumerate() {
            if s.done.iter().all(|&done| done) {
                break;
            }
            let t_norm = (threshold / 255.0).clamp(0.0, 1.0);
            let raw = &mut s.raw;
            detect_rows(image, t_norm, cfg.arc_length, cfg.border, rows.clone(), raw);
            raw.retain(|&([_, x], _)| {
                (roi.x..x_end).contains(&x) && {
                    let cx = column(x);
                    !s.done[cx] && columns(cx).contains(&x)
                }
            });
            // Sorting by cell, then row, keeps each cell's corners in the
            // row-major order of the row kernel.
            raw.sort_unstable_by_key(|&([y, x], _)| (column(x), y, x));

            for run in raw.chunk_by_mut(|a, b| column(a.0[1]) == column(b.0[1])) {
                let cx = column(run[0].0[1]);
                let n = if grid.suppress_non_maxima {
                    let scores = &mut s.scores;
                    let keep = &mut s.keep;
                    suppress_non_maxima_cell(run, columns(cx), rows.clone(), scores, keep)
                } else {
                    run.len()
                };
                let run = &mut run[..n];
                if n == 0 || (n < cfg.target_per_cell && rung != last_rung) {
                    continue;
                }
                if cfg.target_per_cell < run.len() {
                    // Ties keep the row-major order of the row kernel, as a
                    // stable sort would, without its buffer.
                    run.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                }
                let cell_id = (cy * nx + cx) as u32;
                let kept = run.iter().take(cfg.target_per_cell);
                out.extend(kept.map(|&([y, x], response)| CellKeypoint {
                    xy: [x as f32, y as f32],
                    response,
                    cell_id,
                }));
                s.done[cx] = true;
            }
        }
    }
}

/// Moves the corners of `run` whose response is strictly greater than that
/// of every other corner in their 3x3 neighbourhood inside the `xs` x `ys`
/// region to its front, in order, and returns how many there are. Every
/// corner lies inside the region; pixels outside it count as no corner.
/// `scores` is all zero before and after the call.
///
/// `orb::cv`'s `nms_3x3` applies the same rule but does not fit here: it
/// scans each corner row over the full image width (once per cell here),
/// returns `CvKeypoint`s with u8 scores, and those saturate for `arc_length`
/// 10 to 12, whose responses can exceed 1.0.
pub(super) fn suppress_non_maxima_cell(
    run: &mut [([usize; 2], f32)],
    xs: Range<usize>,
    ys: Range<usize>,
    scores: &mut Vec<f32>,
    keep: &mut Vec<bool>,
) -> usize {
    let w = xs.len();
    let h = ys.len();
    let pixel = |[y, x]: [usize; 2]| (y - ys.start) * w + (x - xs.start);
    if scores.len() < w * h {
        scores.resize(w * h, 0.0);
    }
    for &(p, response) in run.iter() {
        scores[pixel(p)] = response;
    }
    let is_peak = |&(p, response): &([usize; 2], f32)| {
        let lx = pixel(p) % w;
        let ly = pixel(p) / w;
        (ly.saturating_sub(1)..=(ly + 1).min(h - 1)).all(|ny| {
            (lx.saturating_sub(1)..=(lx + 1).min(w - 1))
                .all(|nx| (nx, ny) == (lx, ly) || scores[ny * w + nx] < response)
        })
    };
    keep.clear();
    keep.extend(run.iter().map(is_peak));
    for &(p, _) in run.iter() {
        scores[pixel(p)] = 0.0;
    }
    let mut kept = 0;
    for (i, &peak) in keep.iter().enumerate() {
        if peak {
            run[kept] = run[i];
            kept += 1;
        }
    }
    kept
}

/// Run [`fast_detect_cells_u8`] across a caller-supplied pyramid and rescale
/// all keypoint coordinates back to the full-resolution (level-0) frame.
///
/// `levels[0]` is treated as full resolution; higher indices are coarser.
/// The same `cfg` is used at every level — if different thresholds per
/// level are required, call this function per level and concatenate.
///
/// Rescale uses the exact width/height ratio `levels[0].size / levels[i].size`
/// rather than assuming a fixed factor (1.2×, 2×, …), so ORB-SLAM's 1.2×
/// chain and Basalt's 2× chain both work without special-casing.
pub fn fast_detect_pyramid_u8(
    levels: &[&Image<u8, 1>],
    cfg: &CellDetectConfig,
) -> Vec<PyramidKeypoint> {
    if levels.is_empty() {
        return Vec::new();
    }
    let full_w = levels[0].width() as f32;
    let full_h = levels[0].height() as f32;

    let mut out = Vec::new();
    for (lvl, img) in levels.iter().enumerate() {
        let sx = full_w / img.width() as f32;
        let sy = full_h / img.height() as f32;
        let level_u8 = lvl as u8;
        let kps = fast_detect_cells_u8(img, cfg, None);
        out.reserve(kps.len());
        for k in kps {
            out.push(PyramidKeypoint {
                xy: [k.xy[0] * sx, k.xy[1] * sy],
                response: k.response,
                level: level_u8,
                cell_id: k.cell_id,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;

    /// Black background with 5×5 bright squares placed on a regular grid.
    /// Each square has 4 strong FAST corners (center pixel bright, most of the
    /// Bresenham ring outside the square → long dark run), so the detector
    /// fires reliably at every grid position — unlike an axis-aligned
    /// checkerboard, whose T-junctions only produce runs of ~5 same-sign
    /// pixels, below the FAST-9 threshold.
    fn dot_image(w: usize, h: usize, spacing: usize) -> Image<u8, 1> {
        let size = ImageSize {
            width: w,
            height: h,
        };
        let mut buf = vec![0u8; w * h];
        let mut cy = spacing;
        while cy + 5 < h {
            let mut cx = spacing;
            while cx + 5 < w {
                for dy in 0..5 {
                    for dx in 0..5 {
                        buf[(cy + dy) * w + (cx + dx)] = 255;
                    }
                }
                cx += spacing;
            }
            cy += spacing;
        }
        Image::from_size_slice(size, &buf).unwrap()
    }

    #[test]
    fn rect_clips_to_bounds() {
        let img = dot_image(64, 64, 16);
        // A rect overhanging the image should be clipped, not crash.
        let rect = Rect {
            x: 50,
            y: 50,
            w: 100,
            h: 100,
        };
        let _ = fast_detect_rect_u8(&img, rect, 20.0, 9, 3);
        // Degenerate rect (outside image) → empty.
        let out = fast_detect_rect_u8(
            &img,
            Rect {
                x: 1000,
                y: 1000,
                w: 10,
                h: 10,
            },
            20.0,
            9,
            3,
        );
        assert!(out.is_empty());
    }

    #[test]
    fn cells_detects_in_every_non_border_cell() {
        // Dot image with 16-px spacing places a 5×5 bright square in every
        // 32-px cell of a 128×128 image → every non-edge cell fires.
        let img = dot_image(128, 128, 16);
        let cfg = CellDetectConfig {
            cell_size: 32,
            threshold_cascade: vec![20.0],
            target_per_cell: 1,
            arc_length: 9,
            border: 3,
        };
        let kps = fast_detect_cells_u8(&img, &cfg, None);
        // 128/32 = 4 cells per side → 16 cells. Border cells may miss; we
        // just require the middle 4 cells to fire.
        assert!(
            kps.len() >= 4,
            "expected ≥4 cell keypoints, got {}",
            kps.len()
        );
        // All cell_ids are in range.
        let (nx, ny) = grid_dims(128, 128, 32);
        for k in &kps {
            assert!((k.cell_id as usize) < nx * ny);
        }
    }

    #[test]
    fn cells_respects_occupancy_mask() {
        let img = dot_image(128, 128, 16);
        let (nx, ny) = grid_dims(128, 128, 32);
        // Mark every cell as occupied → zero keypoints out.
        let occ = vec![true; nx * ny];
        let cfg = CellDetectConfig {
            cell_size: 32,
            threshold_cascade: vec![20.0],
            target_per_cell: 1,
            arc_length: 9,
            border: 3,
        };
        let kps = fast_detect_cells_u8(&img, &cfg, Some(&occ));
        assert!(kps.is_empty(), "occupancy-full mask should suppress all");
    }

    #[test]
    fn pyramid_rescales_to_full_res() {
        // A 2-level pyramid with 2× downscale. Corners detected at level 1
        // should have full-res coordinates approximately 2× their level-1
        // coordinates.
        let l0 = dot_image(128, 128, 16);
        let l1 = dot_image(64, 64, 16);
        let levels = [&l0, &l1];
        let cfg = CellDetectConfig {
            cell_size: 32,
            threshold_cascade: vec![20.0],
            target_per_cell: 1,
            arc_length: 9,
            border: 3,
        };
        let kps = fast_detect_pyramid_u8(&levels, &cfg);
        let max_lvl = kps.iter().map(|k| k.level).max().unwrap_or(0);
        assert!(max_lvl >= 1, "expected keypoints on both pyramid levels");
        // A level-1 keypoint's full-res x must fit in [0, 128].
        for k in &kps {
            assert!(k.xy[0] >= 0.0 && k.xy[0] <= 128.0);
            assert!(k.xy[1] >= 0.0 && k.xy[1] <= 128.0);
        }
    }
}
