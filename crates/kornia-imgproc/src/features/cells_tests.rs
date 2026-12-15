//! Tests for `fast_detect_cells_u8_into` and its per-cell 3x3 suppression.

use super::cells::suppress_non_maxima_cell;
use super::{
    fast_detect_cells_u8, fast_detect_cells_u8_into, fast_detect_rect_u8, CellDetectConfig,
    CellDetectError, CellDetectScratch, CellGridOptions, CellKeypoint, FastCorner, Rect,
};
use crate::test_fixtures::frame;
use kornia_image::{Image, ImageSize};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The frame widened to 832 px with a copy of its first 80 columns, so the
/// FAST row kernel takes its wide-image path; columns 0..752 are unchanged.
fn widened(image: &Image<u8, 1>) -> Result<Image<u8, 1>, Box<dyn std::error::Error>> {
    let w = image.width();
    let h = image.height();
    let pixels: Vec<u8> = image
        .as_slice()
        .chunks_exact(w)
        .flat_map(|row| row.iter().chain(&row[..80]).copied())
        .collect();
    Ok(Image::new([w + 80, h].into(), pixels)?)
}

fn rect(x: usize, y: usize, w: usize, h: usize) -> Rect {
    Rect { x, y, w, h }
}

fn full_grid(image: &Image<u8, 1>) -> CellGridOptions {
    CellGridOptions::new(rect(0, 0, image.width(), image.height()))
}

fn config(cell_size: usize, cascade: &[f32], target_per_cell: usize) -> CellDetectConfig {
    CellDetectConfig {
        cell_size,
        threshold_cascade: cascade.to_vec(),
        target_per_cell,
        ..Default::default()
    }
}

/// Strict 3x3 maxima of one cell's corners, by brute force.
fn strict_maxima(corners: &[FastCorner]) -> Vec<FastCorner> {
    corners
        .iter()
        .filter(|c| {
            corners.iter().all(|d| {
                let near = (d.xy[0] - c.xy[0]).abs() <= 1.0 && (d.xy[1] - c.xy[1]).abs() <= 1.0;
                d.xy == c.xy || !near || d.response < c.response
            })
        })
        .copied()
        .collect()
}

/// One cell at a time through `fast_detect_rect_u8`: the per-cell threshold
/// cascade, inset, mask and suppression written out directly. With
/// suppression it needs an image narrower than 800 px, where the row kernel
/// keeps every corner.
fn reference_cells(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    grid: CellGridOptions,
    occupancy: Option<&[bool]>,
) -> Vec<CellKeypoint> {
    let x_end = grid.roi.x_end().min(image.width());
    let y_end = grid.roi.y_end().min(image.height());
    let nx = (x_end - grid.roi.x).div_ceil(cfg.cell_size);
    let ny = (y_end - grid.roi.y).div_ceil(cfg.cell_size);
    let inset = grid.cell_inset;
    let mut out = Vec::new();
    for cell in 0..nx * ny {
        if occupancy.is_some_and(|occ| occ[cell]) {
            continue;
        }
        let x = grid.roi.x + (cell % nx) * cfg.cell_size;
        let y = grid.roi.y + (cell / nx) * cfg.cell_size;
        let w = cfg.cell_size.min(x_end - x);
        let h = cfg.cell_size.min(y_end - y);
        let inner = Rect {
            x: x + inset,
            y: y + inset,
            w: w.saturating_sub(2 * inset),
            h: h.saturating_sub(2 * inset),
        };
        let mut corners = Vec::new();
        for &threshold in &cfg.threshold_cascade {
            corners = fast_detect_rect_u8(image, inner, threshold, cfg.arc_length, cfg.border);
            if grid.suppress_non_maxima {
                corners = strict_maxima(&corners);
            }
            if corners.len() >= cfg.target_per_cell {
                break;
            }
        }
        if cfg.target_per_cell < corners.len() {
            corners.sort_by(|a, b| b.response.total_cmp(&a.response));
            corners.truncate(cfg.target_per_cell);
        }
        out.extend(corners.iter().map(|c| CellKeypoint {
            xy: c.xy,
            response: c.response,
            cell_id: cell as u32,
        }));
    }
    out
}

#[test]
fn into_matches_the_allocating_detector_over_the_full_image() -> TestResult {
    let narrow = frame("mh01_frame1.png");
    let wide = widened(&narrow)?;
    let cfgs = [
        CellDetectConfig::default(),
        config(50, &[40.0, 20.0, 10.0, 5.0], 1),
        config(40, &[30.0, 15.0], 3),
        config(64, &[60.0], usize::MAX),
    ];
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    for image in [&narrow, &wide] {
        let grid = full_grid(image);
        for cfg in &cfgs {
            let nx = image.width().div_ceil(cfg.cell_size);
            let ny = image.height().div_ceil(cfg.cell_size);
            let mask: Vec<bool> = (0..nx * ny).map(|i| i % 3 == 1).collect();
            for occupancy in [None, Some(&mask[..])] {
                let expected = fast_detect_cells_u8(image, cfg, occupancy);
                fast_detect_cells_u8_into(image, cfg, grid, occupancy, &mut scratch, &mut out)?;
                // The output groups cells by cell row; the stable sort keeps
                // the order inside each cell.
                out.sort_by_key(|k| k.cell_id);
                assert!(!expected.is_empty());
                assert_eq!(
                    out,
                    expected,
                    "width {}, cell size {}",
                    image.width(),
                    cfg.cell_size
                );
            }
        }
    }
    Ok(())
}

#[test]
fn into_matches_a_per_cell_reference_with_roi_inset_mask_and_suppression() -> TestResult {
    let image = frame("mh01_frame1.png");
    let inside = rect(13, 7, 700, 450);
    // Clipped to 152 x 180 px: the last cell column is 8 px wide.
    let partly_outside = rect(600, 300, 400, 400);
    let full = full_grid(&image).roi;
    // On the widened frame the in-block filter of the row kernel runs, and
    // its 16 px blocks cross the ROI and inset edges.
    let wide = widened(&image)?;
    let wide_inside = Rect { w: 780, ..inside };
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    for (image, roi, border, inset, target) in [
        (&image, full, 3, 0, 1),
        (&image, full, 3, 0, 2),
        (&image, full, 8, 0, 4),
        (&image, inside, 3, 2, 1),
        (&image, inside, 3, 3, 4),
        (&image, inside, 3, 2, 2),
        (&image, inside, 3, 0, usize::MAX),
        (&image, inside, 8, 2, 2),
        (&image, partly_outside, 3, 0, usize::MAX),
        (&image, partly_outside, 3, 3, 1),
        // Inset 4 leaves no pixel in the 8 px column.
        (&image, partly_outside, 3, 4, usize::MAX),
        (&image, partly_outside, 8, 1, 4),
        (&wide, wide_inside, 3, 3, 2),
        (&wide, wide_inside, 8, 1, usize::MAX),
    ] {
        let cfg = CellDetectConfig {
            border,
            ..config(48, &[40.0, 20.0, 10.0, 5.0], target)
        };
        let w = roi.w.min(image.width() - roi.x);
        let h = roi.h.min(image.height() - roi.y);
        let cells = w.div_ceil(48) * h.div_ceil(48);
        let mask: Vec<bool> = (0..cells).map(|i| (i / 3) % 2 == 0).collect();
        // The reference cannot suppress on the widened frame;
        // `suppression_on_a_wide_image_matches_the_same_pixels_in_a_narrow_one`
        // covers suppression there.
        let modes: &[bool] = if image.width() < 800 {
            &[false, true]
        } else {
            &[false]
        };
        for &nms in modes {
            let grid = CellGridOptions::new(roi)
                .with_cell_inset(inset)
                .with_suppress_non_maxima(nms);
            for occupancy in [None, Some(&mask[..])] {
                let expected = reference_cells(image, &cfg, grid, occupancy);
                fast_detect_cells_u8_into(image, &cfg, grid, occupancy, &mut scratch, &mut out)?;
                out.sort_by_key(|k| k.cell_id);
                assert!(!expected.is_empty());
                assert_eq!(
                    out,
                    expected,
                    "width {}, roi {roi:?}, border {border}, inset {inset}, nms {nms}, target {target}",
                    image.width()
                );
            }
        }
    }
    Ok(())
}

/// The reference keeps the stable top-k sort of the per-cell detector that
/// `fast_detect_cells_u8` replaced, so this pins its output to that one.
fn assert_matches_the_per_cell_reference(cell_size: usize) -> TestResult {
    let narrow = frame("mh01_frame1.png");
    // On the widened frame the in-block filter of the row kernel runs, and
    // its 16 px blocks cross cell edges.
    let wide = widened(&narrow)?;
    for image in [&narrow, &wide] {
        let full = full_grid(image);
        let cells = image.width().div_ceil(cell_size) * image.height().div_ceil(cell_size);
        let mask: Vec<bool> = (0..cells).map(|i| (i / 3) % 2 == 0).collect();
        for (border, target) in [(3, 1), (3, 2), (8, 4), (3, usize::MAX)] {
            let cfg = CellDetectConfig {
                border,
                ..config(cell_size, &[40.0, 20.0, 10.0, 5.0], target)
            };
            for occupancy in [None, Some(&mask[..])] {
                let expected = reference_cells(image, &cfg, full, occupancy);
                assert!(!expected.is_empty());
                assert_eq!(
                    fast_detect_cells_u8(image, &cfg, occupancy),
                    expected,
                    "width {}, border {border}, target {target}",
                    image.width()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn allocating_detector_matches_the_per_cell_reference() -> TestResult {
    assert_matches_the_per_cell_reference(48)
}

/// 480 = 9 * 50 + 30, so the last cell row is 30 px tall; the last cell
/// column of the 752 px frame, 750..752, lies inside the 3 px margin.
#[test]
fn allocating_detector_matches_the_reference_on_partial_last_cells() -> TestResult {
    assert_matches_the_per_cell_reference(50)
}

/// 480 = 9 * 53 + 3, so the last cell row lies inside the border margin.
#[test]
fn allocating_detector_matches_the_reference_with_a_last_cell_row_in_the_border() -> TestResult {
    assert_matches_the_per_cell_reference(53)
}

#[test]
fn suppression_on_a_wide_image_matches_the_same_pixels_in_a_narrow_one() -> TestResult {
    let narrow = frame("mh01_frame1.png");
    let wide = widened(&narrow)?;
    // The region is the same pixels in both images, away from the right edge.
    let roi = rect(0, 0, 700, 480);
    let mut scratch = CellDetectScratch::default();
    let mut from_wide = Vec::new();
    let mut from_narrow = Vec::new();
    for (inset, target) in [(0, usize::MAX), (3, usize::MAX), (3, 1)] {
        let cfg = config(48, &[40.0, 20.0, 10.0, 5.0], target);
        let grid = CellGridOptions::new(roi)
            .with_cell_inset(inset)
            .with_suppress_non_maxima(true);
        fast_detect_cells_u8_into(&wide, &cfg, grid, None, &mut scratch, &mut from_wide)?;
        fast_detect_cells_u8_into(&narrow, &cfg, grid, None, &mut scratch, &mut from_narrow)?;
        assert!(!from_narrow.is_empty());
        assert_eq!(from_wide, from_narrow, "inset {inset}, target {target}");
    }
    Ok(())
}

#[test]
fn isolated_peaks_count_only_inside_their_inset_cells() -> TestResult {
    let size: ImageSize = [192, 128].into();
    let mut pixels = vec![0u8; size.width * size.height];
    // Cells 2 and 5 start at x = 114 and test x from 117 on: the peak at
    // x = 115 is in the inset band, the one at x = 117 on the first column.
    for (x, y) in [(30, 30), (80, 30), (115, 30), (30, 80), (80, 80), (117, 80)] {
        pixels[y * size.width + x] = 255;
    }
    let image = Image::new(size, pixels)?;
    let cfg = config(50, &[40.0, 20.0, 10.0, 5.0], 1);
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    for suppress in [false, true] {
        let grid = CellGridOptions::new(rect(14, 14, 150, 100))
            .with_cell_inset(3)
            .with_suppress_non_maxima(suppress);
        fast_detect_cells_u8_into(&image, &cfg, grid, None, &mut scratch, &mut out)?;
        let mut found: Vec<(u32, [f32; 2])> = out.iter().map(|k| (k.cell_id, k.xy)).collect();
        found.sort_by_key(|f| f.0);
        assert_eq!(
            found,
            [
                (0, [30.0, 30.0]),
                (1, [80.0, 30.0]),
                (3, [30.0, 80.0]),
                (4, [80.0, 80.0]),
                (5, [117.0, 80.0])
            ],
            "suppress {suppress}"
        );
    }
    Ok(())
}

#[test]
fn a_full_mask_gives_no_keypoints() -> TestResult {
    let image = frame("mh01_frame1.png");
    let cfg = config(50, &[20.0], 2);
    let full = full_grid(&image);
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    fast_detect_cells_u8_into(&image, &cfg, full, None, &mut scratch, &mut out)?;
    assert!(!out.is_empty());

    let mask = vec![true; image.width().div_ceil(50) * image.height().div_ceil(50)];
    fast_detect_cells_u8_into(&image, &cfg, full, Some(&mask), &mut scratch, &mut out)?;
    assert!(out.is_empty());
    Ok(())
}

#[test]
fn a_roi_outside_the_image_gives_no_keypoints() -> TestResult {
    let image = frame("mh01_frame1.png");
    let cfg = config(50, &[20.0], 2);
    let outside = CellGridOptions::new(rect(1000, 0, 64, 64));
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    fast_detect_cells_u8_into(&image, &cfg, outside, None, &mut scratch, &mut out)?;
    assert!(out.is_empty());
    Ok(())
}

#[test]
fn a_target_of_zero_gives_no_keypoints() -> TestResult {
    let image = frame("mh01_frame1.png");
    let full = full_grid(&image);
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    let keep_two = config(50, &[20.0], 2);
    fast_detect_cells_u8_into(&image, &keep_two, full, None, &mut scratch, &mut out)?;
    assert!(!out.is_empty());

    let keep_none = config(50, &[20.0], 0);
    fast_detect_cells_u8_into(&image, &keep_none, full, None, &mut scratch, &mut out)?;
    assert!(out.is_empty());
    assert!(fast_detect_cells_u8(&image, &keep_none, None).is_empty());
    Ok(())
}

#[test]
fn invalid_arguments_are_errors_and_clear_the_output() {
    let image = frame("mh01_frame1.png");
    let grid = full_grid(&image);
    let mut scratch = CellDetectScratch::default();
    let stale = CellKeypoint {
        xy: [1.0, 1.0],
        response: 1.0,
        cell_id: 0,
    };
    let mut out = Vec::new();
    let mut run = |cfg: &CellDetectConfig, grid: CellGridOptions, occupancy: Option<&[bool]>| {
        out.push(stale);
        let result =
            fast_detect_cells_u8_into(&image, cfg, grid, occupancy, &mut scratch, &mut out);
        assert!(out.is_empty());
        result
    };

    assert_eq!(
        run(&config(50, &[], 1), grid, None),
        Err(CellDetectError::EmptyThresholdCascade)
    );
    assert_eq!(
        run(&config(0, &[20.0], 1), grid, None),
        Err(CellDetectError::ZeroCellSize)
    );
    let cfg = config(50, &[20.0], 1);
    assert_eq!(
        run(&cfg, grid.with_cell_inset(25), None),
        Err(CellDetectError::CellInsetTooLarge {
            cell_inset: 25,
            cell_size: 50
        })
    );
    // A region outside the image has no cell, so only an empty mask fits.
    let outside = CellGridOptions::new(rect(1000, 0, 64, 64));
    assert_eq!(
        run(&cfg, outside, Some(&[false; 5])),
        Err(CellDetectError::OccupancyLength {
            expected: 0,
            got: 5
        })
    );
    assert_eq!(run(&cfg, outside, Some(&[])), Ok(()));
    // 752 x 480 in 50 px cells is a 16 x 10 grid.
    assert_eq!(
        run(&cfg, grid, Some(&[false; 150])),
        Err(CellDetectError::OccupancyLength {
            expected: 160,
            got: 150
        })
    );
}

#[test]
fn grid_options_start_with_no_inset_or_suppression_and_take_them() {
    let roi = rect(13, 7, 700, 450);
    let grid = CellGridOptions::new(roi);
    let options = |cell_inset, suppress_non_maxima| CellGridOptions {
        roi,
        cell_inset,
        suppress_non_maxima,
    };
    assert_eq!(grid, options(0, false));
    assert_eq!(grid.with_cell_inset(3), options(3, false));
    assert_eq!(
        grid.with_cell_inset(3).with_suppress_non_maxima(true),
        options(3, true)
    );
    assert_eq!(
        grid.with_suppress_non_maxima(true)
            .with_suppress_non_maxima(false),
        grid
    );
}

/// A corner at `(x, y)` as the row kernel emits it.
fn corner(x: usize, y: usize, response: f32) -> ([usize; 2], f32) {
    ([y, x], response)
}

#[test]
fn suppression_keeps_strict_maxima_and_clamps_the_neighbourhood_at_the_cell_edge() {
    let xs = 8..40;
    let ys = 8..32;
    let mut scores = Vec::new();
    let mut keep = Vec::new();
    let mut run = [
        corner(10, 10, 0.5),
        corner(11, 11, 0.3), // diagonal neighbour of a stronger corner
        corner(20, 20, 0.4), // equal pair: neither is a strict maximum
        corner(21, 20, 0.4),
        corner(8, 15, 0.1),  // on the cell's left edge
        corner(39, 31, 0.2), // bottom-right pixel of the cell
        corner(30, 12, 0.2), // two pixels from the next corner
        corner(32, 12, 0.9),
    ];
    let n = suppress_non_maxima_cell(&mut run, xs.clone(), ys.clone(), &mut scores, &mut keep);
    assert_eq!(
        run[..n],
        [
            corner(10, 10, 0.5),
            corner(8, 15, 0.1),
            corner(39, 31, 0.2),
            corner(30, 12, 0.2),
            corner(32, 12, 0.9),
        ]
    );

    // The scratch carries no scores from the previous call: a weak corner
    // where a strong one was suppresses nothing.
    let mut run = [corner(11, 10, 0.05), corner(21, 20, 0.05)];
    let n = suppress_non_maxima_cell(&mut run, xs, ys, &mut scores, &mut keep);
    assert_eq!(n, 2);
    assert!(scores.iter().all(|&s| s == 0.0));
}
