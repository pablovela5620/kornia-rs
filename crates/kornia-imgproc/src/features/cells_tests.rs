//! Tests for the cell rows of `fast_detect_cells_u8`.

use super::{fast_detect_cells_u8, fast_detect_rect_u8, CellDetectConfig, CellKeypoint, Rect};
use crate::test_fixtures::frame;
use kornia_image::Image;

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

fn config(cell_size: usize, cascade: &[f32], target_per_cell: usize) -> CellDetectConfig {
    CellDetectConfig {
        cell_size,
        threshold_cascade: cascade.to_vec(),
        target_per_cell,
        ..Default::default()
    }
}

/// One cell at a time through `fast_detect_rect_u8`: the per-cell threshold
/// cascade and mask written out directly.
fn reference_cells(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    occupancy: Option<&[bool]>,
) -> Vec<CellKeypoint> {
    let nx = image.width().div_ceil(cfg.cell_size);
    let ny = image.height().div_ceil(cfg.cell_size);
    let mut out = Vec::new();
    for cell in 0..nx * ny {
        if occupancy.is_some_and(|occ| occ[cell]) {
            continue;
        }
        let rect = Rect {
            x: (cell % nx) * cfg.cell_size,
            y: (cell / nx) * cfg.cell_size,
            w: cfg.cell_size,
            h: cfg.cell_size,
        };
        let mut corners = Vec::new();
        for &threshold in &cfg.threshold_cascade {
            corners = fast_detect_rect_u8(image, rect, threshold, cfg.arc_length, cfg.border);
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

/// The reference keeps the stable top-k sort of the per-cell detector that
/// `fast_detect_cells_u8` replaced, so this pins its output to that one.
fn assert_matches_the_per_cell_reference(cell_size: usize) -> TestResult {
    let narrow = frame("mh01_frame1.png");
    // On the widened frame the in-block filter of the row kernel runs, and
    // its 16 px blocks cross cell edges.
    let wide = widened(&narrow)?;
    for image in [&narrow, &wide] {
        let cells = image.width().div_ceil(cell_size) * image.height().div_ceil(cell_size);
        let mask: Vec<bool> = (0..cells).map(|i| (i / 3) % 2 == 0).collect();
        for (border, target) in [(3, 1), (3, 2), (8, 4), (3, usize::MAX)] {
            let cfg = CellDetectConfig {
                border,
                ..config(cell_size, &[40.0, 20.0, 10.0, 5.0], target)
            };
            for occupancy in [None, Some(&mask[..])] {
                let expected = reference_cells(image, &cfg, occupancy);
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
fn a_target_of_zero_gives_no_keypoints() {
    let image = frame("mh01_frame1.png");
    assert!(!fast_detect_cells_u8(&image, &config(50, &[20.0], 2), None).is_empty());
    assert!(fast_detect_cells_u8(&image, &config(50, &[20.0], 0), None).is_empty());
}
