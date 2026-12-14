//! `OrbDetector::describe_u8_into` and `PreparedOrbU8::describe_into`:
//! orientation and rBRIEF at caller-supplied keypoints on one u8 level.
//!
//! The reference descriptors come from `tests/data/orb_opencv.bin`, written
//! by `benches/opencv_orb_fixtures.py` (part A: every keypoint and
//! descriptor of the reference ORB on `mh01_frame1.png`).

use std::error::Error;
use std::path::PathBuf;

use kornia_image::Image;
use kornia_imgproc::features::{
    hamming_distance, OrbDetector, OrbFeatures, OrbScratch, PreparedOrbU8,
};

type TestResult = Result<(), Box<dyn Error>>;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data")
}

fn mh01_frame1() -> Result<Image<u8, 1>, Box<dyn Error>> {
    let png = kornia_io::png::read_image_png_mono8(data_dir().join("mh01_frame1.png"))?;
    Ok(Image::new(png.size(), png.as_slice().to_vec())?)
}

/// Checkerboard of 16 px blocks plus xorshift noise, so FAST finds corners.
fn make_textured_u8(w: usize, h: usize) -> Result<Image<u8, 1>, Box<dyn Error>> {
    let mut state = 0x1234_5678_u32;
    let data: Vec<u8> = (0..w * h)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let (x, y) = (i % w, i / w);
            let block = if ((x / 16) + (y / 16)) % 2 == 0 {
                40
            } else {
                200
            };
            block + (state % 24) as u8
        })
        .collect();
    Ok(Image::<u8, 1>::new([w, h].into(), data)?)
}

fn single_scale(n_keypoints: usize) -> OrbDetector {
    OrbDetector {
        n_scales: 1,
        n_keypoints,
        ..OrbDetector::default()
    }
}

/// Mean and order statistics of Hamming distances, printed so that a run
/// with `--nocapture` shows the numbers the PR quotes.
fn report_distances(name: &str, dists: &[u32]) -> f32 {
    let mut sorted = dists.to_vec();
    sorted.sort_unstable();
    let at = |p: usize| sorted[sorted.len().saturating_sub(1) * p / 100];
    let mean = sorted.iter().sum::<u32>() as f32 / sorted.len().max(1) as f32;
    eprintln!(
        "{name}: n={} mean={mean:.2} median={} p95={} p99={} max={}",
        sorted.len(),
        at(50),
        at(95),
        at(99),
        at(100)
    );
    mean
}

fn assert_same_features(a: &OrbFeatures, b: &OrbFeatures) {
    assert_eq!(a.keypoints_xy, b.keypoints_xy);
    assert_eq!(a.orientations, b.orientations);
    assert_eq!(a.descriptors, b.descriptors);
    assert_eq!(a.octaves, b.octaves);
}

/// Keypoints of the single-scale u8 detector, described again at the same
/// positions, give the detector's bits: same blur, angle and pattern.
#[test]
fn describe_u8_matches_detector_at_its_keypoints() -> TestResult {
    for img in [make_textured_u8(320, 240)?, mh01_frame1()?] {
        let orb = single_scale(500);
        let mut scratch = OrbScratch::default();
        let mut detected = OrbFeatures::default();
        orb.detect_and_extract_u8_into(&img, &mut scratch, &mut detected)?;
        assert!(detected.len() > 50, "only {} keypoints", detected.len());

        let (mut described, mut mask) = (OrbFeatures::default(), Vec::new());
        orb.describe_u8_into(
            &img,
            &detected.keypoints_xy,
            &mut scratch,
            &mut described,
            &mut mask,
        )?;
        assert_eq!(mask.len(), detected.len());
        assert!(mask.iter().all(|&m| m));
        assert_same_features(&detected, &described);
    }
    Ok(())
}

/// Same keypoints, scale 1: the u8 path keeps the same keypoints as the f32
/// `extract` path, and its descriptors match theirs. The bits differ where
/// the two blurs order two nearly equal pixels differently: a u8 blur makes
/// ties in flat regions, which the f32 blur breaks either way. Measured on
/// this frame (aarch64): mean 4.0 bits, median 3, and for 998 of 999
/// keypoints the nearest f32 descriptor is the one of the same keypoint.
#[test]
fn describe_u8_matches_f32_extract_at_same_scale() -> TestResult {
    let img = mh01_frame1()?;
    let orb = single_scale(1000);
    let detected = orb.detect_and_extract_u8(&img)?;
    // Sub-pixel and border keypoints exercise the rounding and the mask.
    let (w, h) = (img.width() as f32, img.height() as f32);
    let mut keypoints = detected.keypoints_xy.clone();
    keypoints.extend([
        [19.4, 100.0],
        [20.0, 20.0],
        [w - 20.0, h - 20.0],
        [w - 19.0, h - 20.0],
        [300.49, 200.51],
        [f32::NAN, 100.0],
    ]);

    let mut scratch = OrbScratch::default();
    let (mut u8_out, mut u8_mask) = (OrbFeatures::default(), Vec::new());
    orb.describe_u8_into(&img, &keypoints, &mut scratch, &mut u8_out, &mut u8_mask)?;

    let mut f32_img = Image::<f32, 1>::from_size_val(img.size(), 0.0)?;
    for (d, &s) in f32_img.as_slice_mut().iter_mut().zip(img.as_slice()) {
        *d = s as f32 / 255.0;
    }
    let rows_cols: Vec<(f32, f32)> = keypoints.iter().map(|&[x, y]| (y, x)).collect();
    let scales = vec![1.0; keypoints.len()];
    // `extract` takes the angles; use the u8 path's so only the blur differs.
    let mut angles = vec![0.0; keypoints.len()];
    let mut kept = u8_out.orientations.iter();
    for (angle, &keep) in angles.iter_mut().zip(&u8_mask) {
        if keep {
            *angle = *kept.next().ok_or("fewer angles than kept keypoints")?;
        }
    }
    let (f32_desc, f32_mask) = orb.extract(&f32_img, &rows_cols, &scales, &angles)?;

    assert_eq!(u8_mask, f32_mask);
    assert_eq!(
        &u8_mask[u8_mask.len() - 6..],
        [false, true, true, false, true, false]
    );
    assert_eq!(u8_out.descriptors.len(), f32_desc.len());
    let n = u8_out.descriptors.len();
    let dists: Vec<u32> = u8_out
        .descriptors
        .iter()
        .zip(&f32_desc)
        .map(|(a, b)| hamming_distance(a, b))
        .collect();
    let mean = report_distances("u8 vs f32 extract", &dists);
    assert!(mean < 6.0, "mean Hamming distance {mean} bits");
    let nearest_is_same = u8_out
        .descriptors
        .iter()
        .enumerate()
        .filter(|&(i, a)| {
            let nearest = f32_desc
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| hamming_distance(a, b));
            nearest.map(|(j, _)| j) == Some(i)
        })
        .count();
    eprintln!("u8 vs f32 extract: nearest is same keypoint for {nearest_is_same} of {n}");
    assert!(100 * nearest_is_same >= 99 * n, "{nearest_is_same} of {n}");
    Ok(())
}

/// Keypoints are kept only if their rounded position is at least 20 px
/// inside every border; non-finite and huge coordinates are dropped.
#[test]
fn describe_u8_masks_borders_and_reuses_scratch() -> TestResult {
    let orb = OrbDetector::default();
    let mut scratch = OrbScratch::default();
    let (mut out, mut mask) = (OrbFeatures::default(), Vec::new());

    let img = make_textured_u8(128, 96)?;
    orb.describe_u8_into(&img, &[], &mut scratch, &mut out, &mut mask)?;
    assert!(out.is_empty() && mask.is_empty());

    let keypoints = [
        [19.4, 48.0],          // rounds to 19 < 20: dropped
        [20.0, 20.0],          // top-left limit: kept
        [108.0, 76.0],         // bottom-right limit (128 - 20, 96 - 20): kept
        [109.0, 76.0],         // one past the limit: dropped
        [f32::NAN, 48.0],      // dropped
        [f32::INFINITY, 48.0], // dropped
        [1e30, 48.0],          // dropped
        [-1e30, 48.0],         // dropped
        [64.3, 47.6],          // interior, sub-pixel: kept
    ];
    orb.describe_u8_into(&img, &keypoints, &mut scratch, &mut out, &mut mask)?;
    assert_eq!(
        mask,
        [false, true, true, false, false, false, false, false, true]
    );
    assert_eq!(
        out.keypoints_xy,
        [[20.0, 20.0], [108.0, 76.0], [64.3, 47.6]]
    );
    assert_eq!(out.octaves, [0, 0, 0]);
    assert_eq!(out.orientations.len(), 3);
    assert_eq!(out.descriptors.len(), 3);

    // A 40x40 image has one valid pixel, a 39x39 image none; the scratch
    // shrinks and grows between calls.
    let img40 = make_textured_u8(40, 40)?;
    orb.describe_u8_into(
        &img40,
        &[[20.0, 20.0], [19.0, 20.0]],
        &mut scratch,
        &mut out,
        &mut mask,
    )?;
    assert_eq!(mask, [true, false]);
    assert_eq!(out.len(), 1);

    let img39 = make_textured_u8(39, 39)?;
    orb.describe_u8_into(&img39, &[[20.0, 20.0]], &mut scratch, &mut out, &mut mask)?;
    assert_eq!(mask, [false]);
    assert!(out.is_empty());

    // Empty images: nothing to blur and no keypoint kept, also when the
    // blur is prepared without keypoints.
    for (w, h) in [(0, 0), (0, 32), (32, 0)] {
        let empty = make_textured_u8(w, h)?;
        orb.prepare_describe_u8(&empty, &mut scratch)?
            .describe_into(&[[0.0, 0.0]], &mut out, &mut mask);
        assert_eq!(mask, [false]);
        assert!(out.is_empty());
    }

    // The larger image again, after the scratch held smaller levels.
    let (mut again, mut again_mask) = (OrbFeatures::default(), Vec::new());
    orb.describe_u8_into(&img, &keypoints, &mut scratch, &mut again, &mut again_mask)?;
    let mut fresh = OrbScratch::default();
    orb.describe_u8_into(&img, &keypoints, &mut fresh, &mut out, &mut mask)?;
    assert_eq!(again_mask, mask);
    assert_same_features(&again, &out);
    Ok(())
}

/// One blur serves many keypoint batches, also from several threads at once.
#[test]
fn prepared_describe_matches_one_shot_and_is_send_sync() -> TestResult {
    fn assert_copy_send_sync<T: Copy + Send + Sync>() {}
    assert_copy_send_sync::<PreparedOrbU8<'static>>();

    let img = mh01_frame1()?;
    let orb = single_scale(1000);
    let keypoints = orb.detect_and_extract_u8(&img)?.keypoints_xy;
    let batches: Vec<&[[f32; 2]]> = keypoints.chunks(97).collect();

    let mut one_shot = Vec::new();
    let mut scratch = OrbScratch::default();
    for batch in &batches {
        let (mut out, mut mask) = (OrbFeatures::default(), Vec::new());
        orb.describe_u8_into(&img, batch, &mut scratch, &mut out, &mut mask)?;
        one_shot.push((out, mask));
    }

    let mut prepared_scratch = OrbScratch::default();
    let prepared = orb.prepare_describe_u8(&img, &mut prepared_scratch)?;
    let threaded: Vec<(OrbFeatures, Vec<bool>)> = std::thread::scope(|s| {
        let handles: Vec<_> = batches
            .iter()
            .map(|batch| {
                s.spawn(move || {
                    let (mut out, mut mask) = (OrbFeatures::default(), Vec::new());
                    prepared.describe_into(batch, &mut out, &mut mask);
                    (out, mask)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "describe worker panicked"))
            .collect::<Result<_, _>>()
    })?;

    assert_eq!(threaded.len(), one_shot.len());
    for ((a, a_mask), (b, b_mask)) in one_shot.iter().zip(&threaded) {
        assert_eq!(a_mask, b_mask);
        assert_same_features(a, b);
    }
    Ok(())
}

/// Reference keypoint record of `orb_opencv.bin`.
struct RefRecord {
    x: f32,
    y: f32,
    octave: u32,
    desc: [u8; 32],
}

fn reference_full_frame() -> Result<Vec<RefRecord>, Box<dyn Error>> {
    let bytes = std::fs::read(data_dir().join("orb_opencv.bin"))?;
    let u32_at = |o: usize| -> Result<u32, Box<dyn Error>> {
        Ok(u32::from_le_bytes(bytes[o..o + 4].try_into()?))
    };
    let f32_at = |o: usize| -> Result<f32, Box<dyn Error>> { Ok(f32::from_bits(u32_at(o)?)) };
    const RECORD: usize = 5 * 4 + 32;
    let n = u32_at(0)? as usize;
    (0..n)
        .map(|i| {
            let o = 4 + i * RECORD;
            Ok(RefRecord {
                x: f32_at(o)?,
                y: f32_at(o + 4)?,
                octave: u32_at(o + 8)?,
                desc: bytes[o + 20..o + RECORD].try_into()?,
            })
        })
        .collect()
}

/// At the reference's octave-0 keypoints, the u8 descriptors are close to
/// the reference descriptors. The reference blurs with float taps and
/// computes its angle in degrees with a polynomial arctangent, so a few
/// bits flip. Measured (aarch64): 217 keypoints, mean 0.92 bits, max 6.
#[test]
fn describe_u8_matches_reference_descriptors() -> TestResult {
    let img = mh01_frame1()?;
    let reference: Vec<RefRecord> = reference_full_frame()?
        .into_iter()
        .filter(|r| r.octave == 0)
        .collect();
    assert!(reference.len() > 100, "{} records", reference.len());
    let keypoints: Vec<[f32; 2]> = reference.iter().map(|r| [r.x, r.y]).collect();

    let orb = OrbDetector::default();
    let (mut scratch, mut out, mut mask) =
        (OrbScratch::default(), OrbFeatures::default(), Vec::new());
    orb.describe_u8_into(&img, &keypoints, &mut scratch, &mut out, &mut mask)?;
    // The reference keeps keypoints 31 px inside, so none hits the 20 px border.
    assert!(mask.iter().all(|&m| m));

    let dists: Vec<u32> = out
        .descriptors
        .iter()
        .zip(&reference)
        .map(|(d, r)| hamming_distance(d, &r.desc))
        .collect();
    let mean = report_distances("u8 vs reference", &dists);
    let max = dists.iter().copied().max().unwrap_or(0);
    assert!(mean <= 2.0, "mean Hamming distance {mean} bits");
    assert!(max <= 10, "max Hamming distance {max} bits");
    Ok(())
}
