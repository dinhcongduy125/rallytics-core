//! The app's court search on one video, from frames on disk: the same frames in the same
//! order as `SetupModel.findCourt` looks at them, the same thresholds, and the court most of
//! them agree on. To measure the detector on many clips without a simulator:
//! `cargo run --release -p ba-core --example court_clip -- WIDTH HEIGHT OUT.ppm frame0.rgb ...`
//! Frames are raw RGB in the app's order (0.50, 0.38, 0.62, 0.25, 0.75, 0.15, 0.85, 0.05 of
//! the clip). Prints one JSON line; with OUT.ppm not "-", draws the court found on its frame.
use ba_core::lines::{agreed_court, court_segments, find_court, Detected};
use ba_core::{Camera, CourtPoint, Homography};

/// As `CalibrationView.poorMatch` / `goodMatch` and `SetupModel.sureFrames`.
const POOR: f64 = 0.45;
const GOOD: f64 = 0.65;
const SURE: usize = 3;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let w: usize = args[1].parse().expect("width");
    let h: usize = args[2].parse().expect("height");
    let out = &args[3];
    let frames = &args[4..];
    // The usual look on every frame; the wide one only when that finds nothing (as the app).
    let mut result = None;
    let mut per_frame: Vec<String> = vec![];
    for wide in [false, true] {
        let mut found: Vec<(usize, Detected)> = vec![];
        for (k, path) in frames.iter().enumerate() {
            if found.len() >= SURE {
                let all: Vec<Detected> = found.iter().map(|f| f.1.clone()).collect();
                if agreed_court(&all, w, h).is_some_and(|(_, n)| n >= SURE) {
                    break;
                }
            }
            let rgb = std::fs::read(path).expect("frame");
            let d = find_court(&rgb, 3, w, h, wide);
            per_frame.push(d.as_ref().map_or("null".into(), |d| {
                format!("\"{}{:.3}\"", if wide { "W" } else { "" }, d.matched)
            }));
            if let Some(d) = d.filter(|d| d.matched >= POOR) {
                found.push((k, d));
            }
        }
        let all: Vec<Detected> = found.iter().map(|f| f.1.clone()).collect();
        result = agreed_court(&all, w, h)
            .filter(|&(i, n)| n >= 2 || all[i].matched >= GOOD)
            .map(|(i, n)| (found[i].0, found[i].1.clone(), n));
        if result.is_some() {
            break;
        }
    }
    let agreed = result;
    let Some((k, d, n)) = agreed else {
        println!("{{\"found\":false,\"frames\":[{}]}}", per_frame.join(","));
        return;
    };
    let hm = Homography::fit(&d.image, &d.court).expect("fit");
    // Landmarks in the picture, to compare two runs of the same clip.
    let marks: Vec<String> = [
        (3.05, 6.7),
        (3.05, 4.72),
        (3.05, 8.68),
        (0.0, 6.7),
        (6.1, 6.7),
    ]
    .iter()
    .map(|&(x, y)| {
        hm.unproject(CourtPoint::new(x, y))
            .map_or("null".into(), |p| format!("[{:.1},{:.1}]", p.x, p.y))
    })
    .collect();
    let pts: Vec<String> = d
        .image
        .iter()
        .zip(&d.court)
        .map(|(p, c)| format!("[{:.1},{:.1},{},{}]", p.x, p.y, c.x, c.y))
        .collect();
    println!(
        "{{\"found\":true,\"frame\":{k},\"matched\":{:.3},\"agreeing\":{n},\"marks\":[{}],\"points\":[{}],\"frames\":[{}]}}",
        d.matched,
        marks.join(","),
        pts.join(","),
        per_frame.join(",")
    );
    if out == "-" {
        return;
    }
    let mut rgb = std::fs::read(&frames[k]).expect("frame");
    for (a, b) in court_segments() {
        for s in 0..=3000 {
            let f = f64::from(s) / 3000.0;
            let c = CourtPoint::new(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f);
            let Some(p) = hm.unproject(c) else { continue };
            let (x, y) = (p.x.round() as i64, p.y.round() as i64);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        let i = (yy as usize * w + xx as usize) * 3;
                        rgb[i] = 255;
                        rgb[i + 1] = if c.y < 6.7 { 230 } else { 30 };
                        rgb[i + 2] = 0;
                    }
                }
            }
        }
    }
    // Where the net's top tape would be for a camera fitted to this court (cyan).
    if let Some(cam) = Camera::fit(&d.image, &d.court, w as f64, h as f64) {
        for s in 0..=600 {
            let x = 6.1 * f64::from(s) / 600.0;
            let Some(p) = cam.project([x, 6.7, 1.52]) else {
                continue;
            };
            let (x, y) = (p.x.round() as i64, p.y.round() as i64);
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                let i = (y as usize * w + x as usize) * 3;
                rgb[i] = 0;
                rgb[i + 1] = 255;
                rgb[i + 2] = 255;
            }
        }
    }
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.extend_from_slice(&rgb);
    std::fs::write(out, ppm).expect("write");
}
