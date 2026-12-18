//! Court-line refinement on a real frame. Skipped unless LINES_GRAY (1920×1080 gray raw) and
//! LINES_SETUP ({"points": [[u, v, courtX, courtY], ...]}) are set; LINES_OUT gets the lines.
use ba_core::court::{CourtPoint, Homography, Px};
use ba_core::lines::{court_segments, match_ratio, refine, LineMap};
use serde_json::Value;

#[test]
fn refine_on_real_frame() {
    let (Ok(g), Ok(s)) = (std::env::var("LINES_GRAY"), std::env::var("LINES_SETUP")) else {
        return;
    };
    let luma = std::fs::read(g).unwrap();
    let map = LineMap::new(&luma, 1920, 1080).unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(s).unwrap()).unwrap();
    let f = |v: &Value| v.as_f64().unwrap();
    let pts = v["points"].as_array().unwrap();
    let img: Vec<Px> = pts.iter().map(|p| Px::new(f(&p[0]), f(&p[1]))).collect();
    let court: Vec<CourtPoint> = pts
        .iter()
        .map(|p| CourtPoint::new(f(&p[2]), f(&p[3])))
        .collect();
    println!("before {:?}", match_ratio(&map, &img, &court, 3.0));
    let r = refine(&map, &img, &court);
    let (final_img, label) = match &r {
        Some(r) => {
            println!("after {:.2} (from {:.2})", r.match_after, r.match_before);
            (r.image.clone(), "refined")
        }
        None => {
            println!("no improvement");
            (img.clone(), "original")
        }
    };
    for (a, b) in img.iter().zip(&final_img) {
        println!("({:.0},{:.0}) -> ({:.0},{:.0})", a.x, a.y, b.x, b.y);
    }
    if let Ok(out) = std::env::var("LINES_OUT") {
        let h = Homography::fit(&final_img, &court).unwrap();
        let mut s = String::new();
        for (a, b) in court_segments() {
            for k in 0..=80 {
                let t = k as f64 / 80.0;
                if let Some(p) = h.unproject(CourtPoint::new(
                    a.x + (b.x - a.x) * t,
                    a.y + (b.y - a.y) * t,
                )) {
                    if p.x > 2.0 && p.y > 2.0 && p.x < 1916.0 && p.y < 1076.0 {
                        s += &format!("{:.0} {:.0} cyan\n", p.x, p.y);
                    }
                }
            }
        }
        std::fs::write(out, s).unwrap();
        println!("{label}");
    }
}

/// Court found on its own in a real frame. Skipped unless LINES_GRAY (1920×1080 gray raw) is
/// set; LINES_OUT gets the found court's lines as "x y colour" rows.
#[test]
fn detect_on_real_frame() {
    let Ok(g) = std::env::var("LINES_GRAY") else {
        return;
    };
    let luma = std::fs::read(g).unwrap();
    let map = LineMap::new(&luma, 1920, 1080).unwrap();
    let t = std::time::Instant::now();
    let d = ba_core::lines::detect_court(&map);
    println!("detect took {:?}", t.elapsed());
    let Some(d) = d else {
        println!("none");
        return;
    };
    println!("matched {:.2}", d.matched);
    for (p, c) in d.image.iter().zip(&d.court) {
        println!("({:.0},{:.0}) = court ({}, {})", p.x, p.y, c.x, c.y);
    }
    if let Ok(out) = std::env::var("LINES_OUT") {
        let h = Homography::fit(&d.image, &d.court).unwrap();
        let mut s = String::new();
        for (a, b) in court_segments() {
            for k in 0..=200 {
                let t = k as f64 / 200.0;
                if let Some(p) = h.unproject(CourtPoint::new(
                    a.x + (b.x - a.x) * t,
                    a.y + (b.y - a.y) * t,
                )) {
                    if p.x > 2.0 && p.y > 2.0 && p.x < 1916.0 && p.y < 1076.0 {
                        s += &format!("{:.0} {:.0}\n", p.x, p.y);
                    }
                }
            }
        }
        if let Some(p) = h.unproject(CourtPoint::new(0.0, 0.0)) {
            s += &format!("O {:.0} {:.0}\n", p.x, p.y);
        }
        std::fs::write(out, s).unwrap();
    }
}
