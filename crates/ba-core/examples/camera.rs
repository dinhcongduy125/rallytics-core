//! The camera recovered from a court calibration (focal length, where it stands):
//! `cargo run --release -p ba-core --example camera -- WIDTH HEIGHT setup.json...`
//! Each setup.json has "points": [[px, py, court_x, court_y], ...].
use ba_core::{Camera, CourtPoint, Px};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (w, h): (f64, f64) = (
        args[1].parse().expect("width"),
        args[2].parse().expect("height"),
    );
    for path in &args[3..] {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("read")).expect("json");
        let pts = v["points"].as_array().expect("points");
        let f = |x: &serde_json::Value| x.as_f64().expect("number");
        let image: Vec<Px> = pts.iter().map(|p| Px::new(f(&p[0]), f(&p[1]))).collect();
        let court: Vec<CourtPoint> = pts
            .iter()
            .map(|p| CourtPoint::new(f(&p[2]), f(&p[3])))
            .collect();
        match Camera::fit(&image, &court, w, h) {
            Some(c) => {
                let at = c.centre();
                println!(
                    "{path}: f={:.0}px ({:.0}° across) at x={:.2} y={:.2} z={:.2} m, rms {:.1}px",
                    c.focal_px,
                    2.0 * (w / 2.0 / c.focal_px).atan().to_degrees(),
                    at[0],
                    at[1],
                    at[2],
                    c.rms_px
                );
            }
            None => println!("{path}: no camera"),
        }
    }
}
