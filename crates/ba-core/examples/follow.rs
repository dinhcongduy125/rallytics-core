//! Replays recorded detections through the tracker, from the picked moment forward, and says
//! how often each picked player was followed, with the moments a target was lost and found:
//! `cargo run --release -p ba-core --example follow -- setup.json detections.json`
//! (`SampleVideoTests` writes both: points, seed, others, startS; rows t, x, y, w, h, fx, fy, score.)
use ba_core::tracker::{Detection, Rect};
use ba_core::{CourtPoint, Homography, Px, Tracker, TrackerConfig};
use serde_json::Value;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let read = |p: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(p).expect("read")).expect("json")
    };
    let (setup, rows) = (read(&args[1]), read(&args[2]));
    let f = |v: &Value| v.as_f64().expect("number");
    let pts = setup["points"].as_array().expect("points");
    let img: Vec<Px> = pts.iter().map(|p| Px::new(f(&p[0]), f(&p[1]))).collect();
    let court: Vec<CourtPoint> = pts
        .iter()
        .map(|p| CourtPoint::new(f(&p[2]), f(&p[3])))
        .collect();
    let h = Homography::fit(&img, &court).expect("calibration");
    let mut tr = Tracker::new(h, 1920.0, TrackerConfig::default());
    let seed = setup["seed"].as_array().expect("seed");
    tr.seed(Px::new(f(&seed[0]), f(&seed[1])));
    let others: Vec<(String, usize)> = setup["others"]
        .as_array()
        .expect("others")
        .iter()
        .map(|o| {
            (
                o["role"].as_str().unwrap_or("?").to_string(),
                tr.add_target(Px::new(f(&o["x"]), f(&o["y"]))),
            )
        })
        .collect();
    let start = f(&setup["startS"]);
    let mut frames: Vec<(f64, Vec<Detection>)> = vec![];
    for r in rows.as_array().expect("rows") {
        let r: Vec<f64> = r.as_array().expect("row").iter().map(f).collect();
        if frames.last().is_none_or(|fr| (fr.0 - r[0]).abs() > 1e-6) {
            frames.push((r[0], vec![]));
        }
        if r.len() > 1 && r[2] + r[4] < 1080.0 * 0.995 {
            frames.last_mut().expect("frame").1.push(Detection {
                bbox: Rect {
                    x: r[1],
                    y: r[2],
                    w: r[3],
                    h: r[4],
                },
                foot: Px::new(r[5], r[6]),
                score: r[7],
                hist: vec![],
            });
        }
    }
    let targets: Vec<(String, usize)> = std::iter::once(("you".to_string(), 0))
        .chain(others)
        .collect();
    let mut seen = vec![0usize; targets.len()];
    let mut was = vec![true; targets.len()];
    let mut n = 0;
    for (t, dets) in frames.iter().filter(|fr| fr.0 >= start) {
        let states = tr.update(*t, dets);
        n += 1;
        if std::env::var("FOLLOW_AT").is_ok_and(|a| {
            a.split(',')
                .any(|a| (a.parse::<f64>().unwrap_or(-1.0) - t).abs() < 0.05)
        }) {
            println!(
                "-- {t:.1}s targets {:?}",
                targets
                    .iter()
                    .map(|(_, i)| tr.target_track(*i))
                    .collect::<Vec<_>>()
            );
            for s in &states {
                println!(
                    "   track {} at ({:.1}, {:.1}) observed {}",
                    s.id, s.pos.x, s.pos.y, s.observed
                );
            }
        }
        for (k, (role, i)) in targets.iter().enumerate() {
            let s = tr.target_state(*i, &states);
            if s.is_some() {
                seen[k] += 1;
            }
            if s.is_some() != was[k] {
                println!(
                    "{t:6.1}s {role} {}",
                    if s.is_some() {
                        format!("found at {:?}", s.map(|s| (s.pos.x, s.pos.y)))
                    } else {
                        "lost".into()
                    }
                );
                was[k] = s.is_some();
            }
        }
    }
    for (k, (role, _)) in targets.iter().enumerate() {
        println!(
            "{role}: {:.0}% of {n} frames",
            100.0 * seen[k] as f64 / n as f64
        );
    }
}
