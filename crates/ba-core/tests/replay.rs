//! Replays recorded detections through the tracker, for tuning on real footage without
//! re-running detection. Skipped unless REPLAY_DETECTIONS points at a dump (one JSON object
//! per line: {"t": s, "d": [{"b": [x,y,w,h], "f": [x,y], "s": score, "h": [hist...]}]}) and
//! REPLAY_SETUP at {"seed": [u, v], "points": [[u, v, courtX, courtY], ...]}.
//!
//!     REPLAY_DETECTIONS=dets.jsonl REPLAY_SETUP=clip.json cargo test -p ba-core --test replay -- --nocapture

use ba_core::court::{CourtPoint, Homography, Px};
use ba_core::tracker::{Detection, Rect, Tracker, TrackerConfig};
use serde_json::Value;

#[test]
fn replay_recorded_detections() {
    let (Ok(dets), Ok(setup)) = (
        std::env::var("REPLAY_DETECTIONS"),
        std::env::var("REPLAY_SETUP"),
    ) else {
        return;
    };
    let setup: Value = serde_json::from_str(&std::fs::read_to_string(setup).unwrap()).unwrap();
    let pts = setup["points"].as_array().unwrap();
    let f = |v: &Value| v.as_f64().unwrap();
    let src: Vec<Px> = pts.iter().map(|p| Px::new(f(&p[0]), f(&p[1]))).collect();
    let dst: Vec<CourtPoint> = pts
        .iter()
        .map(|p| CourtPoint::new(f(&p[2]), f(&p[3])))
        .collect();
    let h = Homography::fit(&src, &dst).expect("calibration");
    let mut tr = Tracker::new(h.clone(), 1920.0, TrackerConfig::default());
    tr.seed(Px::new(f(&setup["seed"][0]), f(&setup["seed"][1])));
    // Optional partner/opponent picks: "others": [[u, v], ...].
    let others: Vec<usize> = setup["others"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| tr.add_target(Px::new(f(&p[0]), f(&p[1]))))
                .collect()
        })
        .unwrap_or_default();
    let mut others_seen = vec![0usize; others.len()];
    // Optional REPLAY_BOXES file: "t index x y w h" per tracked picked person per sample.
    let mut boxes = std::env::var("REPLAY_BOXES")
        .ok()
        .map(|p| std::fs::File::create(p).unwrap());

    let (mut n, mut seen) = (0usize, 0usize);
    let mut last_id = None;
    let mut lost_at: Option<f64> = None;
    // Colour of the picked player in the first frame, to flag samples where the tracked box
    // wears another shirt (likely the wrong person).
    let mut reference: Option<Vec<f32>> = None;
    let (mut suspect, mut suspect_from) = (0usize, None::<f64>);
    for line in std::fs::read_to_string(dets).unwrap().lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let t = f(&v["t"]);
        let d: Vec<Detection> = v["d"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| Detection {
                bbox: Rect {
                    x: f(&d["b"][0]),
                    y: f(&d["b"][1]),
                    w: f(&d["b"][2]),
                    h: f(&d["b"][3]),
                },
                foot: Px::new(f(&d["f"][0]), f(&d["f"][1])),
                score: f(&d["s"]),
                hist: d["h"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect(),
            })
            .collect();
        let states = tr.update(t, &d);
        n += 1;
        for (k, &i) in std::iter::once(&0).chain(others.iter()).enumerate() {
            if let Some(s) = tr.target_state(i, &states) {
                if k > 0 {
                    others_seen[k - 1] += 1;
                }
                if let Some(file) = boxes.as_mut() {
                    use std::io::Write;
                    writeln!(
                        file,
                        "{t:.2} {k} {:.0} {:.0} {:.0} {:.0}",
                        s.bbox.x, s.bbox.y, s.bbox.w, s.bbox.h
                    )
                    .unwrap();
                }
            }
        }
        let me = tr.selected_state(&states);
        let colour = me
            .and_then(|s| {
                d.iter().find(|x| {
                    (x.bbox.x - s.bbox.x).abs() < 1.0 && (x.bbox.y - s.bbox.y).abs() < 1.0
                })
            })
            .map(|x| x.hist.clone());
        if reference.is_none() {
            reference = colour.clone();
        }
        let off = match (&reference, &colour) {
            (Some(r), Some(c)) => bhatt(r, c) > 0.45,
            _ => false,
        };
        if let (Some(r), Some(c), Ok(w)) = (&reference, &colour, std::env::var("REPLAY_WATCH")) {
            let (a, b) = w
                .split_once('-')
                .map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap()))
                .unwrap();
            if (a..b).contains(&t) {
                let s = me.unwrap();
                println!(
                    "{t:7.1}s  id {} at ({:.1},{:.1}) box x {:.0} colour {:.2}",
                    s.id,
                    s.pos.x,
                    s.pos.y,
                    s.bbox.x,
                    bhatt(r, c)
                );
            }
        }
        if off {
            suspect += 1;
            suspect_from.get_or_insert(t);
        } else if let Some(from) = suspect_from.take() {
            if t - from > 1.0 {
                println!("{from:7.1}s  other shirt for {:.1}s", t - from);
            }
        }
        match me {
            Some(s) => {
                seen += 1;
                if let Some(l) = lost_at.take() {
                    println!(
                        "{t:7.1}s  found again after {:.1}s at ({:.1},{:.1})",
                        t - l,
                        s.pos.x,
                        s.pos.y
                    );
                }
                if last_id.is_some_and(|i| i != s.id) {
                    println!(
                        "{t:7.1}s  id {} -> {} at ({:.1},{:.1})",
                        last_id.unwrap(),
                        s.id,
                        s.pos.x,
                        s.pos.y
                    );
                }
                last_id = Some(s.id);
            }
            None => {
                if lost_at.is_none() {
                    lost_at = Some(t);
                    println!("{t:7.1}s  lost (selected {:?})", tr.selected_id());
                }
            }
        }
    }
    println!(
        "tracked {:.0}% of {n} samples; {:.1}% of tracked samples wear another shirt",
        100.0 * seen as f64 / n.max(1) as f64,
        100.0 * suspect as f64 / seen.max(1) as f64
    );
    for (k, s) in others_seen.iter().enumerate() {
        println!(
            "picked #{}: tracked {:.0}%",
            k + 1,
            100.0 * *s as f64 / n.max(1) as f64
        );
    }
}

fn bhatt(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let bc: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) * f64::from(*y)).sqrt())
        .sum();
    (1.0 - bc.min(1.0)).max(0.0).sqrt()
}
