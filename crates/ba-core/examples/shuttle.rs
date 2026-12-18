//! Shuttle flights and shot speeds for a clip, from raw grey frames on stdin:
//! `ffmpeg -i clip.mov -f rawvideo -pix_fmt gray - | cargo run --release -p ba-core --example shuttle -- calib.json timeline.json [hits.txt] [t_offset]`
//! calib.json: {"points": [[px, py, court_x, court_y], ...]}; timeline.json: the app's ReplayTimeline.
//! With `POINTS=net.csv` (rows `t,x,y,score`, one or more per frame, x empty when nothing was
//! seen; `ml/tracknet/run_clip.py`), the learned detector's points are used instead of stdin.
use ba_core::{Camera, CourtPoint, PlayerPath, Px, ShuttleWatcher};
use serde_json::Value;
use std::io::Read;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let calib: Value =
        serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("calib")).expect("json");
    let tl: Value =
        serde_json::from_str(&std::fs::read_to_string(&args[2]).expect("timeline")).expect("json");
    let hits: Vec<f64> = args
        .get(3)
        .map(|p| {
            std::fs::read_to_string(p)
                .expect("hits")
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect()
        })
        .unwrap_or_default();
    let (w, h) = (1920usize, 1080usize);
    let pts = calib["points"].as_array().expect("points");
    let image: Vec<Px> = pts
        .iter()
        .map(|p| Px::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect();
    let court: Vec<CourtPoint> = pts
        .iter()
        .map(|p| CourtPoint::new(p[2].as_f64().unwrap(), p[3].as_f64().unwrap()))
        .collect();
    let cam = Camera::fit(&image, &court, w as f64, h as f64).expect("camera");
    eprintln!(
        "camera f={:.0} centre={:?} rms={:.1}px",
        cam.focal_px,
        cam.centre(),
        cam.rms_px
    );

    let path = |samples: &Value, slot: u32| PlayerPath {
        slot,
        samples: samples
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let p = s["x"]
                    .as_f64()
                    .zip(s["y"].as_f64())
                    .map(|(x, y)| CourtPoint::new(x, y));
                (s["t"].as_f64().unwrap(), p)
            })
            .collect(),
    };
    let boxes_of = |samples: &Value| -> Vec<Option<[f64; 4]>> {
        samples
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                s["box"].as_array().map(|b| {
                    let v: Vec<f64> = b.iter().map(|x| x.as_f64().unwrap()).collect();
                    [v[0], v[1], v[2], v[3]]
                })
            })
            .collect()
    };
    let mut players = vec![path(&tl["samples"], 0)];
    let mut boxes = vec![boxes_of(&tl["samples"])];
    let times: Vec<f64> = tl["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["t"].as_f64().unwrap())
        .collect();
    for o in tl["others"].as_array().into_iter().flatten() {
        players.push(path(&o["samples"], o["slot"].as_u64().unwrap() as u32));
        boxes.push(boxes_of(&o["samples"]));
    }

    let mut watcher = ShuttleWatcher::new(cam, w, h, false);
    let start = std::time::Instant::now();
    let mut k = 0usize;
    if let Ok(csv) = std::env::var("POINTS") {
        let text = std::fs::read_to_string(csv).expect("points csv");
        let mut frames: Vec<(f64, Vec<Px>)> = Vec::new();
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            let t: f64 = f[0].parse().unwrap();
            if frames.last().is_none_or(|(lt, _)| (lt - t).abs() > 1e-6) {
                frames.push((t, Vec::new()));
            }
            if let (Ok(x), Ok(y)) = (f[1].parse::<f64>(), f[2].parse::<f64>()) {
                frames.last_mut().unwrap().1.push(Px::new(x, y));
            }
        }
        watcher.flight = ShuttleWatcher::learned_flight_config();
        if std::env::var("WHY").is_ok() {
            use ba_core::shuttle::{
                airspace_roi, fit_flight_trimmed, inside_polygon, link, Blob, LinkConfig,
            };
            let roi = airspace_roi(watcher.camera(), 12.0, w as f64, h as f64).unwrap();
            let blobs: Vec<Blob> = frames
                .iter()
                .enumerate()
                .flat_map(|(i, (t, pts))| {
                    pts.iter()
                        .filter(|p| inside_polygon(&roi, **p))
                        .map(move |p| Blob {
                            frame: i as u32,
                            t: *t,
                            x: p.x,
                            y: p.y,
                            area: 1,
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let tracks = link(&blobs, LinkConfig::default());
            let mut why = std::collections::BTreeMap::new();
            for tr in &tracks {
                let r = fit_flight_trimmed(watcher.camera(), tr, watcher.flight);
                let key = match &r {
                    Ok(f) => {
                        let e = f.position(f.t_end, 6.7);
                        "ok".to_string()
                            + &format!(
                                " end_z={:.2} end=({:.1},{:.1}) v0={:.0}",
                                e[2],
                                e[0],
                                e[1],
                                ba_core::shuttle::norm3(f.v0)
                            )
                    }
                    Err(e) => format!("{e:?}"),
                };
                println!(
                    "track {:.2}-{:.2} n={} {key} {}",
                    tr.t[0],
                    tr.t.last().unwrap(),
                    tr.t.len(),
                    tr.px
                        .iter()
                        .map(|p| format!("{:.0}:{:.0}", p.x, p.y))
                        .collect::<Vec<_>>()
                        .join(";")
                );
                *why.entry(key).or_insert(0) += 1;
            }
            eprintln!(
                "{} blobs in airspace, {} tracks: {why:?}",
                blobs.len(),
                tracks.len()
            );
            return;
        }
        for (t, pts) in &frames {
            watcher.push_points(*t, pts);
        }
        k = frames.len();
    }
    let mut stdin = std::io::stdin().lock();
    loop {
        if std::env::var("POINTS").is_ok() {
            break;
        }
        let mut buf = vec![0u8; w * h];
        if stdin.read_exact(&mut buf).is_err() {
            break;
        }
        let t = k as f64 / 30.0;
        let i = times.partition_point(|x| *x < t).min(times.len() - 1);
        let bx: Vec<[f64; 4]> = boxes.iter().filter_map(|b| b[i]).collect();
        watcher.push(t, buf, &bx);
        k += 1;
    }
    let t_push = start.elapsed();
    let (flights, shots) = watcher.finish(&players, &hits);
    eprintln!(
        "{k} frames, {} flights, {} shots; push {:.1} ms/frame, finish {:?}",
        flights.len(),
        shots.len(),
        t_push.as_secs_f64() * 1000.0 / k.max(1) as f64,
        start.elapsed() - t_push
    );
    if std::env::var("FLIGHTS").is_ok() {
        for r in watcher.shuttle_rests() {
            println!("rest {:.2}-{:.2}", r.0, r.1);
        }
        for f in &flights {
            let e = f.position(f.t_end, 6.7);
            println!(
                "flight {:.2}-{:.2} n={} end_z={:.2}",
                f.t0,
                f.t_end,
                f.track.t.len(),
                e[2]
            );
        }
    }
    if std::env::var("WHO").is_ok() {
        let who = ba_core::shuttle::hitters(watcher.camera(), &flights, &players);
        for (f, h) in flights.iter().zip(who) {
            println!(
                "{:.2} {} {:.1}{}",
                f.t0,
                if h.near { "N" } else { "F" },
                h.margin,
                if h.let_go {
                    " let"
                } else if h.goes_on {
                    " on"
                } else {
                    ""
                }
            );
        }
        return;
    }
    // Where the far side's shots came down, for eval/landing.py; each one also as it looked
    // `CUTS` seconds before it was last seen, to score the guesses.
    if let Ok(cuts) = std::env::var("LANDINGS") {
        let started = std::time::Instant::now();
        let found = watcher.landings(&flights, &shots, &players, &hits);
        eprintln!("landings {:.1?}", started.elapsed());
        let cuts: Vec<f64> = cuts.split(',').filter_map(|c| c.parse().ok()).collect();
        for l in &found {
            let early: Vec<_> = cuts
                .iter()
                .map(|&c| watcher.landing_seen_until(&flights, &shots, &players, &hits, l, c))
                .collect();
            println!(
                "{}",
                serde_json::json!({
                    "landing": l, "in": { "singles": l.is_in(false), "doubles": l.is_in(true) },
                    "early": early,
                })
            );
        }
        return;
    }
    if std::env::var("JSONL").is_ok() {
        if std::env::var("RESTS").is_ok() {
            println!(
                "{}",
                serde_json::json!({ "rests": watcher.shuttle_rests() })
            );
        }
        // One line per flight, as the app gets it (see ba-ffi `ShuttleTracker::finish`).
        for f in &flights {
            let shot = shots
                .iter()
                .find(|s| s.flight.t0 == f.t0 && s.flight.p0 == f.p0);
            let from = shot.map_or(f.t0, |s| s.t_hit);
            let hit = shot.map(|s| {
                serde_json::json!({
                    "t": s.t_hit, "slot": s.slot, "speed": s.speed_mps,
                    "first_seen": s.first_seen_mps, "contact": s.contact,
                    "fit": s.fit.as_ref().map(|q| serde_json::json!({"vt": q.terminal_mps, 
                        "t": q.t, "p": q.p, "v": q.v, "speed": q.speed_mps, "sigma": q.sigma_mps,
                        "low": q.band().0, "high": q.band().1, "rms": q.rms_px, "inliers": q.inliers,
                        "chord": q.chord_mps, "end": q.end, "confident": q.confident, "both_ends": q.held, "cost": q.cost,
                    })),
                })
            });
            println!(
                "{}",
                serde_json::json!({
                    "t0": f.t0, "t_end": f.t_end, "n": f.track.t.len(), "rms": f.rms_px,
                    "start_z": f.position(f.t0, 6.7)[2], "end_z": f.position(f.t_end, 6.7)[2],
                    "end": f.position(f.t_end, 6.7),
                    "peak": f.peak_speed_mps(from, 6.7), "hit": hit,
                    "shot": !watcher.not_shots.contains(&f.t0),
                    "landing": f.landing(6.7).map(|l| [l.x, l.y]),
                    "cleared": f.landing(6.7).and_then(|l| l.cleared_net),
                    "path": f.image_path(watcher.camera(), f.t0, f.t_end, 1.0 / 60.0, 6.7)
                        .iter().map(|(t, p)| [*t, p.x, p.y]).collect::<Vec<_>>(),
                })
            );
        }
        return;
    }
    for s in &shots {
        println!(
            "shot {:.2} slot {} {:.0} km/h (first seen {:.0} km/h) at ({:.1},{:.1},{:.1})",
            s.t_hit,
            s.slot,
            s.speed_mps * 3.6,
            s.first_seen_mps * 3.6,
            s.contact[0],
            s.contact[1],
            s.contact[2]
        );
    }
}
