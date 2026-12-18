//! Runs shuttle detection on real footage for tuning: decoded luma frames, recorded person
//! boxes and the audio, then reports where tracks were lost. Skipped unless SH_LUMA is set.
//!
//!   ffmpeg -ss 30 -t 60 -i match.mov -f rawvideo -pix_fmt gray luma.raw   (or a fifo)
//!   ffmpeg -ss 30 -t 60 -i match.mov -f f32le -ac 1 -ar 44100 audio.raw
//!   SH_LUMA=luma.raw SH_T0=30 SH_SETUP=setup.json SH_DETS=dets.jsonl SH_AUDIO=audio.raw \
//!   SH_OUT=out cargo test -p ba-core --release --test shuttle_replay -- --nocapture

use ba_core::court::{CourtPoint, Px};
use ba_core::rally::{HitConfig, HitDetector};
use ba_core::shuttle::{
    airspace_roi, dedupe, fit_flight_why, link, Camera, FlightConfig, LinkConfig, SpotConfig,
    Spotter,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Read;

#[test]
fn replay_shuttle() {
    let Ok(luma_path) = std::env::var("SH_LUMA") else {
        return;
    };
    let env = |k: &str| std::env::var(k).unwrap();
    let t0: f64 = std::env::var("SH_T0")
        .ok()
        .map_or(0.0, |v| v.parse().unwrap());
    let (w, h) = (1920usize, 1080usize);
    let setup: Value =
        serde_json::from_str(&std::fs::read_to_string(env("SH_SETUP")).unwrap()).unwrap();
    let f = |v: &Value| v.as_f64().unwrap();
    let pts = setup["points"].as_array().unwrap();
    let img: Vec<Px> = pts.iter().map(|p| Px::new(f(&p[0]), f(&p[1]))).collect();
    let court: Vec<CourtPoint> = pts
        .iter()
        .map(|p| CourtPoint::new(f(&p[2]), f(&p[3])))
        .collect();
    let cam = Camera::fit(&img, &court, w as f64, h as f64).expect("camera");

    // Person boxes by time (10 Hz).
    let mut dets: Vec<(f64, Vec<[f64; 4]>)> = Vec::new();
    for line in std::fs::read_to_string(env("SH_DETS")).unwrap().lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let t = f(&v["t"]);
        if t < t0 - 1.0 {
            continue;
        }
        let b = v["d"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| [f(&d["b"][0]), f(&d["b"][1]), f(&d["b"][2]), f(&d["b"][3])])
            .collect();
        dets.push((t, b));
    }

    let roi = airspace_roi(&cam, 12.0, w as f64, h as f64);
    let spot_cfg = SpotConfig::default();
    let mut spotter = Spotter::new(spot_cfg, w, h, false, roi);
    let cached = std::env::var("SH_BLOBS").ok();
    let mut file = std::fs::File::open(if cached.is_some() {
        "/dev/null"
    } else {
        luma_path.as_str()
    })
    .unwrap();
    let mut buf = vec![0u8; w * h];
    let mut blobs = Vec::new();
    let mut frame = 0usize;
    let mut di = 0usize;
    let mut per_frame = Vec::new();
    let mask_people = std::env::var("SH_NO_MASK").is_err();
    while file.read_exact(&mut buf).is_ok() {
        let t = t0 + frame as f64 / 30.0;
        while di + 1 < dets.len() && dets[di + 1].0 <= t {
            di += 1;
        }
        let boxes: &[[f64; 4]] = if mask_people {
            dets.get(di).map_or(&[], |d| &d.1)
        } else {
            &[]
        };
        let new = spotter.push(t, buf.clone(), boxes);
        per_frame.push(new.len());
        blobs.extend(new);
        frame += 1;
    }
    if let Some(c) = &cached {
        for l in std::fs::read_to_string(c).unwrap().lines() {
            let v: Vec<f64> = l.split(' ').map(|x| x.parse().unwrap()).collect();
            blobs.push(ba_core::shuttle::Blob {
                frame: ((v[0] - t0) * 30.0).round() as u32,
                t: v[0],
                x: v[1],
                y: v[2],
                area: v[3] as u32,
            });
        }
        frame = blobs.last().map_or(0, |b| b.frame as usize + 2);
    }
    let dur = frame as f64 / 30.0;
    let ev = |k: &str| std::env::var(k).ok().map(|v| v.parse::<f64>().unwrap());
    let mut lcfg = LinkConfig::default();
    if let Some(v) = ev("SH_MAX_GAP") {
        lcfg.max_gap = v as u32;
    }
    if let Some(v) = ev("SH_LINK_MIN") {
        lcfg.min_len = v as usize;
    }
    if let Some(v) = ev("SH_EXTEND") {
        lcfg.extend_tol_px = v;
    }
    let mut fcfg = FlightConfig::default();
    if let Some(v) = ev("SH_FIT_RMS") {
        fcfg.max_fit_rms_px = v;
    }
    if let Some(v) = ev("SH_MIN_POINTS") {
        fcfg.min_points = v as usize;
    }
    if let Some(v) = ev("SH_TRACK_RMS") {
        fcfg.max_track_rms_px = v;
    }
    if let Some(v) = ev("SH_MIN_STEP") {
        fcfg.min_step_px = v;
    }
    if let Some(v) = ev("SH_MIN_SPAN") {
        fcfg.min_span_px = v;
    }
    let tracks = link(&blobs, lcfg);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut flights = Vec::new();
    let mut dump = Vec::new();
    for tr in &tracks {
        let r = fit_flight_why(&cam, tr, fcfg);
        let label = match &r {
            Ok(_) => "flight".to_string(),
            Err(e) => format!("{e:?}"),
        };
        *reasons.entry(label.clone()).or_default() += 1;
        let v0 = r
            .as_ref()
            .ok()
            .map(|fl| (fl.v0[0].powi(2) + fl.v0[1].powi(2) + fl.v0[2].powi(2)).sqrt());
        dump.push(serde_json::json!({"t": tr.t, "x": tr.px.iter().map(|p| p.x).collect::<Vec<_>>(), "y": tr.px.iter().map(|p| p.y).collect::<Vec<_>>(), "r": label, "v0": v0}));
        if let Ok(fl) = r {
            flights.push(fl);
        }
    }
    let flights = dedupe(flights, 6.7);

    // Audio hits as a reference for when shots happened (all courts can be heard).
    let mut hits = Vec::new();
    if let Ok(a) = std::env::var("SH_AUDIO") {
        let bytes = std::fs::read(a).unwrap();
        let samples: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut det = HitDetector::new(44100, HitConfig::default());
        det.push(&samples);
        hits = det
            .finish()
            .into_iter()
            .map(|h| h.t + t0)
            .collect::<Vec<f64>>();
    }
    let covered = |a: f64, b: f64| flights.iter().any(|fl| fl.t0 <= b && fl.t_end >= a);
    let seen_after = hits.iter().filter(|&&hh| covered(hh, hh + 0.6)).count();
    let tracked_after = hits
        .iter()
        .filter(|&&hh| {
            tracks
                .iter()
                .any(|tr| tr.t[0] <= hh + 0.6 && *tr.t.last().unwrap() >= hh)
        })
        .count();
    let mean_blobs = per_frame.iter().sum::<usize>() as f64 / per_frame.len().max(1) as f64;
    println!(
        "frames {frame} ({dur:.0}s), blobs/frame {mean_blobs:.1}, tracks {}, flights {}",
        tracks.len(),
        flights.len()
    );
    println!("track outcomes {reasons:?}");
    println!(
        "audio hits {}: a flight within 0.6 s after {} ({:.0}%), any track {} ({:.0}%)",
        hits.len(),
        seen_after,
        100.0 * seen_after as f64 / hits.len().max(1) as f64,
        tracked_after,
        100.0 * tracked_after as f64 / hits.len().max(1) as f64
    );
    if let Ok(out) = std::env::var("SH_OUT") {
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(
            format!("{out}/tracks.json"),
            serde_json::to_string(&dump).unwrap(),
        )
        .unwrap();
        std::fs::write(
            format!("{out}/hits.json"),
            serde_json::to_string(&hits).unwrap(),
        )
        .unwrap();
        let fl: Vec<Value> = flights.iter().map(|fl| serde_json::json!({"t0": fl.t0, "t1": fl.t_end, "v0": (fl.v0[0].powi(2) + fl.v0[1].powi(2) + fl.v0[2].powi(2)).sqrt(), "p0": fl.p0, "rms": fl.rms_px})).collect();
        std::fs::write(
            format!("{out}/flights.json"),
            serde_json::to_string(&fl).unwrap(),
        )
        .unwrap();
        std::fs::write(
            format!("{out}/blobs.txt"),
            blobs
                .iter()
                .map(|b| format!("{:.3} {:.1} {:.1} {}\n", b.t, b.x, b.y, b.area))
                .collect::<String>(),
        )
        .unwrap();
    }
}
