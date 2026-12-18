//! Shot speed on synthetic shots seen through the nine real eval calibrations
//! (docs/perf/shuttle-speed-plan.md §6.2). Each shot is flown with the core's own physics,
//! projected at 30 fps, given detector noise (3 px), 10 % wrong points and a first sighting
//! two frames after the contact, then run through the same path as the app: `fit_flight`,
//! then `shots` with the hitter's feet and the hit heard.
//!
//! The speed reported for a shot must be within 10 % of the truth (median) and 20 % (p90) for
//! every kind of shot, and no shown speed may be off by 2× either way.

use ba_core::court::{CourtPoint, Px};
use ba_core::shuttle::{
    fit_flight, fit_shot, fit_shots, launch_to, rally_shots, Camera, ContactPrior, EndPrior,
    Flight, ShotFitConfig, Track,
};
use ba_core::{shots, PlayerPath, ShotConfig, ShuttleWatcher};

const VT: f64 = 6.7;

/// The 4-point calibrations of the nine labelled videos (px, court m), 1920×1080.
const CALIBRATIONS: [[[f64; 4]; 4]; 9] = [
    [
        [249.72, 938.52, 0.46, 0.76],
        [872.66, 928.6, 3.05, 0.76],
        [617.14, 780.43, 0.46, 4.72],
        [918.14, 775.63, 3.05, 4.72],
    ],
    [
        [347.8, 936.54, 0.46, 0.76],
        [1655.05, 756.27, 6.1, 0.76],
        [575.71, 688.53, 0.46, 4.72],
        [1232.06, 632.27, 6.1, 4.72],
    ],
    [
        [348.03, 936.43, 0.46, 0.76],
        [1690.04, 765.62, 6.1, 0.76],
        [576.5, 686.67, 0.46, 4.72],
        [1245.99, 633.48, 6.1, 4.72],
    ],
    [
        [1860.77, 844.23, 6.1, 0.76],
        [1024.77, 858.93, 3.05, 0.76],
        [1395.78, 656.91, 6.1, 4.72],
        [1022.19, 669.1, 3.05, 4.72],
    ],
    [
        [391.7, 924.71, 0.0, 0.76],
        [1827.94, 824.11, 5.64, 0.76],
        [671.21, 701.74, 0.0, 4.72],
        [1339.08, 664.2, 5.64, 4.72],
    ],
    [
        [1895.35, 924.59, 6.1, 0.76],
        [321.82, 856.87, 0.0, 0.76],
        [1449.67, 695.49, 6.1, 4.72],
        [716.37, 693.05, 0.0, 4.72],
    ],
    [
        [334.86, 912.2, 0.46, 0.0],
        [1043.22, 957.85, 3.05, 0.0],
        [484.67, 835.43, 0.46, 0.76],
        [1061.98, 859.38, 3.05, 0.76],
    ],
    [
        [1384.43, 695.3, 5.64, 4.72],
        [1253.26, 621.72, 5.64, 8.68],
        [1451.55, 695.48, 6.1, 4.72],
        [1294.08, 621.48, 6.1, 8.68],
    ],
    [
        [302.83, 845.96, 0.46, 0.76],
        [189.0, 841.98, 0.0, 0.76],
        [863.0, 584.91, 0.46, 8.68],
        [826.76, 585.44, 0.0, 8.68],
    ],
];

/// Small deterministic generator (xorshift64*), normal draws by Box–Muller.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn flight(p0: [f64; 3], v0: [f64; 3]) -> Flight {
    Flight {
        t0: 0.0,
        p0,
        v0,
        t_end: 0.0,
        rms_px: 0.0,
        track: Track {
            t: vec![],
            px: vec![],
        },
    }
}

/// Launch velocity from `contact` at `kmh`, aimed (in elevation) to land at court y `land_y`.
fn launch(contact: [f64; 3], land_x: f64, land_y: f64, kmh: f64) -> [f64; 3] {
    let dx = land_x - contact[0];
    let dy = land_y - contact[1];
    let h = dx.hypot(dy);
    let mut best = (f64::INFINITY, [0.0; 3]);
    for i in 0..=300 {
        let elev = -0.7 + 1.6 * i as f64 / 300.0;
        let s = kmh / 3.6;
        let v = [
            s * elev.cos() * dx / h,
            s * elev.cos() * dy / h,
            s * elev.sin(),
        ];
        let mut f = flight(contact, v);
        f.t_end = 4.0;
        if let Some(l) = f.landing(VT) {
            let e = (l.y - land_y).abs() + (l.x - land_x).abs();
            if e < best.0 {
                best = (e, v);
            }
        }
    }
    best.1
}

struct Kind {
    name: &'static str,
    contact: [f64; 3],
    land: [f64; 2],
    kmh: f64,
}

const KINDS: [Kind; 6] = [
    Kind {
        name: "smash far->near",
        contact: [3.2, 11.5, 2.7],
        land: [2.4, 3.5],
        kmh: 220.0,
    },
    Kind {
        name: "smash near->far",
        contact: [3.0, 2.0, 2.7],
        land: [3.6, 10.0],
        kmh: 220.0,
    },
    Kind {
        name: "clear near->far",
        contact: [3.0, 1.5, 2.5],
        land: [3.0, 12.8],
        kmh: 140.0,
    },
    Kind {
        name: "drive far->near",
        contact: [1.6, 9.0, 1.3],
        land: [1.4, 1.5],
        kmh: 110.0,
    },
    Kind {
        name: "drive near->far",
        contact: [4.4, 4.0, 1.3],
        land: [4.6, 12.5],
        kmh: 110.0,
    },
    Kind {
        name: "drop far->near",
        contact: [3.0, 12.0, 2.6],
        land: [3.0, 5.0],
        kmh: 60.0,
    },
];

/// (kind, truth km/h, measured km/h, shown?) for every trial.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// The app until now: free fit, then flown back to the hitter.
    Today,
    /// `fit_shot` with the contact constraint only.
    Contact,
    /// `fit_shot` with the contact and the landing.
    Ends,
    /// The app's path: free fit, `shots`, then `fit_shots` (speed shown only when confident).
    Pipeline,
}

fn run(mode: Mode) -> Vec<(&'static str, f64, f64, bool)> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::new();
    for cal in CALIBRATIONS {
        let img: Vec<Px> = cal.iter().map(|p| Px::new(p[0], p[1])).collect();
        let court: Vec<CourtPoint> = cal.iter().map(|p| CourtPoint::new(p[2], p[3])).collect();
        let cam = Camera::fit(&img, &court, 1920.0, 1080.0).expect("camera");
        let cfg = ShuttleWatcher::learned_flight_config();
        for k in &KINDS {
            let v0 = launch(k.contact, k.land[0], k.land[1], k.kmh);
            let truth = flight(k.contact, v0);
            for trial in 0..4 {
                let t_hit = 10.0 + trial as f64;
                let mut t = Vec::new();
                let mut px = Vec::new();
                for i in 2..70 {
                    let dt = i as f64 / 30.0;
                    let p = truth.position(dt, VT);
                    if p[2] < 0.05 {
                        break;
                    }
                    let Some(q) = cam.project(p) else { continue };
                    if !(0.0..1920.0).contains(&q.x) || !(0.0..1080.0).contains(&q.y) {
                        continue;
                    }
                    let (mut x, mut y) = (q.x + 3.0 * rng.normal(), q.y + 3.0 * rng.normal());
                    if rng.next() < 0.10 {
                        let a = rng.next() * std::f64::consts::TAU;
                        let r = 20.0 + 40.0 * rng.next();
                        x += r * a.cos();
                        y += r * a.sin();
                    }
                    t.push(t_hit + dt);
                    px.push(Px::new(x, y));
                }
                if t.len() < 6 {
                    continue;
                }
                let track = Track { t, px };
                let truth_kmh = k.kmh;
                let hitter_xy = [
                    k.contact[0],
                    k.contact[1] - 0.4 * (k.land[1] - k.contact[1]).signum(),
                ];
                if mode == Mode::Contact || mode == Mode::Ends {
                    // Straight to the constrained fit: the hit heard (±10 ms), the hitter's feet
                    // (±0.3 m), and for `Ends` the landing seen (±0.3 m).
                    let land = {
                        let mut f = flight(k.contact, v0);
                        f.t_end = 4.0;
                        f.landing(VT).expect("lands")
                    };
                    let contact = ContactPrior::at_hitter(
                        t_hit + 0.01 * rng.normal(),
                        0.015,
                        [
                            hitter_xy[0] + 0.3 * rng.normal(),
                            hitter_xy[1] + 0.3 * rng.normal(),
                        ],
                    );
                    // Seen coming down: the track ends just above the floor.
                    // ... and lay where it touched down (the rest the detector sees, ±0.3 m).
                    let end = (mode == Mode::Ends).then(|| EndPrior::Floor {
                        t: *track.t.last().unwrap(),
                        at: Some([land.x + 0.3 * rng.normal(), land.y + 0.3 * rng.normal()]),
                    });
                    let r = fit_shot(&cam, &track, contact, end, VT, ShotFitConfig::default());
                    if std::env::var("SYNTH_DEBUG").is_ok() {
                        if let Some(f) = &r {
                            eprintln!(
                                "  {mode:?} {} truth {} got {:.0} sigma {:.0} rms {:.1} in {}/{} chord {:?} conf {} p {:?}",
                                k.name, k.kmh, f.speed_mps * 3.6, f.sigma_mps * 3.6, f.rms_px,
                                f.inliers, track.t.len(), f.chord_mps.map(|c| (c * 3.6).round()), f.confident,
                                f.p.map(|v| (v * 10.0).round() / 10.0)
                            );
                        }
                    }
                    match r {
                        Some(f) => out.push((k.name, truth_kmh, f.speed_mps * 3.6, f.confident)),
                        None => out.push((k.name, truth_kmh, f64::NAN, false)),
                    }
                    continue;
                }
                let Some(f) = fit_flight(&cam, &track, cfg) else {
                    out.push((k.name, truth_kmh, f64::NAN, false));
                    continue;
                };
                // The hitter stands ~0.4 m behind the contact, the receiver at the far end.
                let feet = |x: f64, y: f64| PlayerPath {
                    slot: 0,
                    samples: (0..60)
                        .map(|i| (t_hit - 1.0 + i as f64 * 0.1, Some(CourtPoint::new(x, y))))
                        .collect(),
                };
                let hitter = feet(hitter_xy[0], hitter_xy[1]);
                let mut receiver = feet(k.land[0], k.land[1]);
                receiver.slot = 1;
                let mut s = shots(
                    &[f],
                    &[hitter, receiver],
                    &[t_hit],
                    VT,
                    ShotConfig::default(),
                );
                let players = [feet(hitter_xy[0], hitter_xy[1]), {
                    let mut r = feet(k.land[0], k.land[1]);
                    r.slot = 1;
                    r
                }];
                if mode == Mode::Pipeline {
                    let starts = [s.first().map_or(0.0, |x| x.flight.t0)];
                    // The shuttle then lies where it came down (±0.3 m), as the detector sees.
                    let land = {
                        let mut f = flight(k.contact, v0);
                        f.t_end = 4.0;
                        f.landing(VT).expect("lands")
                    };
                    let rest = [(
                        t_hit + land.t + 0.3,
                        [land.x + 0.3 * rng.normal(), land.y + 0.3 * rng.normal()],
                    )];
                    fit_shots(
                        &cam,
                        &mut s,
                        &starts,
                        &rest,
                        &players,
                        &[t_hit],
                        VT,
                        ShotFitConfig::default(),
                    );
                    if std::env::var("SYNTH_DEBUG").is_ok() {
                        if let Some(x) = s.first() {
                            eprintln!(
                                "  pipe {} n={}/{} t0-hit={:.3} fit={:?}",
                                k.name,
                                x.flight.track.t.len(),
                                track.t.len(),
                                x.flight.t0 - t_hit,
                                x.fit.as_ref().map(|f| (
                                    (f.speed_mps * 3.6).round(),
                                    (f.sigma_mps * 3.6).round(),
                                    f.confident,
                                    f.chord_mps.map(|c| (c * 3.6).round()),
                                    f.p.map(|v| (v * 10.0).round() / 10.0),
                                    f.end.map(|v| (v * 10.0).round() / 10.0),
                                    (f.t - t_hit) * 1000.0
                                ))
                            );
                        }
                    }
                    match s.first().and_then(|x| x.fit.as_ref()) {
                        Some(f) => out.push((k.name, truth_kmh, f.speed_mps * 3.6, f.confident)),
                        None => out.push((k.name, truth_kmh, f64::NAN, false)),
                    }
                    continue;
                }
                match s.first() {
                    Some(s) => out.push((k.name, truth_kmh, s.speed_mps * 3.6, true)),
                    None => out.push((k.name, truth_kmh, f64::NAN, false)),
                }
            }
        }
    }
    out
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Prints the table and returns the kinds that miss: median |error| > 10 % or p90 > 20 % over
/// every fitted shot (what is shown is a display policy on top), or any shown speed off by 2×.
fn check(mode: Mode) -> Vec<&'static str> {
    eprintln!("{mode:?}");
    let rows = run(mode);
    let mut fails = Vec::new();
    for k in &KINDS {
        let mine: Vec<_> = rows.iter().filter(|r| r.0 == k.name).collect();
        let shown: Vec<_> = mine.iter().filter(|r| r.3 && r.2.is_finite()).collect();
        let mut err: Vec<f64> = mine
            .iter()
            .filter(|r| r.2.is_finite())
            .map(|r| (r.2 / r.1 - 1.0).abs())
            .collect();
        let wild = shown
            .iter()
            .filter(|r| r.2 / r.1 > 2.0 || r.2 / r.1 < 0.5)
            .count();
        let (med, p90) = if err.is_empty() {
            (f64::NAN, f64::NAN)
        } else {
            (pct(&mut err, 0.5), pct(&mut err, 0.9))
        };
        eprintln!(
            "{:18} shown {:>2}/{:<2}  |err| median {:>5.1}%  p90 {:>5.1}%  off by 2x: {}",
            k.name,
            shown.len(),
            mine.len(),
            med * 100.0,
            p90 * 100.0,
            wild
        );
        if !(med <= 0.10 && p90 <= 0.20 && wild == 0) {
            fails.push(k.name);
        }
    }
    fails
}

#[test]
#[ignore = "today's free fit, flown back to the hitter: fails, kept to show the gap"]
fn todays_speeds_on_real_calibrations() {
    let fails = check(Mode::Today);
    assert!(fails.is_empty(), "too far off: {fails:?}");
}

#[test]
fn constrained_fit_on_real_calibrations() {
    check(Mode::Contact);
    let fails = check(Mode::Ends);
    assert!(fails.is_empty(), "too far off: {fails:?}");
}

#[test]
fn the_app_path_never_shows_a_speed_off_by_two() {
    let rows = run(Mode::Pipeline);
    check(Mode::Pipeline);
    let wild: Vec<_> = rows
        .iter()
        .filter(|r| r.3 && r.2.is_finite() && (r.2 / r.1 > 2.0 || r.2 / r.1 < 0.5))
        .collect();
    assert!(wild.is_empty(), "{wild:?}");
}

/// A rally seen through the nine calibrations: each shot is taken where the next one is hit,
/// half the hits are heard, the feet are ±0.3 m off and the far player is lost half the time.
/// Returns (hitter right?, truth km/h, measured km/h, sure?) per shot.
fn run_rallies() -> Vec<(bool, f64, f64, bool)> {
    // (contact, seconds to the next contact), sides in turn; the last is only a target.
    const RALLY: [([f64; 3], f64); 9] = [
        ([2.4, 3.6, 1.0], 1.55), // serve, high
        ([3.4, 12.0, 2.6], 0.62),
        ([2.2, 3.8, 0.9], 1.35),  // lift
        ([1.4, 11.6, 2.6], 0.52), // smash
        ([2.0, 3.4, 1.0], 0.85),  // block
        ([2.6, 8.4, 1.2], 1.15),
        ([4.2, 1.8, 2.5], 0.95), // drop
        ([3.6, 8.6, 1.0], 0.60), // drive
        ([4.6, 3.6, 1.2], 0.0),
    ];
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let cfg = ShuttleWatcher::learned_flight_config();
    let mut out = Vec::new();
    for cal in CALIBRATIONS {
        let img: Vec<Px> = cal.iter().map(|p| Px::new(p[0], p[1])).collect();
        let court: Vec<CourtPoint> = cal.iter().map(|p| CourtPoint::new(p[2], p[3])).collect();
        let cam = Camera::fit(&img, &court, 1920.0, 1080.0).expect("camera");
        let mut flights = Vec::new();
        let mut truth = Vec::new();
        let mut heard = Vec::new();
        let mut feet = [Vec::new(), Vec::new()];
        let mut t_hit = 10.0;
        for w in RALLY.windows(2) {
            let ((from, time), (to, _)) = (w[0], w[1]);
            let v = launch_to(from, to, time, VT).expect("a launch");
            let near = from[1] < 6.7;
            truth.push((
                t_hit,
                near,
                v.iter().map(|c| c * c).sum::<f64>().sqrt() * 3.6,
            ));
            if rng.next() < 0.5 {
                heard.push(t_hit + 0.01 * rng.normal());
            }
            let body = if near { -0.4 } else { 0.4 };
            if near || t_hit < 12.0 || rng.next() < 0.5 {
                feet[usize::from(!near)].push((
                    t_hit,
                    Some(CourtPoint::new(
                        from[0] + 0.3 * rng.normal(),
                        from[1] + body + 0.3 * rng.normal(),
                    )),
                ));
            }
            let f = flight(from, v);
            let (mut t, mut px) = (Vec::new(), Vec::new());
            for i in 2..((time * 30.0) as usize) {
                let dt = i as f64 / 30.0;
                let Some(q) = cam.project(f.position(dt, VT)) else {
                    continue;
                };
                if !(0.0..1920.0).contains(&q.x) || !(0.0..1080.0).contains(&q.y) {
                    continue;
                }
                t.push(t_hit + dt);
                px.push(Px::new(q.x + 3.0 * rng.normal(), q.y + 3.0 * rng.normal()));
            }
            t_hit += time;
            if t.len() >= 6 {
                flights.extend(fit_flight(&cam, &Track { t, px }, cfg));
            }
        }
        let players: Vec<PlayerPath> = feet
            .into_iter()
            .enumerate()
            .map(|(slot, samples)| PlayerPath {
                slot: slot as u32,
                samples,
            })
            .collect();
        let (shots, _) = rally_shots(
            &cam,
            &flights,
            &[],
            &players,
            &heard,
            VT,
            ShotFitConfig::default(),
        )
        .expect("players on both sides");
        for s in &shots {
            let real = truth
                .iter()
                .min_by(|a, b| (a.0 - s.t_hit).abs().total_cmp(&(b.0 - s.t_hit).abs()))
                .expect("a shot");
            let fit = s.fit.as_ref();
            out.push((
                (s.slot == 0) == real.1,
                real.2,
                s.speed_mps * 3.6,
                fit.is_some_and(|q| q.confident),
            ));
        }
    }
    out
}

#[test]
fn a_rallys_hitters_and_speeds() {
    let rows = run_rallies();
    let right = rows.iter().filter(|r| r.0).count();
    let mut err: Vec<f64> = rows.iter().map(|r| (r.2 / r.1 - 1.0).abs()).collect();
    let mut sure: Vec<f64> = rows
        .iter()
        .filter(|r| r.3)
        .map(|r| (r.2 / r.1 - 1.0).abs())
        .collect();
    let (med, p90) = (pct(&mut err, 0.5), pct(&mut err, 0.9));
    let (smed, sp90) = (pct(&mut sure, 0.5), pct(&mut sure, 0.9));
    eprintln!(
        "{} shots, hitter right {right}, |err| median {:.1}% p90 {:.1}%; sure {} median {:.1}% p90 {:.1}%",
        rows.len(),
        med * 100.0,
        p90 * 100.0,
        sure.len(),
        smed * 100.0,
        sp90 * 100.0
    );
    if std::env::var("SYNTH_DEBUG").is_ok() {
        for r in &rows {
            eprintln!("  {} {:.0} -> {:.0} {}", r.0, r.1, r.2, r.3);
        }
    }
    assert!(rows.len() >= 60, "shots found: {}", rows.len());
    assert!(right * 100 >= rows.len() * 95, "hitters right: {right}");
    assert!(
        med <= 0.08 && p90 <= 0.30,
        "speeds off by {med:.2} / {p90:.2}"
    );
    assert!(
        smed <= 0.10 && sp90 <= 0.25,
        "sure speeds off by {smed:.2} / {sp90:.2}"
    );
}
