//! Speed error of `rally_shots` on made-up rallies with known speeds, one noise source at a
//! time (docs/perf/shuttle-speed-plan.md §10). `speedbench cams.setup.json…`
use ba_core::shuttle::{fit_flight_trimmed, launch_to, rally_shots, Flight, ShotFitConfig, Track};
use ba_core::{Camera, CourtPoint, PlayerPath, Px, ShuttleWatcher};
const VT: f64 = 6.7;
/// What real shuttles measure around.
const REAL: f64 = 6.4;
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        let (a, b) = (self.u().max(1e-12), self.u());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
    fn r(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.u()
    }
}
#[derive(Clone, Copy, Debug)]
struct Noise {
    px: f64,
    wrong: f64,
    feet_px: f64,
    reach: f64,
    heard: f64,
    late: f64,
    cal: f64,
    vt: f64,
    lost: f64,
}
const FULL: Noise = Noise {
    px: 3.0,
    wrong: 0.06,
    feet_px: 4.0,
    reach: 0.45,
    heard: 0.4,
    late: 3.0,
    cal: 3.0,
    vt: 0.05,
    lost: 0.4,
};
const NONE: Noise = Noise {
    px: 0.3,
    wrong: 0.0,
    feet_px: 0.0,
    reach: 0.0,
    heard: 1.0,
    late: 0.0,
    cal: 0.0,
    vt: 0.0,
    lost: 0.0,
};
const RALLIES: usize = 12;
thread_local! { static VTS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) }; }
fn fl(p0: [f64; 3], v0: [f64; 3]) -> Flight {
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
fn floor(cam: &Camera, p: Px) -> CourtPoint {
    let (c, r) = (cam.centre(), cam.ray(p));
    let k = -c[2] / r[2].min(-1e-4);
    CourtPoint::new(c[0] + k * r[0], c[1] + k * r[1])
}
#[derive(Clone)]
struct Hit {
    t: f64,
    p: [f64; 3],
    kind: &'static str,
}
/// A rally of shots that clear the net at believable speeds.
fn rally(g: &mut Rng, shots: usize) -> Vec<Hit> {
    let mut near = g.u() < 0.5;
    let side = |near: bool, d: f64| if near { 6.7 - d } else { 6.7 + d }; // d: metres from the net
    let mut p = [g.r(1.5, 4.6), side(near, g.r(2.2, 3.0)), g.r(0.8, 1.1)];
    let (mut t, mut out) = (10.0, Vec::new());
    while out.len() < shots {
        let mut ok = None;
        for _ in 0..400 {
            let (kind, to, time) = if p[2] > 2.1 {
                match (g.u() * 3.0) as u8 {
                    0 => (
                        "clear",
                        [g.r(0.8, 5.3), g.r(4.2, 5.9), g.r(2.2, 2.8)],
                        g.r(1.1, 1.7),
                    ),
                    1 => (
                        "smash",
                        [g.r(0.5, 5.6), g.r(1.8, 4.2), g.r(0.4, 1.2)],
                        g.r(0.3, 0.6),
                    ),
                    _ => (
                        "drop",
                        [g.r(0.5, 5.6), g.r(1.0, 2.5), g.r(0.3, 1.2)],
                        g.r(0.7, 1.2),
                    ),
                }
            } else if p[2] > 1.15 {
                (
                    "drive",
                    [g.r(0.8, 5.3), g.r(2.0, 4.2), g.r(0.8, 1.9)],
                    g.r(0.35, 0.7),
                )
            } else if g.u() < 0.7 {
                (
                    "lift",
                    [g.r(0.8, 5.3), g.r(4.0, 5.9), g.r(2.2, 2.8)],
                    g.r(1.1, 1.8),
                )
            } else {
                (
                    "net",
                    [g.r(0.8, 5.3), g.r(0.6, 2.2), g.r(0.4, 1.3)],
                    g.r(0.5, 1.0),
                )
            };
            let to = [to[0], side(!near, to[1]), to[2]];
            let Some(v) = launch_to(p, to, time, REAL) else {
                continue;
            };
            let s = v.iter().map(|c| c * c).sum::<f64>().sqrt() * 3.6;
            let (lo, hi) = match kind {
                "smash" => (110.0, 260.0),
                "clear" | "lift" => (50.0, 150.0),
                _ => (18.0, 150.0),
            };
            if !(lo..hi).contains(&s) || (kind == "smash" && v[2] > 0.0) {
                continue;
            }
            let f = fl(p, v);
            let over = (1..200)
                .map(|i| f.position(i as f64 * time / 200.0, REAL))
                .min_by(|a, b| (a[1] - 6.7).abs().total_cmp(&(b[1] - 6.7).abs()))
                .unwrap();
            if over[2] < 1.55 {
                continue;
            }
            ok = Some((kind, to, time));
            break;
        }
        let Some((kind, to, time)) = ok else { break };
        out.push(Hit { t, p, kind });
        p = to;
        t += time;
        near = !near;
    }
    out.push(Hit { t, p, kind: "end" });
    out
}
/// Shots of one match (one camera setup, one kind of shuttle) at the terminal speed that
/// explains them best, or at the textbook one.
fn run(
    cals: &[(Vec<Px>, Vec<CourtPoint>)],
    nz: Noise,
    reps: usize,
) -> Vec<(&'static str, bool, f64, f64, bool)> {
    let mut g = Rng(0x9E37_79B9_7F4A_7C15);
    let cfg = ShuttleWatcher::learned_flight_config();
    let mut rows = Vec::new();
    for (img, court) in cals {
        for _ in 0..reps {
            let cam = Camera::fit(img, court, 1920.0, 1080.0).unwrap();
            let off: Vec<Px> = img
                .iter()
                .map(|p| Px::new(p.x + nz.cal * g.n(), p.y + nz.cal * g.n()))
                .collect();
            let Some(est) = Camera::fit(&off, court, 1920.0, 1080.0) else {
                continue;
            };
            let vt = REAL * (1.0 + nz.vt * g.n());
            let mut games = Vec::new();
            for _ in 0..RALLIES {
                let hits = rally(&mut g, 7);
                let (mut flights, mut heard, mut feet) =
                    (Vec::new(), Vec::new(), [Vec::new(), Vec::new()]);
                let mut truth = Vec::new();
                for (i, h) in hits.iter().enumerate() {
                    let near = h.p[1] < 6.7;
                    if g.u() < nz.heard {
                        heard.push(h.t + 0.008 * g.n());
                    }
                    if near || i < 2 || g.u() >= nz.lost {
                        let body = CourtPoint::new(
                            h.p[0] + nz.reach * g.n(),
                            h.p[1] + if near { -0.4 } else { 0.4 } + nz.reach * g.n(),
                        );
                        if let Some(q) = cam.project([body.x, body.y, 0.0]) {
                            let q = Px::new(q.x + nz.feet_px * g.n(), q.y + nz.feet_px * g.n());
                            feet[usize::from(!near)].push((h.t, Some(floor(&est, q))));
                        }
                    }
                    let Some(nx) = hits.get(i + 1) else { break };
                    // The shuttle's own terminal speed differs: relaunch so that it still gets there.
                    let Some(v) = launch_to(h.p, nx.p, nx.t - h.t, vt) else {
                        continue;
                    };
                    truth.push((
                        h.t,
                        near,
                        v.iter().map(|c| c * c).sum::<f64>().sqrt() * 3.6,
                        h.kind,
                    ));
                    let f = fl(h.p, v);
                    let late = 1.0 + (nz.late * g.u()).floor();
                    let (mut t, mut px) = (Vec::new(), Vec::new());
                    let mut tt = h.t + (late + g.u()) / 30.0;
                    while tt < nx.t - 0.01 {
                        if let Some(q) = cam.project(f.position(tt - h.t, vt)) {
                            if (0.0..1920.0).contains(&q.x) && (0.0..1080.0).contains(&q.y) {
                                let (mut x, mut y) = (q.x + nz.px * g.n(), q.y + nz.px * g.n());
                                if g.u() < nz.wrong {
                                    x += 12.0 * g.n();
                                    y += 12.0 * g.n();
                                }
                                t.push(tt);
                                px.push(Px::new(x, y));
                            }
                        }
                        tt += 1.0 / 30.0;
                    }
                    if t.len() >= 5 {
                        flights.extend(fit_flight_trimmed(&est, &Track { t, px }, cfg));
                    }
                }
                let players: Vec<PlayerPath> = feet
                    .into_iter()
                    .enumerate()
                    .map(|(s, samples)| PlayerPath {
                        slot: s as u32,
                        samples,
                    })
                    .collect();
                games.push((flights, players, heard, truth));
            }
            let (mut f, mut p, mut h, mut truth) = (
                Vec::new(),
                vec![
                    PlayerPath {
                        slot: 0,
                        samples: vec![],
                    },
                    PlayerPath {
                        slot: 1,
                        samples: vec![],
                    },
                ],
                Vec::new(),
                Vec::new(),
            );
            for (i, (ff, pp, hh, tt)) in games.into_iter().enumerate() {
                let o = 40.0 * i as f64;
                f.extend(ff.into_iter().map(|mut x: Flight| {
                    x.t0 += o;
                    x.t_end += o;
                    x.track.t.iter_mut().for_each(|t| *t += o);
                    x
                }));
                for (a, b) in p.iter_mut().zip(pp) {
                    a.samples
                        .extend(b.samples.into_iter().map(|(t, q)| (t + o, q)));
                }
                h.extend(hh.into_iter().map(|t| t + o));
                truth.extend(tt.into_iter().map(|(t, a, b, c)| (t + o, a, b, c)));
            }
            let Some((shots, _)) = rally_shots(&est, &f, &[], &p, &h, VT, ShotFitConfig::default())
            else {
                continue;
            };
            let got = shots
                .iter()
                .filter_map(|s| s.fit.as_ref())
                .find(|f| f.cost == 0.0)
                .map_or(VT, |f| f.terminal_mps);
            VTS.with(|q| q.borrow_mut().push((got / vt - 1.0).abs()));
            {
                for s in &shots {
                    let Some(r) = truth.iter().min_by(|a, b| {
                        (a.0 - s.flight.t0)
                            .abs()
                            .total_cmp(&(b.0 - s.flight.t0).abs())
                    }) else {
                        continue;
                    };
                    rows.push((
                        r.3,
                        (s.slot == 0) == r.1,
                        r.2,
                        s.speed_mps * 3.6,
                        s.fit.as_ref().is_some_and(|q| q.confident),
                    ));
                }
            }
        }
    }
    rows
}
fn line(name: &str, r: &[&(&'static str, bool, f64, f64, bool)]) {
    if r.is_empty() {
        return;
    }
    let mut e: Vec<f64> = r.iter().map(|x| (x.3 / x.2 - 1.0).abs()).collect();
    e.sort_by(f64::total_cmp);
    let mut b: Vec<f64> = r.iter().map(|x| x.3 / x.2 - 1.0).collect();
    b.sort_by(f64::total_cmp);
    let q = |v: &[f64], p: f64| 100.0 * v[((v.len() - 1) as f64 * p) as usize];
    println!("{name:22} n{:5} side ok {:3.0}% | bias {:+5.1}% | err med {:5.1}% p90 {:5.1}% | >25%: {:4.1}% | sure {:3.0}%", r.len(),
        100.0 * r.iter().filter(|x| x.1).count() as f64 / r.len() as f64, q(&b, 0.5), q(&e, 0.5), q(&e, 0.9),
        100.0 * e.iter().filter(|x| **x > 0.25).count() as f64 / e.len() as f64, 100.0 * r.iter().filter(|x| x.4).count() as f64 / r.len() as f64);
}
fn main() {
    let cals: Vec<_> = std::env::args()
        .skip(1)
        .map(|p| {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
            let q: Vec<Vec<f64>> = v["points"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| {
                    a.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect()
                })
                .collect();
            (
                q.iter().map(|p| Px::new(p[0], p[1])).collect::<Vec<_>>(),
                q.iter()
                    .map(|p| CourtPoint::new(p[2], p[3]))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let reps = 2;
    let all = run(&cals, FULL, reps);
    line("EVERYTHING", &all.iter().collect::<Vec<_>>());
    line(
        "  sure only",
        &all.iter().filter(|r| r.4).collect::<Vec<_>>(),
    );
    for k in ["smash", "clear", "lift", "drive", "drop", "net"] {
        line(
            &format!("  {k}"),
            &all.iter().filter(|r| r.0 == k).collect::<Vec<_>>(),
        );
    }
    VTS.with(|q| {
        let mut v = q.take();
        v.sort_by(f64::total_cmp);
        println!(
            "  vt off: median {:.1}% max {:.1}%",
            100.0 * v[v.len() / 2],
            100.0 * v[v.len() - 1]
        )
    });
    if std::env::var("QUICK").is_ok() {
        return;
    }
    let cases: [(&str, Noise); 9] = [
        ("nothing (method)", NONE),
        (
            "seen late",
            Noise {
                late: FULL.late,
                ..NONE
            },
        ),
        (
            "hit not heard",
            Noise {
                heard: FULL.heard,
                ..NONE
            },
        ),
        (
            "shuttle px + wrong",
            Noise {
                px: FULL.px,
                wrong: FULL.wrong,
                ..NONE
            },
        ),
        (
            "feet px",
            Noise {
                feet_px: FULL.feet_px,
                ..NONE
            },
        ),
        (
            "reach",
            Noise {
                reach: FULL.reach,
                ..NONE
            },
        ),
        (
            "far player lost",
            Noise {
                lost: FULL.lost,
                ..NONE
            },
        ),
        (
            "court calibration",
            Noise {
                cal: FULL.cal,
                ..NONE
            },
        ),
        (
            "shuttle type/air",
            Noise {
                vt: FULL.vt,
                ..NONE
            },
        ),
    ];
    for (n, z) in cases {
        line(n, &run(&cals, z, reps).iter().collect::<Vec<_>>());
    }
}
