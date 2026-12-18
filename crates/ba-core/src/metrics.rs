//! Distance and heatmap from a sampled court-space track (T1.3).

use crate::court::{Court, CourtPoint};
use serde::{Deserialize, Serialize};

/// One sampled position of the tracked player.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub t: f64,
    pub pos: Option<CourtPoint>,
    /// Local metres-per-pixel at the foot point (from `Homography::metres_per_px`).
    /// Scales the jitter threshold with perspective; `None` uses `min_step_m` only.
    pub m_per_px: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct MovementConfig {
    /// Detector jitter (1 sigma) in pixels; converted to metres per sample with the
    /// local m/px, so far-court points are trusted less than near-court ones.
    pub jitter_px: f64,
    /// Measurement noise floor in metres (used when m/px is unknown).
    pub min_noise_m: f64,
    /// Process noise: white-acceleration density of the constant-velocity model (m/s^2).
    pub accel_noise: f64,
    /// Hysteresis on the smoothed path: a step counts once it exceeds
    /// max(min_step_m, min_step_px * local m/px), so residual wobble is ignored
    /// equally on the near and far court.
    pub min_step_m: f64,
    pub min_step_px: f64,
    /// Steps only count while the smoothed speed is above this (m/s): standing still
    /// has near-zero estimated velocity even when positions jitter.
    pub min_speed_mps: f64,
    /// Gaps longer than this break the path (no distance across them).
    pub max_gap_s: f64,
    /// A raw step faster than this is not running but a different person (an id switch)
    /// or a misdetection: it breaks the path like a gap.
    pub max_step_speed_mps: f64,
    pub cell_m: f64,
}

impl Default for MovementConfig {
    fn default() -> Self {
        Self {
            jitter_px: 3.0,
            min_noise_m: 0.03,
            accel_noise: 10.0,
            min_step_m: 0.02,
            min_step_px: 3.0,
            min_speed_mps: 0.7,
            max_gap_s: 1.0,
            // The quickest badminton lunges peak around 6 m/s; anything faster between two
            // samples is the tracker landing on someone else.
            max_step_speed_mps: 7.0,
            cell_m: 0.5,
        }
    }
}

/// One replay sample (see `MovementConfig::timeline`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelinePoint {
    pub t: f64,
    /// Smoothed court position; `None` when the player was not seen.
    pub pos: Option<CourtPoint>,
    /// Distance covered from the start up to `t`, metres.
    pub distance_m: f64,
    /// Smoothed speed, m/s (0 while standing).
    pub speed_mps: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Heatmap {
    pub cell_m: f64,
    pub cols: u32,
    pub rows: u32,
    /// Row-major, rows along court y. Sums to 1 when any sample exists.
    pub values: Vec<f64>,
}

/// Where the player was seen at this sample; a position or time that isn't a number counts as
/// not seen.
fn seen(s: &Sample) -> Option<CourtPoint> {
    s.pos
        .filter(|p| s.t.is_finite() && p.x.is_finite() && p.y.is_finite())
}

impl MovementConfig {
    pub fn distance(&self, samples: &[Sample]) -> f64 {
        self.timeline(samples).last().map_or(0.0, |p| p.distance_m)
    }

    /// Per-sample replay data: smoothed position, distance covered so far, and current
    /// speed. `distance()` is the last point's `distance_m`, so a counter driven by the
    /// timeline always ends on the reported total.
    pub fn timeline(&self, samples: &[Sample]) -> Vec<TimelinePoint> {
        let mut total = 0.0;
        let mut anchor: Option<(CourtPoint, f64)> = None;
        let breaks = self.breaks(samples);
        self.smooth_with_velocity(samples)
            .into_iter()
            .zip(breaks)
            .map(|((s, speed), new_segment)| {
                if new_segment {
                    anchor = None;
                }
                let Some(p) = s.pos else {
                    return TimelinePoint {
                        t: s.t,
                        pos: None,
                        distance_m: total,
                        speed_mps: 0.0,
                    };
                };
                let moving = speed >= self.min_speed_mps;
                if !moving {
                    // Stationary: re-anchor here so drift while standing never accumulates.
                    anchor = Some((p, s.t));
                } else {
                    let thr = self
                        .min_step_m
                        .max(s.m_per_px.map_or(0.0, |m| m * self.min_step_px));
                    match anchor {
                        Some((a, at)) if s.t - at <= self.max_gap_s => {
                            let d = p.dist(a);
                            anchor = Some(if d >= thr {
                                total += d;
                                (p, s.t)
                            } else {
                                (a, s.t)
                            });
                        }
                        _ => anchor = Some((p, s.t)),
                    }
                }
                TimelinePoint {
                    t: s.t,
                    pos: Some(p),
                    distance_m: total,
                    // The smoother can overshoot right after a break; never report more than
                    // a player can run.
                    speed_mps: if moving {
                        speed.min(self.max_step_speed_mps)
                    } else {
                        0.0
                    },
                }
            })
            .collect()
    }

    pub fn heatmap(&self, samples: &[Sample]) -> Heatmap {
        let cols = (Court::WIDTH / self.cell_m).ceil() as usize;
        let rows = (Court::LENGTH / self.cell_m).ceil() as usize;
        let mut values = vec![0.0; cols * rows];
        let mut n = 0.0;
        for s in self.smooth(samples) {
            let Some(p) = s.pos else { continue };
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            let c = ((p.x / self.cell_m) as isize).clamp(0, cols as isize - 1) as usize;
            let r = ((p.y / self.cell_m) as isize).clamp(0, rows as isize - 1) as usize;
            values[r * cols + c] += 1.0;
            n += 1.0;
        }
        if n > 0.0 {
            values.iter_mut().for_each(|v| *v /= n);
        }
        Heatmap {
            cell_m: self.cell_m,
            cols: cols as u32,
            rows: rows as u32,
            values,
        }
    }

    /// Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother, run separately on
    /// each segment of present samples (a gap > max_gap_s starts a new segment).
    pub fn smooth(&self, samples: &[Sample]) -> Vec<Sample> {
        self.smooth_with_velocity(samples)
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    }

    /// Smoothed samples plus smoothed speed (m/s) for present samples.
    pub fn smooth_with_velocity(&self, samples: &[Sample]) -> Vec<(Sample, f64)> {
        let mut out: Vec<(Sample, [f64; 2])> = samples
            .iter()
            .map(|s| (Sample { pos: seen(s), ..*s }, [0.0; 2]))
            .collect();
        let present: Vec<usize> = (0..samples.len())
            .filter(|&i| seen(&samples[i]).is_some())
            .collect();
        let breaks = self.breaks(samples);
        let mut seg_start = 0;
        for k in 1..=present.len() {
            let split = k == present.len() || breaks[present[k]];
            if split {
                let seg = &present[seg_start..k];
                for axis in 0..2 {
                    for (&i, [pos, vel]) in seg.iter().zip(self.rts_axis(samples, seg, axis)) {
                        if let Some(p) = out[i].0.pos.as_mut() {
                            if axis == 0 {
                                p.x = pos
                            } else {
                                p.y = pos
                            }
                        }
                        out[i].1[axis] = vel;
                    }
                }
                seg_start = k;
            }
        }
        out.into_iter()
            .map(|(s, v)| (s, v[0].hypot(v[1])))
            .collect()
    }

    /// True at each present sample that starts a new path segment: after a gap longer than
    /// `max_gap_s`, or after an impossible jump (see `max_step_speed_mps`).
    fn breaks(&self, samples: &[Sample]) -> Vec<bool> {
        let mut out = vec![false; samples.len()];
        let mut prev: Option<(CourtPoint, f64)> = None;
        for (i, s) in samples.iter().enumerate() {
            let Some(p) = seen(s) else { continue };
            out[i] = match prev {
                None => true,
                Some((q, t)) => {
                    // Two frames can carry the same time, or slightly swapped ones.
                    let dt = (s.t - t).max(0.0);
                    dt > self.max_gap_s || p.dist(q) > self.max_step_speed_mps * dt.max(1e-3)
                }
            };
            prev = Some((p, s.t));
        }
        out
    }

    fn rts_axis(&self, samples: &[Sample], idx: &[usize], axis: usize) -> Vec<[f64; 2]> {
        let z = |i: usize| {
            samples[i]
                .pos
                .map(|p| if axis == 0 { p.x } else { p.y })
                .unwrap_or(0.0)
        };
        let r = |i: usize| {
            let m = samples[i]
                .m_per_px
                .filter(|m| m.is_finite())
                .map_or(self.min_noise_m, |m| {
                    (m * self.jitter_px).max(self.min_noise_m)
                });
            m * m
        };
        let n = idx.len();
        // Filtered state [pos, vel] and covariance [pp, pv, vv]; predicted ones for the RTS pass.
        let (mut xf, mut pf) = (vec![[0.0; 2]; n], vec![[0.0; 3]; n]);
        let (mut xp, mut pp) = (vec![[0.0; 2]; n], vec![[0.0; 3]; n]);
        let q2 = self.accel_noise * self.accel_noise;
        for k in 0..n {
            let (x, p) = if k == 0 {
                ([z(idx[0]), 0.0], [r(idx[0]), 0.0, 25.0])
            } else {
                let dt = (samples[idx[k]].t - samples[idx[k - 1]].t).max(0.0);
                let [a, b] = xf[k - 1];
                let [c00, c01, c11] = pf[k - 1];
                (
                    [a + dt * b, b],
                    [
                        c00 + 2.0 * dt * c01 + dt * dt * c11 + q2 * dt.powi(4) / 4.0,
                        c01 + dt * c11 + q2 * dt.powi(3) / 2.0,
                        c11 + q2 * dt * dt,
                    ],
                )
            };
            xp[k] = x;
            pp[k] = p;
            let s = p[0] + r(idx[k]);
            let (k0, k1) = if s.is_finite() && s > 1e-18 {
                (p[0] / s, p[1] / s)
            } else {
                (0.0, 0.0)
            };
            let innov = z(idx[k]) - x[0];
            xf[k] = [x[0] + k0 * innov, x[1] + k1 * innov];
            pf[k] = [(1.0 - k0) * p[0], (1.0 - k0) * p[1], p[2] - k1 * p[1]];
        }
        // RTS backward pass: x_s[k] = x_f[k] + C (x_s[k+1] - x_p[k+1]), C = P_f F^T P_p^-1.
        let mut xs = xf.clone();
        let mut ps = pf.clone();
        for k in (0..n.saturating_sub(1)).rev() {
            let dt = (samples[idx[k + 1]].t - samples[idx[k]].t).max(0.0);
            let [f00, f01, f11] = pf[k];
            // P_f F^T with F = [[1, dt], [0, 1]]
            let (a, b, c, d) = (f00 + dt * f01, f01, f01 + dt * f11, f11);
            let [q00, q01, q11] = pp[k + 1];
            let det = q00 * q11 - q01 * q01;
            if !det.is_finite() || det.abs() < 1e-18 {
                continue;
            }
            let (i00, i01, i11) = (q11 / det, -q01 / det, q00 / det);
            let gain = [
                [a * i00 + b * i01, a * i01 + b * i11],
                [c * i00 + d * i01, c * i01 + d * i11],
            ];
            let dx = [xs[k + 1][0] - xp[k + 1][0], xs[k + 1][1] - xp[k + 1][1]];
            xs[k] = [
                xf[k][0] + gain[0][0] * dx[0] + gain[0][1] * dx[1],
                xf[k][1] + gain[1][0] * dx[0] + gain[1][1] * dx[1],
            ];
            let dp = [ps[k + 1][0] - q00, ps[k + 1][1] - q01, ps[k + 1][2] - q11];
            ps[k][0] = f00
                + gain[0][0] * (gain[0][0] * dp[0] + gain[0][1] * dp[1])
                + gain[0][1] * (gain[0][0] * dp[1] + gain[0][1] * dp[2]);
        }
        xs
    }
}

#[cfg(test)]
mod tests_support {
    use super::*;
    use crate::court::{Homography, Px};

    /// Deterministic uniform noise in [-a, a].
    pub struct Rng(u64);
    impl Rng {
        pub fn u(&mut self, a: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % 1_000_001) as f64 / 1_000_000.0 * 2.0 * a - a
        }
    }

    /// Footwork drill: 3 m side to side at y, 10 laps at 10 Hz (~2 m/s).
    pub fn drill(y: f64) -> Vec<CourtPoint> {
        (0..10)
            .flat_map(|lap| {
                (0..=15).map(move |i| {
                    let s = i as f64 / 15.0 * 3.0;
                    CourtPoint::new(1.5 + if lap % 2 == 0 { s } else { 3.0 - s }, y)
                })
            })
            .collect()
    }

    pub fn observe(
        cam: &Homography,
        path: &[CourtPoint],
        jitter_px: f64,
        seed: u64,
    ) -> Vec<Sample> {
        let mut rng = Rng(seed);
        path.iter()
            .enumerate()
            .map(|(i, p)| {
                let px = cam.unproject(*p).unwrap();
                let j = Px::new(px.x + rng.u(jitter_px), px.y + rng.u(jitter_px));
                Sample {
                    t: i as f64 * 0.1,
                    pos: cam.project(j),
                    m_per_px: cam.metres_per_px(j),
                }
            })
            .collect()
    }

    pub fn true_len(p: &[CourtPoint]) -> f64 {
        p.windows(2).map(|w| w[0].dist(w[1])).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::*;
    use super::*;
    use crate::court::tests::camera;

    /// T1.3 Done-when: 5 px injected jitter -> distance error < 5 %.
    #[test]
    fn jitter_5px_within_5_percent_near_and_far() {
        let cam = camera();
        let cfg = MovementConfig::default();
        for y in [1.0, 3.0, 5.0, 8.0, 10.0, 12.0] {
            let path = drill(y);
            for seed in 1..=20 {
                let d = cfg.distance(&observe(&cam, &path, 5.0, seed));
                let err = (d - true_len(&path)) / true_len(&path);
                assert!(
                    err.abs() < 0.05,
                    "y={y} seed={seed}: err {:.1}%",
                    err * 100.0
                );
            }
        }
    }

    /// 30 s standing still with 5 px jitter. Near half (camera side): < 1 m.
    /// Far baseline: < 3.5 m — far-court jitter is ~3x larger in metres; see ADR 0003.
    #[test]
    fn standing_still_adds_little_distance() {
        let cam = camera();
        let cfg = MovementConfig::default();
        for (y, limit) in [(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (12.0, 3.5)] {
            for seed in 1..=5 {
                let d = cfg.distance(&observe(
                    &cam,
                    &vec![CourtPoint::new(3.0, y); 300],
                    5.0,
                    seed,
                ));
                assert!(
                    d < limit,
                    "y={y} seed={seed}: {d:.2} m while standing still"
                );
            }
        }
    }

    #[test]
    fn timeline_counter_ends_on_total_and_tracks_speed() {
        let cam = camera();
        let cfg = MovementConfig::default();
        let path = drill(3.0); // ~2 m/s
        let samples = observe(&cam, &path, 5.0, 3);
        let tl = cfg.timeline(&samples);
        assert_eq!(tl.len(), samples.len());
        assert!((tl.last().unwrap().distance_m - cfg.distance(&samples)).abs() < 1e-12);
        assert!(
            tl.windows(2).all(|w| w[1].distance_m >= w[0].distance_m),
            "counter must never go down"
        );
        // Mid-lap (away from turns) speed should be close to the true 3 m / 1.5 s = 2 m/s.
        let mids: Vec<f64> = tl
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 16 == 8)
            .map(|(_, p)| p.speed_mps)
            .collect();
        let mean = mids.iter().sum::<f64>() / mids.len() as f64;
        assert!((mean - 2.0).abs() < 0.4, "mid-lap speed {mean:.2} m/s");
        let still = cfg.timeline(&observe(
            &cam,
            &vec![CourtPoint::new(3.0, 3.0); 100],
            5.0,
            4,
        ));
        let moving_frac =
            still.iter().filter(|p| p.speed_mps > 0.0).count() as f64 / still.len() as f64;
        assert!(
            moving_frac < 0.1,
            "standing reported as moving {:.0}% of the time",
            moving_frac * 100.0
        );
    }

    #[test]
    fn a_jump_to_another_person_adds_no_distance_or_speed() {
        // Standing at one spot, then the slot switches to someone 5 m away (0.1 s later).
        let mut samples: Vec<Sample> = (0..20)
            .map(|i| Sample {
                t: f64::from(i) * 0.1,
                pos: Some(CourtPoint::new(1.0, 2.0)),
                m_per_px: None,
            })
            .collect();
        samples.extend((20..40).map(|i| Sample {
            t: f64::from(i) * 0.1,
            pos: Some(CourtPoint::new(5.0, 5.0)),
            m_per_px: None,
        }));
        let tl = MovementConfig::default().timeline(&samples);
        assert!(
            tl.last().unwrap().distance_m < 0.2,
            "{}",
            tl.last().unwrap().distance_m
        );
        assert!(tl.iter().all(|p| p.speed_mps < 1.0));
    }

    #[test]
    fn long_gap_does_not_bridge() {
        let s = |t: f64, x: f64, y: f64| Sample {
            t,
            pos: Some(CourtPoint::new(x, y)),
            m_per_px: None,
        };
        let samples = [
            s(0.0, 0.0, 0.0),
            s(0.1, 0.0, 0.0),
            s(5.0, 6.0, 12.0),
            s(5.1, 6.0, 12.0),
        ];
        assert!(MovementConfig::default().distance(&samples) < 0.01);
    }

    /// Two frames with the same time (or slightly swapped ones), and values that aren't
    /// numbers, never put one in the results.
    #[test]
    fn repeated_times_and_bad_values_stay_finite() {
        let s = |t: f64, x: f64, y: f64| Sample {
            t,
            pos: Some(CourtPoint::new(x, y)),
            m_per_px: Some(0.01),
        };
        let mut no_scale = s(0.5, 1.2, 2.2);
        no_scale.m_per_px = Some(f64::INFINITY);
        let samples = [
            s(0.0, 1.0, 2.0),
            s(0.1, 1.1, 2.0),
            s(0.1, 1.1, 2.1),
            s(0.1, 1.1, 2.1),
            s(0.09, 1.2, 2.1),
            s(0.2, f64::NAN, 2.1),
            s(0.3, 1.2, f64::INFINITY),
            s(0.4, 1.3, 2.2),
            no_scale,
            s(f64::NAN, 1.3, 2.2),
            s(0.6, 1.4, 2.3),
        ];
        // With no noise floor at all the filter's gain would be 0 / 0.
        let no_noise = MovementConfig {
            jitter_px: 0.0,
            min_noise_m: 0.0,
            accel_noise: 0.0,
            ..MovementConfig::default()
        };
        for cfg in [MovementConfig::default(), no_noise] {
            let tl = cfg.timeline(&samples);
            assert_eq!(tl.len(), samples.len());
            for p in &tl {
                assert!(p.distance_m.is_finite() && p.speed_mps.is_finite(), "{p:?}");
                assert!(
                    p.pos.is_none_or(|q| q.x.is_finite() && q.y.is_finite()),
                    "{p:?}"
                );
            }
            assert!(tl[5].pos.is_none() && tl[6].pos.is_none());
            let h = cfg.heatmap(&samples);
            assert!(h.values.iter().all(|v| v.is_finite()));
            assert!((h.values.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn heatmap_shape_and_normalisation() {
        let samples: Vec<Sample> = (0..50)
            .map(|i| Sample {
                t: i as f64,
                pos: Some(CourtPoint::new((i % 6) as f64, (i % 13) as f64)),
                m_per_px: None,
            })
            .collect();
        let h = MovementConfig::default().heatmap(&samples);
        assert_eq!((h.cols, h.rows), (13, 27));
        assert!((h.values.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
