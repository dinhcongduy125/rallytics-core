//! Where the far side's shots come down on the near half, and how sure that is
//! (docs/ui-ux/specs/14-leave-or-hit.md).
//!
//! The free 3D flight (`fit_flight`) takes the next court's shuttle for ours, and is metres off
//! when only the start of a shot was seen. Here every shot is held by a racket of ours across
//! the net and must clear our net: what doesn't fit that is not read at all. Best of all is
//! the shuttle lying on the floor afterwards.
use super::*;

const NET_Y: f64 = crate::Court::LENGTH / 2.0;
/// Shuttles lying up to this far (m) outside the lines count.
pub(super) const MARGIN_M: f64 = 2.0;
/// The middle of a shuttle lying on the floor is this high (m).
const LYING_Z: f64 = 0.03;

/// How a landing is known, the surest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloorSource {
    /// Seen lying there. It may have slid a little after it touched down.
    Rested,
    /// Seen in the air all the way down.
    Seen,
    /// Flown on from where it was last seen (or hit back).
    Guessed,
}

/// Where a shuttle came down.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorPoint {
    /// When (s); for one that was hit back, when it would have.
    pub t: f64,
    /// Court metres, and their one-sigma uncertainty.
    pub x: f64,
    pub y: f64,
    pub sigma_x: f64,
    pub sigma_y: f64,
    pub source: FloorSource,
    /// The pieces (flights, in time order) that make up the shot. Empty when the shuttle was
    /// only seen lying there, and who hit it isn't known.
    pub flights: Vec<usize>,
    /// When the far player hit it.
    pub t_hit: Option<f64>,
    /// How long it would have flown on after the last sighting (s).
    pub ahead_s: f64,
    /// Something flew on before it came down: it was hit back.
    pub returned: bool,
}

impl FloorPoint {
    /// In or out is only said this many sigmas from the nearest line...
    const SURE_SIGMAS: f64 = 0.8;
    /// ...and not for a shot that had this long (s) still to fly when it was last seen.
    const MAX_AHEAD_S: f64 = 0.5;

    /// Whether it was in (true) or out on the near half; None when that is too close to say.
    pub fn is_in(&self, doubles: bool) -> Option<bool> {
        let width = crate::Court::WIDTH;
        let side = if doubles { 0.0 } else { 0.46 };
        if self.ahead_s > Self::MAX_AHEAD_S {
            return None;
        }
        let sigmas = [
            (self.x - side) / self.sigma_x,
            (width - side - self.x) / self.sigma_x,
            self.y / self.sigma_y,
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min);
        (sigmas.abs() > Self::SURE_SIGMAS).then_some(sigmas > 0.0)
    }
}

/// One shot by a far player, read from its pieces.
#[derive(Clone, Debug)]
struct Reading {
    ids: Vec<usize>,
    t_hit: f64,
    t: f64,
    at: [f64; 2],
    sigma: [f64; 2],
    seen: bool,
    rms_px: f64,
    ours: bool,
    /// Position and velocity at the contact.
    from: (V3, V3),
}

struct Down {
    /// Seconds after the contact.
    t: f64,
    at: [f64; 2],
    /// Height where it crossed the net line.
    net_z: Option<f64>,
}

/// Flown on from the contact down to the floor.
fn come_down(p: V3, v: V3, terminal_mps: f64) -> Option<Down> {
    const H: f64 = 1.0 / 120.0;
    let k = G / terminal_mps.powi(2);
    let (mut p, mut v, mut t) = (p, v, 0.0);
    let mut net_z = None;
    while t < 4.0 {
        let (np, nv) = step(p, v, H, k);
        if !np.iter().chain(&nv).all(|c| c.is_finite()) {
            return None;
        }
        if (p[1] - NET_Y) * (np[1] - NET_Y) <= 0.0 && np[1] != p[1] {
            net_z = Some(p[2] + (np[2] - p[2]) * (NET_Y - p[1]) / (np[1] - p[1]));
        }
        if np[2] <= 0.0 && p[2] > np[2] {
            let f = p[2] / (p[2] - np[2]);
            return Some(Down {
                t: t + H * f,
                at: [p[0] + (np[0] - p[0]) * f, p[1] + (np[1] - p[1]) * f],
                net_z,
            });
        }
        (p, v, t) = (np, nv, t + H);
    }
    None
}

pub(super) struct Finder<'a> {
    cam: &'a Camera,
    flights: &'a [Flight],
    /// Where the shuttle lay (start, end, court m at its middle's height).
    spots: Vec<(f64, f64, [f64; 2])>,
    roster: Roster<'a>,
    audio_hits: &'a [f64],
    terminal_mps: f64,
}

impl<'a> Finder<'a> {
    /// Pieces of one shot are at most this far apart (s): a high one leaves the picture.
    const LOST_S: f64 = 1.6;
    /// A shot is at most this many pieces, and others may fly in between (s).
    const PIECES: usize = 3;
    const BETWEEN: usize = 4;
    /// Worse than this (px) is no shot of ours; a piece more may cost a little.
    const MAX_RMS_PX: f64 = 4.5;
    const GOOD_RMS_PX: f64 = 3.5;
    /// Beyond the fit's own doubt (m): the calibration, the drag, the wind. Sideways and
    /// lengthways, where a low camera sees a metre as a few pixels.
    const FLOWN_SIGMA: [f64; 2] = [0.2, 0.45];
    const LYING_SIGMA: [f64; 2] = [0.25, 0.35];

    pub fn new(
        cam: &'a Camera,
        flights: &'a [Flight],
        spots: &[(f64, f64, [f64; 2])],
        players: &'a [PlayerPath],
        audio_hits: &'a [f64],
        terminal_mps: f64,
    ) -> Self {
        let c = cam.centre();
        // Spots are read off the floor; the shuttle's middle is a little nearer the camera.
        let up = (LYING_Z / c[2]).clamp(0.0, 1.0);
        let spots = spots
            .iter()
            .map(|s| {
                let at = [0, 1].map(|i| s.2[i] + (c[i] - s.2[i]) * up);
                (s.0, s.1, at)
            })
            .collect();
        Self {
            cam,
            flights,
            spots,
            roster: Roster::new(players),
            audio_hits,
            terminal_mps,
        }
    }

    fn track(&self, ids: &[usize]) -> Track {
        let mut track = Track {
            t: Vec::new(),
            px: Vec::new(),
        };
        for &i in ids {
            track.t.extend(&self.flights[i].track.t);
            track.px.extend(&self.flights[i].track.px);
        }
        track
    }

    /// `track` as one shot by the far player it fits best.
    fn read(&self, ids: &[usize], track: &Track) -> Option<Reading> {
        (0..self.roster.players.len())
            .filter(|&p| !self.roster.near(p, track.t[0]))
            .filter_map(|p| self.read_as(ids, track, p))
            .min_by(|a, b| a.rms_px.total_cmp(&b.rms_px))
    }

    fn read_as(&self, ids: &[usize], track: &Track, who: usize) -> Option<Reading> {
        let cfg = ShotFitConfig::default();
        let (t0, t_end) = (track.t[0], *track.t.last()?);
        // When it was hit: a hit heard since the flight before ended, else in between.
        let before = self.flights[..ids[0]]
            .iter()
            .map(|f| f.t_end)
            .filter(|e| (0.0..0.5).contains(&(t0 - e)))
            .max_by(f64::total_cmp);
        let room = before.map_or(0.2, |e| (t0 - e).clamp(0.04, 0.2));
        let heard_from = before.map_or(t0 - 0.4, |e| e - 0.05);
        let times: Vec<(f64, f64)> = self
            .audio_hits
            .iter()
            .filter(|&&a| a <= t0 + 0.02 && a >= heard_from)
            .map(|&a| (a, 0.015))
            .chain([(t0 - room / 2.0, (room / 2.0).clamp(0.03, 0.1))])
            .collect();
        let cam_c = self.cam.centre();
        let fit = |end: Option<EndPrior>| {
            times
                .iter()
                .filter_map(|&(t, t_sigma)| {
                    let q = self.roster.feet(who, t);
                    let mut c = ContactPrior::at_hitter(t, t_sigma, [q.at.x, q.at.y]);
                    c.xy_sigma = q.sigma;
                    let along = norm(sub([c.feet[0], c.feet[1], 1.5], cam_c));
                    let z_ray = (cam_c[2] + along * self.cam.ray(track.px[0])[2]).clamp(0.4, 3.2);
                    c.z = 0.5 * 1.8 + 0.5 * z_ray;
                    c.z_sigma = 0.55;
                    let (q, cov) = fit_shot_cov(self.cam, track, c, end, self.terminal_mps, cfg)?;
                    // A hit heard that fits as well is the better guess.
                    let cost = q.cost + if t_sigma > 0.02 { 9.0 } else { 0.0 };
                    Some((cost, q, cov))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|b| (b.1, b.2))
        };
        let (mut q, mut cov) = fit(None)?;
        let mut down = come_down(q.p, q.v, self.terminal_mps)?;
        let mut seen = false;
        if q.position(t_end)[2] < 0.4 {
            // Down by the last sighting: hold it to that.
            let end = EndPrior::Floor { t: t_end, at: None };
            if let Some((f, c)) = fit(Some(end)).filter(|f| f.0.rms_px <= 1.3 * q.rms_px.max(2.0)) {
                if let Some(d) = come_down(f.p, f.v, self.terminal_mps) {
                    (q, cov, down, seen) = (f, c, d, true);
                }
            }
        }
        // The fit's own doubt, carried down to the floor.
        let x = [q.p[0], q.p[1], q.p[2], q.v[0], q.v[1], q.v[2]];
        let mut slope = [[0.0; 6]; 2];
        for j in 0..6 {
            const H: f64 = 1e-3;
            let mut y = x;
            y[j] += H;
            let d = come_down([y[0], y[1], y[2]], [y[3], y[4], y[5]], self.terminal_mps)?;
            slope[0][j] = (d.at[0] - down.at[0]) / H;
            slope[1][j] = (d.at[1] - down.at[1]) / H;
        }
        let sigma = [0, 1].map(|i| {
            let mut var = 0.0;
            for a in 0..6 {
                for b in 0..6 {
                    var += slope[i][a] * cov[a * 7 + b] * slope[i][b];
                }
            }
            var.max(0.0).sqrt().hypot(Self::FLOWN_SIGMA[i])
        });
        // From our far half, over our net (or tapped right at it), no faster than a smash.
        let over = if q.p[1] > NET_Y + 0.1 {
            down.net_z.is_some_and(|z| z >= cfg.net_clear_m - 0.05)
        } else {
            q.p[1] > NET_Y - 0.5 && down.net_z.is_none()
        };
        let ours = over
            && q.rms_px <= Self::MAX_RMS_PX
            && (-0.8..crate::Court::WIDTH + 0.8).contains(&q.p[0])
            && q.p[1] < crate::Court::LENGTH + 1.0
            && q.speed_mps <= 90.0;
        let t = q.t + down.t;
        (t.is_finite() && down.at.iter().chain(&sigma).all(|c| c.is_finite())).then(|| Reading {
            ids: ids.to_vec(),
            t_hit: q.t,
            t,
            at: down.at,
            sigma,
            seen,
            rms_px: q.rms_px,
            ours,
            from: (q.p, q.v),
        })
    }

    /// Whether a shot read from one piece flies on to about where flight `i` starts: worth
    /// trying them as one.
    fn leads_to(&self, r: &Reading, i: usize) -> bool {
        const NEAR_PX: f64 = 250.0;
        let k = G / self.terminal_mps.powi(2);
        let f = &self.flights[i];
        let at = simulate(r.from.0, r.from.1, &[(f.t0 - r.t_hit).max(0.0)], k)[0];
        self.cam
            .project(at)
            .is_some_and(|q| q.dist(f.track.px[0]) < NEAR_PX)
    }

    /// The shot that flight `i` is the last piece of: the most pieces that still fit as one.
    fn shot_ending(&self, i: usize, alone: &[Option<Reading>]) -> Option<Reading> {
        let mut all: Vec<Reading> = alone[i].iter().cloned().collect();
        let mut ids = vec![i];
        while ids.len() < Self::PIECES {
            let t0 = self.flights[ids[0]].t0;
            let now = (ids[0].saturating_sub(Self::BETWEEN)..ids[0])
                .filter(|&j| {
                    let gap = t0 - self.flights[j].t_end;
                    gap > 0.0
                        && gap <= Self::LOST_S
                        && alone[j].as_ref().is_some_and(|r| self.leads_to(r, ids[0]))
                })
                .filter_map(|j| {
                    let more: Vec<usize> = [j].into_iter().chain(ids.iter().copied()).collect();
                    self.read(&more, &self.track(&more))
                })
                .min_by(|a, b| a.rms_px.total_cmp(&b.rms_px))
                .filter(|r| r.rms_px <= Self::MAX_RMS_PX + 0.5);
            let Some(r) = now else { break };
            ids.clone_from(&r.ids);
            all.push(r);
        }
        all.retain(|r| r.ours);
        let best = all.iter().map(|r| r.rms_px).min_by(f64::total_cmp)?;
        let limit = Self::GOOD_RMS_PX.max(1.5 * best);
        all.into_iter().rfind(|r| r.rms_px <= limit)
    }

    /// Every landing on (or just off) the near half, in time order.
    pub fn landings(&self) -> Vec<FloorPoint> {
        let alone: Vec<Option<Reading>> = (0..self.flights.len())
            .map(|i| self.read(&[i], &self.track(&[i])))
            .collect();
        let shots: Vec<Option<Reading>> = (0..self.flights.len())
            .map(|i| self.shot_ending(i, &alone))
            .collect();
        // A piece of a longer shot has no landing of its own.
        let mut inner = vec![false; self.flights.len()];
        for r in shots.iter().flatten() {
            for &i in &r.ids[..r.ids.len() - 1] {
                inner[i] = true;
            }
        }
        let mut lain = vec![false; self.spots.len()];
        let mut out: Vec<FloorPoint> = Vec::new();
        for (i, r) in shots.into_iter().enumerate() {
            let Some(r) = r.filter(|_| !inner[i]) else {
                continue;
            };
            let t_end = self.flights[i].t_end;
            let returned = self.flights[i + 1..]
                .iter()
                .any(|f| f.t0 > t_end - 0.02 && f.t0 < r.t + 0.1);
            let mut point = FloorPoint {
                t: r.t,
                x: r.at[0],
                y: r.at[1],
                sigma_x: r.sigma[0],
                sigma_y: r.sigma[1],
                source: if r.seen {
                    FloorSource::Seen
                } else {
                    FloorSource::Guessed
                },
                flights: r.ids,
                t_hit: Some(r.t_hit),
                ahead_s: (r.t - t_end).max(0.0),
                returned,
            };
            if !returned {
                // Lying about where it was headed, soon after.
                let lay = self
                    .spots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| (-0.4..1.5).contains(&(s.0 - r.t)))
                    .map(|(k, s)| {
                        let dx = (s.2[0] - r.at[0]) / (1.2 + r.sigma[0]);
                        let dy = (s.2[1] - r.at[1]) / (1.2 + 2.0 * r.sigma[1]);
                        (k, dx.hypot(dy))
                    })
                    .filter(|s| s.1 <= 1.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((k, _)) = lay {
                    lain[k] = true;
                    (point.x, point.y) = (self.spots[k].2[0], self.spots[k].2[1]);
                    [point.sigma_x, point.sigma_y] = Self::LYING_SIGMA;
                    (point.source, point.ahead_s) = (FloorSource::Rested, 0.0);
                }
            }
            out.push(point);
        }
        for (s, _) in self.spots.iter().zip(&lain).filter(|s| !s.1) {
            // Nobody's shot was read there: only on our court, or it is the neighbours'.
            if crate::Court::contains(CourtPoint::new(s.2[0], s.2[1]), 0.5) {
                out.push(FloorPoint {
                    t: s.0,
                    x: s.2[0],
                    y: s.2[1],
                    sigma_x: Self::LYING_SIGMA[0],
                    sigma_y: Self::LYING_SIGMA[1],
                    source: FloorSource::Rested,
                    flights: Vec::new(),
                    t_hit: None,
                    ahead_s: 0.0,
                    returned: false,
                });
            }
        }
        out.retain(|p| (-2.5..NET_Y + 0.6).contains(&p.y));
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        out
    }

    /// `p`'s shot read again without what was seen in its last `cut_s` seconds.
    pub fn seen_until(&self, p: &FloorPoint, cut_s: f64) -> Option<FloorPoint> {
        let mut track = self.track(&p.flights);
        let until = track.t.last()? - cut_s;
        let n = track.t.partition_point(|t| *t <= until);
        if n < 6 {
            return None;
        }
        track.t.truncate(n);
        track.px.truncate(n);
        let r = self.read(&p.flights, &track).filter(|r| r.ours)?;
        Some(FloorPoint {
            t: r.t,
            x: r.at[0],
            y: r.at[1],
            sigma_x: r.sigma[0],
            sigma_y: r.sigma[1],
            source: FloorSource::Guessed,
            ahead_s: (r.t - track.t[n - 1]).max(0.0),
            ..p.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1.6 m up, 3 m behind the near baseline, looking slightly down.
    fn camera() -> Camera {
        let pitch: f64 = 0.1;
        let fwd = [0.0, pitch.cos(), -pitch.sin()];
        let right = [1.0, 0.0, 0.0];
        let rot = [right, cross(fwd, right), fwd];
        Camera {
            focal_px: 900.0,
            cx: 960.0,
            cy: 540.0,
            rot,
            trans: scale(mat_vec(&rot, [3.05, -3.0, 1.6]), -1.0),
            rms_px: 0.0,
        }
    }

    const FAR: V3 = [3.0, 11.0, 2.4];
    const VT: f64 = 6.7;

    fn player(slot: u32, x: f64, y: f64) -> PlayerPath {
        PlayerPath {
            slot,
            samples: (0..100)
                .map(|i| (f64::from(i) * 0.1, Some(CourtPoint::new(x, y))))
                .collect(),
        }
    }

    /// The piece seen from `from` to `to` s after a shot hit at 2 s from `p` with `v`.
    fn piece(cam: &Camera, p: V3, v: V3, from: f64, to: f64) -> Flight {
        let k = G / VT.powi(2);
        let ts: Vec<f64> = (0..200)
            .map(|i| f64::from(i) / 30.0)
            .filter(|t| (from..=to).contains(t))
            .collect();
        let path = simulate(p, v, &ts, k);
        Flight {
            t0: 2.0 + ts[0],
            p0: path[0],
            v0: scale(sub(path[1], path[0]), 30.0),
            t_end: 2.0 + ts[ts.len() - 1],
            rms_px: 0.0,
            track: Track {
                t: ts.iter().map(|t| 2.0 + t).collect(),
                px: path.iter().map(|p| cam.project(*p).unwrap()).collect(),
            },
        }
    }

    fn find(cam: &Camera, flights: &[Flight], spots: &[(f64, f64, [f64; 2])]) -> Vec<FloorPoint> {
        let players = [player(0, 3.0, 3.0), player(1, FAR[0], FAR[1] + 0.4)];
        Finder::new(cam, flights, spots, &players, &[], VT).landings()
    }

    /// A shot from the far player that comes down at `to`, `time` s later.
    fn shot_to(to: [f64; 2], time: f64) -> (V3, Down) {
        let v = launch_to(FAR, [to[0], to[1], 0.0], time, VT).unwrap();
        (v, come_down(FAR, v, VT).unwrap())
    }

    #[test]
    fn a_shot_seen_down_past_the_sideline_is_out() {
        let cam = camera();
        let (v, down) = shot_to([6.9, 2.0], 1.3);
        let got = find(&cam, &[piece(&cam, FAR, v, 0.1, down.t)], &[]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert!((got[0].x - down.at[0]).abs() < 0.2, "{got:?}");
        assert!((got[0].y - down.at[1]).abs() < 0.5, "{got:?}");
        assert_eq!(got[0].source, FloorSource::Seen);
        assert_eq!(got[0].is_in(true), Some(false));
        assert!(!got[0].returned);
    }

    #[test]
    fn a_shot_lost_for_a_moment_is_read_as_one() {
        let cam = camera();
        let (v, down) = shot_to([1.5, 2.5], 1.5);
        let pieces = [
            piece(&cam, FAR, v, 0.1, 0.45),
            piece(&cam, FAR, v, 0.95, down.t - 0.1),
        ];
        let got = find(&cam, &pieces, &[]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].flights, [0, 1]);
        assert!((got[0].x - 1.5).abs() < 0.2, "{got:?}");
        assert_eq!(got[0].is_in(true), Some(true));
    }

    #[test]
    fn the_next_courts_shuttle_is_not_ours() {
        let cam = camera();
        // Hit on the court to the right, where nobody of ours stands.
        let from = [10.5, 11.0, 2.4];
        let v = launch_to(from, [9.0, 2.0, 0.0], 1.3, VT).unwrap();
        let got = find(&cam, &[piece(&cam, from, v, 0.1, 1.3)], &[]);
        assert!(got.is_empty(), "{got:?}");
        // Nor is one lying there.
        assert!(find(&cam, &[], &[(3.0, 4.0, [7.5, 2.0])]).is_empty());
    }

    #[test]
    fn where_it_lies_beats_where_it_was_headed() {
        let cam = camera();
        let (v, down) = shot_to([5.9, 3.0], 1.3);
        let seen = piece(&cam, FAR, v, 0.1, down.t - 0.2);
        let t = 2.0 + down.t;
        let got = find(&cam, &[seen], &[(t + 0.3, t + 2.0, [6.6, 3.1])]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].source, FloorSource::Rested);
        assert!((got[0].x - 6.6).abs() < 0.1);
        assert_eq!(got[0].is_in(true), Some(false));
        assert_eq!(got[0].is_in(false), Some(false));
    }

    #[test]
    fn too_far_to_fly_or_too_close_to_the_line_is_not_called() {
        let cam = camera();
        let (v, _) = shot_to([3.0, 1.0], 1.6);
        let got = find(&cam, &[piece(&cam, FAR, v, 0.1, 0.6)], &[]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].is_in(true), None, "{got:?}");
        let (v, down) = shot_to([6.15, 2.0], 1.3);
        let got = find(&cam, &[piece(&cam, FAR, v, 0.1, down.t)], &[]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].is_in(true), None, "{got:?}");
    }

    #[test]
    fn a_shot_hit_back_is_marked() {
        let cam = camera();
        let (v, _) = shot_to([3.2, 1.0], 1.4);
        let back = launch_to([3.1, 3.0, 1.0], [3.0, 11.0, 1.5], 1.0, VT).unwrap();
        let mut reply = piece(&cam, [3.1, 3.0, 1.0], back, 0.1, 0.8);
        let shift = 1.05;
        reply.t0 += shift;
        reply.t_end += shift;
        for t in &mut reply.track.t {
            *t += shift;
        }
        let got = find(&cam, &[piece(&cam, FAR, v, 0.1, 1.05), reply], &[]);
        assert!(
            got.iter().any(|p| p.flights == [0] && p.returned),
            "{got:?}"
        );
    }
}
