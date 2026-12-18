//! Multi-player tracking (T1.2): ByteTrack-style two-stage association with a
//! constant-velocity Kalman filter on the court-space foot point, court-polygon
//! filtering, and an optional colour-histogram appearance cue for doubles swaps.
//! The user's tap seeds which track is "me".

use crate::court::{Court, CourtPoint, Homography, Px};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn iou(&self, o: &Rect) -> f64 {
        let ix = (self.x + self.w).min(o.x + o.w) - self.x.max(o.x);
        let iy = (self.y + self.h).min(o.y + o.h) - self.y.max(o.y);
        if ix <= 0.0 || iy <= 0.0 {
            return 0.0;
        }
        let inter = ix * iy;
        inter / (self.w * self.h + o.w * o.h - inter)
    }
    fn shifted(&self, dx: f64, dy: f64) -> Rect {
        Rect {
            x: self.x + dx,
            y: self.y + dy,
            ..*self
        }
    }
}

/// One person detection in image pixels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub bbox: Rect,
    /// Ground contact point (ankle midpoint, else bbox bottom-centre).
    pub foot: Px,
    pub score: f64,
    /// L1-normalised colour histogram of the torso; empty when unavailable.
    pub hist: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackerConfig {
    pub court_margin_m: f64,
    pub high_score: f64,
    pub low_score: f64,
    pub max_speed_mps: f64,
    pub gate_slack_m: f64,
    /// Seconds a track survives without a match.
    pub max_age_s: f64,
    /// Weight of appearance distance (0..1 Bhattacharyya) in the association cost.
    pub appearance_weight: f64,
    /// Max image distance (fraction of frame width) between the tap and the seeded track.
    pub seed_radius_frac: f64,
    /// When the user's track dies, a new track can take over only within this distance (m).
    pub handoff_radius_m: f64,
    /// Largest distance (m) a track may jump to a detection, however long it coasted.
    pub max_gate_m: f64,
    /// Kalman process noise (m/s^2) and measurement noise (m).
    pub accel_noise: f64,
    pub meas_noise_m: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            court_margin_m: 1.5,
            high_score: 0.5,
            low_score: 0.1,
            max_speed_mps: 8.0,
            gate_slack_m: 0.6,
            max_age_s: 2.0,
            appearance_weight: 1.0,
            seed_radius_frac: 0.15,
            handoff_radius_m: 3.0,
            max_gate_m: 3.5,
            accel_noise: 6.0,
            meas_noise_m: 0.08,
        }
    }
}

/// Constant-velocity Kalman filter, state [x, y, vx, vy], x/y decoupled.
#[derive(Clone, Debug)]
struct Kalman {
    s: [f64; 4],
    // Per axis 2x2 covariance [pp, pv, vv].
    px: [f64; 3],
    py: [f64; 3],
}

impl Kalman {
    fn new(p: CourtPoint, r: f64) -> Self {
        let r2 = r * r;
        Self {
            s: [p.x, p.y, 0.0, 0.0],
            px: [r2, 0.0, 4.0],
            py: [r2, 0.0, 4.0],
        }
    }
    fn predict(&mut self, dt: f64, q: f64, max_speed: f64) {
        // One bad match (feet of someone else) can leave a speed no player runs at; coasting
        // on it would carry the track across the court.
        let v = self.s[2].hypot(self.s[3]);
        if v > max_speed {
            self.s[2] *= max_speed / v;
            self.s[3] *= max_speed / v;
        }
        self.s[0] += self.s[2] * dt;
        self.s[1] += self.s[3] * dt;
        let q2 = q * q;
        for c in [&mut self.px, &mut self.py] {
            let [pp, pv, vv] = *c;
            *c = [
                pp + 2.0 * dt * pv + dt * dt * vv + q2 * dt.powi(4) / 4.0,
                pv + dt * vv + q2 * dt.powi(3) / 2.0,
                vv + q2 * dt * dt,
            ];
        }
    }
    fn update(&mut self, z: CourtPoint, r: f64) {
        let r2 = r * r;
        for (axis, c) in [(0usize, &mut self.px), (1, &mut self.py)] {
            let [pp, pv, vv] = *c;
            let k0 = pp / (pp + r2);
            let k1 = pv / (pp + r2);
            let innov = [z.x, z.y][axis] - self.s[axis];
            self.s[axis] += k0 * innov;
            self.s[axis + 2] += k1 * innov;
            *c = [(1.0 - k0) * pp, (1.0 - k0) * pv, vv - k1 * pv];
        }
    }
    fn pos(&self) -> CourtPoint {
        CourtPoint::new(self.s[0], self.s[1])
    }
}

#[derive(Clone, Debug)]
struct Track {
    id: u32,
    kf: Kalman,
    bbox: Rect,
    /// Pixel velocity of the bbox, for IoU prediction.
    vel_px: (f64, f64),
    hist: Vec<f32>,
    /// Colour of the latest matched detection (unsmoothed), for spotting an id swap.
    seen_hist: Vec<f32>,
    last_seen: f64,
    last_t: f64,
    hits: u32,
    /// Court position when last matched to a detection.
    seen_pos: CourtPoint,
}

/// State of one track after an update.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackState {
    pub id: u32,
    pub pos: CourtPoint,
    pub bbox: Rect,
    /// True when matched to a detection this frame (false = coasting on prediction).
    pub observed: bool,
}

pub struct Tracker {
    h: Homography,
    cfg: TrackerConfig,
    frame_width: f64,
    tracks: Vec<Track>,
    next_id: u32,
    /// People picked before analysis; index 0 is the user.
    targets: Vec<Target>,
}

/// One picked person and the track currently following them.
#[derive(Clone, Debug, Default)]
struct Target {
    /// Tapped foot point (image px) until a track is bound to it.
    seed: Option<Px>,
    selected: Option<u32>,
    /// Where they were last seen and the track colour then.
    last: Option<(CourtPoint, Vec<f32>)>,
    /// Their shirt colour, learnt slowly while tracked; drives re-finding them.
    hist: Vec<f32>,
    /// When their track was lost (s), while it stays lost.
    lost_since: Option<f64>,
    /// Consecutive updates in which another track looked more like them than theirs.
    swap_votes: u32,
    /// The half they play on (true = the camera's), once known. Where they were last seen
    /// can be a step over the net line (feet in a lunge, a wrong match); this changes only
    /// after they've been seen clearly on the other half for a while (changing ends).
    home_near: Option<bool>,
    /// Consecutive sightings clearly on the other half.
    away: u32,
}

impl Tracker {
    pub fn new(h: Homography, frame_width: f64, cfg: TrackerConfig) -> Self {
        Self {
            h,
            cfg,
            frame_width,
            tracks: vec![],
            next_id: 1,
            targets: vec![Target::default()],
        }
    }

    /// The user tapped their own feet at `foot` (image px) on the first frames.
    pub fn seed(&mut self, foot: Px) {
        self.targets[0] = Target {
            seed: Some(foot),
            ..Target::default()
        };
    }

    /// Another picked person (partner, opponent), tapped at `foot` on the first frames.
    /// Returns their index for `target_state`.
    pub fn add_target(&mut self, foot: Px) -> usize {
        self.targets.push(Target {
            seed: Some(foot),
            ..Target::default()
        });
        self.targets.len() - 1
    }

    pub fn selected_id(&self) -> Option<u32> {
        self.targets[0].selected
    }

    /// Id of the track following picked person `i`, observed this frame or not.
    pub fn target_track(&self, i: usize) -> Option<u32> {
        self.targets.get(i)?.selected
    }

    /// The track following picked person `i` if it was observed this frame.
    pub fn target_state<'a>(&self, i: usize, states: &'a [TrackState]) -> Option<&'a TrackState> {
        let id = self.targets.get(i)?.selected?;
        states.iter().find(|s| s.id == id && s.observed)
    }

    /// Advance to time `t` (s) with this frame's detections. Returns all live tracks.
    pub fn update(&mut self, t: f64, dets: &[Detection]) -> Vec<TrackState> {
        let cfg = self.cfg;
        let mid = Court::LENGTH / 2.0;
        for tr in &mut self.tracks {
            let dt = (t - tr.last_t).max(0.0);
            tr.kf.predict(dt, cfg.accel_noise, cfg.max_speed_mps);
            tr.last_t = t;
            // A coasting prediction doesn't carry a player through the net: they stay on the
            // half they were last seen on (a step over the line at most).
            let near = tr.seen_pos.y < mid;
            let y = tr.kf.s[1];
            if near && y > mid + NET_SLACK_M || !near && y < mid - NET_SLACK_M {
                tr.kf.s[1] = if near {
                    mid + NET_SLACK_M
                } else {
                    mid - NET_SLACK_M
                };
                tr.kf.s[3] = 0.0;
            }
        }

        // Court-polygon filter.
        let cands: Vec<(usize, CourtPoint)> = dets
            .iter()
            .enumerate()
            .filter(|(_, d)| d.score >= cfg.low_score)
            .filter_map(|(i, d)| {
                self.h
                    .project(d.foot)
                    .filter(|p| Court::contains(*p, cfg.court_margin_m))
                    .map(|p| (i, p))
            })
            .collect();
        let (high, low): (Vec<_>, Vec<_>) = cands
            .into_iter()
            .partition(|(i, _)| dets[*i].score >= cfg.high_score);

        let mut matched_track = vec![false; self.tracks.len()];
        let mut observed = vec![false; self.tracks.len()];
        let mut unmatched_high = vec![];
        for (stage, pool) in [(0, high), (1, low)] {
            let pairs = self.associate(t, dets, &pool, &matched_track, stage == 0);
            let mut used = vec![false; pool.len()];
            for (ti, pi) in pairs {
                let (di, pos) = pool[pi];
                used[pi] = true;
                matched_track[ti] = true;
                observed[ti] = true;
                self.apply(ti, t, &dets[di], pos);
            }
            if stage == 0 {
                unmatched_high = pool
                    .into_iter()
                    .zip(used)
                    .filter(|(_, u)| !u)
                    .map(|(c, _)| c)
                    .collect();
            }
        }

        for (di, pos) in unmatched_high {
            let d = &dets[di];
            self.tracks.push(Track {
                id: self.next_id,
                kf: Kalman::new(pos, cfg.meas_noise_m),
                bbox: d.bbox,
                vel_px: (0.0, 0.0),
                hist: d.hist.clone(),
                seen_hist: d.hist.clone(),
                last_seen: t,
                last_t: t,
                hits: 1,
                seen_pos: pos,
            });
            observed.push(true);
            self.next_id += 1;
        }

        // Drop stale tracks.
        let keep: Vec<bool> = self
            .tracks
            .iter()
            .map(|tr| t - tr.last_seen <= cfg.max_age_s)
            .collect();
        let mut i = 0;
        self.tracks.retain(|_| {
            i += 1;
            keep[i - 1]
        });
        let observed: Vec<bool> = observed
            .into_iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(o, _)| o)
            .collect();

        for i in 0..self.targets.len() {
            self.resolve_target(i, t);
        }
        self.tracks
            .iter()
            .zip(observed)
            .map(|(tr, obs)| TrackState {
                id: tr.id,
                pos: tr.kf.pos(),
                bbox: tr.bbox,
                observed: obs,
            })
            .collect()
    }

    /// Court position of the user's track if it was observed this frame.
    pub fn selected_position(&self, states: &[TrackState]) -> Option<CourtPoint> {
        self.selected_state(states).map(|s| s.pos)
    }

    /// The user's track if it was observed this frame.
    pub fn selected_state<'a>(&self, states: &'a [TrackState]) -> Option<&'a TrackState> {
        self.target_state(0, states)
    }

    fn associate(
        &self,
        t: f64,
        dets: &[Detection],
        pool: &[(usize, CourtPoint)],
        taken: &[bool],
        use_app: bool,
    ) -> Vec<(usize, usize)> {
        let cfg = self.cfg;
        let mut costs = vec![];
        for (ti, tr) in self.tracks.iter().enumerate() {
            if taken[ti] {
                continue;
            }
            let dt = (t - tr.last_seen).max(1e-3);
            // While a track coasts the gate grows with time, but never past a few metres:
            // someone across the court is a different person, not where we went.
            let gate = (cfg.max_speed_mps * dt + cfg.gate_slack_m).min(cfg.max_gate_m);
            let mid = Court::LENGTH / 2.0;
            let pred_box = tr.bbox.shifted(tr.vel_px.0 * dt, tr.vel_px.1 * dt);
            for (pi, (di, pos)) in pool.iter().enumerate() {
                let dm = tr.kf.pos().dist(*pos);
                // Nobody walks through the net between two frames.
                let crosses = (tr.seen_pos.y < mid) != (pos.y < mid)
                    && (tr.seen_pos.y - mid).abs().min((pos.y - mid).abs()) > NET_SLACK_M;
                if dm > gate || crosses {
                    continue;
                }
                let iou = pred_box.iou(&dets[*di].bbox);
                let colour = bhattacharyya(&tr.hist, &dets[*di].hist);
                // A clearly different shirt is someone else, however close (a partner the
                // track would otherwise slide onto while its player is hidden).
                if colour > MAX_MATCH_COLOUR {
                    continue;
                }
                let app = if use_app { colour } else { 0.0 };
                let cost = (1.0 - iou) + dm / gate + cfg.appearance_weight * app;
                costs.push((cost, ti, pi));
            }
        }
        // Greedy lowest-cost matching (track counts are tiny: 2-4 players).
        costs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut tu, mut pu) = (vec![false; self.tracks.len()], vec![false; pool.len()]);
        let mut out = vec![];
        for (_, ti, pi) in costs {
            if !tu[ti] && !pu[pi] {
                tu[ti] = true;
                pu[pi] = true;
                out.push((ti, pi));
            }
        }
        out
    }

    fn apply(&mut self, ti: usize, t: f64, d: &Detection, pos: CourtPoint) {
        let r = self.cfg.meas_noise_m;
        let tr = &mut self.tracks[ti];
        let dt = (t - tr.last_seen).max(1e-3);
        let (ox, oy) = (tr.bbox.x + tr.bbox.w / 2.0, tr.bbox.y + tr.bbox.h);
        let (nx, ny) = (d.bbox.x + d.bbox.w / 2.0, d.bbox.y + d.bbox.h);
        tr.vel_px = (
            0.5 * tr.vel_px.0 + 0.5 * (nx - ox) / dt,
            0.5 * tr.vel_px.1 + 0.5 * (ny - oy) / dt,
        );
        tr.kf.update(pos, r);
        tr.seen_pos = pos;
        tr.bbox = d.bbox;
        if !d.hist.is_empty() {
            tr.hist = if tr.hist.len() == d.hist.len() {
                tr.hist
                    .iter()
                    .zip(&d.hist)
                    .map(|(a, b)| 0.9 * a + 0.1 * b)
                    .collect()
            } else {
                d.hist.clone()
            };
        }
        tr.seen_hist = d.hist.clone();
        tr.last_seen = t;
        tr.hits += 1;
    }

    /// Tracks held by picked people other than `i`.
    fn held_by_others(&self, i: usize) -> Vec<u32> {
        self.targets
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != i)
            .filter_map(|(_, tg)| tg.selected)
            .collect()
    }

    fn resolve_target(&mut self, i: usize, t: f64) {
        let held = self.held_by_others(i);
        if let Some(seed) = self.targets[i].seed {
            let radius = self.cfg.seed_radius_frac * self.frame_width;
            let best = self
                .tracks
                .iter()
                .filter(|tr| !held.contains(&tr.id))
                .filter_map(|tr| {
                    let foot = Px::new(tr.bbox.x + tr.bbox.w / 2.0, tr.bbox.y + tr.bbox.h);
                    let d = self
                        .h
                        .unproject(tr.kf.pos())
                        .map(|p| p.dist(seed))
                        .unwrap_or(foot.dist(seed));
                    (d <= radius).then_some((d, tr.id))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, id)) = best {
                let tg = &mut self.targets[i];
                tg.selected = Some(id);
                tg.seed = None;
                tg.hist.clear();
            }
        }
        let mid = Court::LENGTH / 2.0;
        let current = self.targets[i]
            .selected
            .and_then(|id| self.tracks.iter().find(|tr| tr.id == id));
        match current {
            Some(tr) => {
                self.targets[i].lost_since = None;
                // Decisions use where they were last *seen*: a coasting track's prediction drifts.
                if tr.last_seen < t {
                    return;
                }
                let (pos, seen, id) = (tr.kf.pos(), tr.seen_hist.clone(), tr.id);
                let tg = &mut self.targets[i];
                let here = pos.y < mid;
                match tg.home_near {
                    None => tg.home_near = Some(here),
                    Some(home) if home != here && (pos.y - mid).abs() > HOME_CLEAR_M => {
                        tg.away += 1;
                        if tg.away >= HOME_SWITCH_UPDATES {
                            tg.home_near = Some(here);
                            tg.away = 0;
                        }
                    }
                    Some(_) => tg.away = 0,
                }
                // Learn their colour slowly, and only from views that still look like them
                // (not while someone else overlaps the box).
                if tg.hist.len() != seen.len() {
                    tg.hist = seen.clone();
                } else if bhattacharyya(&tg.hist, &seen) < LEARN_MAX {
                    for (m, h) in tg.hist.iter_mut().zip(&seen) {
                        *m = 0.97 * *m + 0.03 * h;
                    }
                }
                // The id went to someone else (a partner crossing in front): if for a few
                // updates running this track wears another shirt and a track on the same side
                // wears theirs, take that one. If another picked person holds it, they swap,
                // but only when that person looks more like this track than their own.
                let me = tg.hist.clone();
                let own = bhattacharyya(&me, &seen);
                let better = (!me.is_empty() && !seen.is_empty() && own > SWAP_OWN_MIN)
                    .then(|| {
                        self.tracks
                            .iter()
                            .filter(|o| o.id != id && !o.seen_hist.is_empty() && o.last_seen >= t)
                            .filter(|o| (o.kf.pos().y < mid) == (pos.y < mid))
                            .filter(|o| {
                                match self.targets.iter().position(|g| g.selected == Some(o.id)) {
                                    None => true,
                                    Some(k) => {
                                        let theirs = &self.targets[k].hist;
                                        bhattacharyya(theirs, &seen)
                                            < bhattacharyya(theirs, &o.seen_hist)
                                    }
                                }
                            })
                            .map(|o| (bhattacharyya(&me, &o.seen_hist), o.id))
                            .filter(|(d, _)| *d < SWAP_OTHER_MAX && own - d > SWAP_MARGIN)
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                    })
                    .flatten();
                match better {
                    Some((_, other)) => {
                        self.targets[i].swap_votes += 1;
                        if self.targets[i].swap_votes >= SWAP_VOTES {
                            if let Some(k) =
                                self.targets.iter().position(|g| g.selected == Some(other))
                            {
                                self.targets[k].selected = Some(id);
                                self.targets[k].swap_votes = 0;
                            }
                            self.targets[i].selected = Some(other);
                            self.targets[i].swap_votes = 0;
                        }
                    }
                    None => self.targets[i].swap_votes = 0,
                }
                let sel = self.targets[i].selected;
                if let Some(tr) = sel.and_then(|id| self.tracks.iter().find(|tr| tr.id == id)) {
                    self.targets[i].last = Some((tr.kf.pos(), tr.hist.clone()));
                }
            }
            None => {
                // The track died: find them again. Right after the loss only a new track near
                // where they were; the longer they're gone, the further they may have moved, so
                // the search widens but then needs their shirt colour to match.
                let Some((last, hist)) = self.targets[i].last.clone() else {
                    return;
                };
                let since = *self.targets[i].lost_since.get_or_insert(t);
                let lost_for = t - since;
                let home = self.targets[i].home_near.unwrap_or(last.y < mid);
                let me = if self.targets[i].hist.is_empty() {
                    hist
                } else {
                    self.targets[i].hist.clone()
                };
                let radius = (self.cfg.handoff_radius_m + 2.0 * lost_for).min(Court::LENGTH);
                let pick = self
                    .tracks
                    .iter()
                    .filter(|tr| !held.contains(&tr.id))
                    .filter_map(|tr| {
                        let d = tr.kf.pos().dist(last);
                        let same_side = (tr.kf.pos().y < mid) == home;
                        let app = bhattacharyya(&me, &tr.hist);
                        let has_colour = !me.is_empty() && !tr.hist.is_empty();
                        let ok = if has_colour {
                            // Near and new: a looser colour check. Otherwise a clear match;
                            // across the net only after a long break (players change ends).
                            (tr.hits <= 3
                                && same_side
                                && d <= self.cfg.handoff_radius_m
                                && app < NEAR_MATCH_MAX)
                                || (d <= radius
                                    && app < FAR_MATCH_MAX
                                    && (same_side || lost_for >= SWITCH_ENDS_S))
                        } else {
                            tr.hits <= 3 && same_side && d <= self.cfg.handoff_radius_m
                        };
                        ok.then_some((d / radius + 3.0 * app, tr.id))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                // Colour can fail far away (a few dozen px of shirt). But when nobody else is
                // missing from that half, the one person on it inside the lines who isn't
                // someone else's can only be them.
                let pick = pick.map(|p| p.1).or_else(|| {
                    if lost_for < LONE_AFTER_S {
                        return None;
                    }
                    let lost_here = self
                        .targets
                        .iter()
                        .filter(|g| {
                            g.lost_since.is_some()
                                && g.home_near
                                    .or_else(|| g.last.as_ref().map(|(p, _)| p.y < mid))
                                    == Some(home)
                        })
                        .count();
                    let mut lone = self.tracks.iter().filter(|tr| {
                        !held.contains(&tr.id)
                            && tr.last_seen >= t
                            && Court::contains(tr.kf.pos(), LONE_MARGIN_M)
                            && (tr.kf.pos().y < mid) == home
                    });
                    match (lone.next(), lone.next()) {
                        (Some(tr), None) if lost_here == 1 => Some(tr.id),
                        _ => None,
                    }
                });
                if let Some(id) = pick {
                    self.targets[i].selected = Some(id);
                    self.targets[i].lost_since = None;
                }
            }
        }
    }
}

/// A track may cross the net line only when both ends are this close to it (m): feet near
/// the net can project to either side.
const NET_SLACK_M: f64 = 0.5;

/// Colour distances (Bhattacharyya, 0 = identical) for keeping hold of the user.
/// One person's own torso colour varies up to ~0.55 between frames (pose, lighting, the
/// racket arm crossing the torso); another shirt is usually 0.7+.
const MAX_MATCH_COLOUR: f64 = 0.65;
const LEARN_MAX: f64 = 0.35;
const SWAP_OWN_MIN: f64 = 0.45;
const SWAP_OTHER_MAX: f64 = 0.3;
const SWAP_MARGIN: f64 = 0.2;
/// Updates in a row (~0.1 s each) before an id swap is undone; one odd frame isn't enough.
const SWAP_VOTES: u32 = 3;
const NEAR_MATCH_MAX: f64 = 0.4;
const FAR_MATCH_MAX: f64 = 0.3;
/// Lost this long (s), the user may turn up across the net after changing ends.
const SWITCH_ENDS_S: f64 = 20.0;
/// Seen this far (m) past the net line counts as clearly on the other half, and this many
/// such sightings running (~3 s) moves a player's home half (changing ends).
const HOME_CLEAR_M: f64 = 1.0;
const HOME_SWITCH_UPDATES: u32 = 30;
/// Lost this long (s), a target takes the only unclaimed person inside the lines on its half.
const LONE_AFTER_S: f64 = 0.5;
/// How far over the lines (m) still counts as on court for that.
const LONE_MARGIN_M: f64 = 0.3;

/// Bhattacharyya distance in [0, 1] between L1-normalised histograms; 0 when either is missing.
fn bhattacharyya(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let bc: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((*x as f64) * (*y as f64)).sqrt())
        .sum();
    (1.0 - bc.min(1.0)).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::court::tests::camera;

    fn det(cam: &Homography, p: CourtPoint, hist: Vec<f32>) -> Detection {
        let foot = cam.unproject(p).unwrap();
        Detection {
            bbox: Rect {
                x: foot.x - 30.0,
                y: foot.y - 160.0,
                w: 60.0,
                h: 160.0,
            },
            foot,
            score: 0.9,
            hist,
        }
    }

    const RED: [f32; 4] = [0.7, 0.1, 0.1, 0.1];
    const BLUE: [f32; 4] = [0.1, 0.1, 0.1, 0.7];

    #[test]
    fn seeded_player_survives_a_doubles_crossing() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(1.5, 3.0)).unwrap());
        let mut my_id = None;
        for i in 0..60 {
            let t = i as f64 / 10.0;
            // Partners swap sides through the same spot at t = 3 s.
            let me = CourtPoint::new(1.5 + 0.05 * i as f64, 3.0);
            let partner = CourtPoint::new(4.5 - 0.05 * i as f64, 3.0);
            let umpire = CourtPoint::new(-3.0, 6.7);
            let states = tr.update(
                t,
                &[
                    det(&cam, partner, BLUE.to_vec()),
                    det(&cam, me, RED.to_vec()),
                    det(&cam, umpire, vec![]),
                ],
            );
            assert!(
                states.iter().all(|s| Court::contains(s.pos, 1.5)),
                "off-court track at {t}"
            );
            let pos = tr.selected_position(&states).expect("selected track lost");
            assert!(pos.dist(me) < 0.15, "t={t}: {pos:?} vs {me:?}");
            if let Some(id) = my_id {
                assert_eq!(tr.selected_id(), Some(id), "ID switched at t={t}");
            }
            my_id = tr.selected_id();
        }
    }

    #[test]
    fn a_far_opponent_whose_colour_reads_differently_is_found_again() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(3.0, 2.0)).unwrap());
        let opp = tr.add_target(cam.unproject(CourtPoint::new(3.0, 11.0)).unwrap());
        let me = |t: f64| det(&cam, CourtPoint::new(3.0, 2.0 + 0.1 * t), RED.to_vec());
        for i in 0..10 {
            let t = i as f64 / 10.0;
            tr.update(
                t,
                &[me(t), det(&cam, CourtPoint::new(3.0, 11.0), RED.to_vec())],
            );
        }
        // Gone for 3 s (behind the net post), back 3 m away in a shirt that reads blue now,
        // with someone on the next court beyond the far sideline.
        for i in 10..40 {
            let t = i as f64 / 10.0;
            tr.update(
                t,
                &[me(t), det(&cam, CourtPoint::new(8.5, 10.0), BLUE.to_vec())],
            );
        }
        let mut seen = false;
        for i in 40..60 {
            let t = i as f64 / 10.0;
            let states = tr.update(
                t,
                &[
                    me(t),
                    det(&cam, CourtPoint::new(1.0, 9.0), BLUE.to_vec()),
                    det(&cam, CourtPoint::new(8.5, 10.0), BLUE.to_vec()),
                ],
            );
            seen |= tr
                .target_state(opp, &states)
                .is_some_and(|s| s.pos.dist(CourtPoint::new(1.0, 9.0)) < 0.3);
        }
        assert!(seen, "opponent not found again");
    }

    #[test]
    fn a_hidden_player_running_at_the_net_is_not_carried_over_it() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(3.0, 3.0)).unwrap());
        // Running to the net at 6 m/s, then hidden for a second (behind the post).
        for i in 0..5 {
            let t = i as f64 / 10.0;
            tr.update(
                t,
                &[det(&cam, CourtPoint::new(3.0, 3.0 + 6.0 * t), RED.to_vec())],
            );
        }
        let opponent = CourtPoint::new(3.2, 8.6);
        for i in 5..15 {
            let t = i as f64 / 10.0;
            let states = tr.update(t, &[det(&cam, opponent, RED.to_vec())]);
            assert!(
                tr.selected_position(&states).is_none(),
                "t={t}: took the opponent"
            );
        }
        let back = CourtPoint::new(3.0, 5.2);
        let states = tr.update(
            1.5,
            &[
                det(&cam, back, RED.to_vec()),
                det(&cam, opponent, RED.to_vec()),
            ],
        );
        assert!(tr
            .selected_position(&states)
            .is_some_and(|p| p.dist(back) < 0.3));
    }

    #[test]
    fn coasts_through_missed_detections_and_keeps_id() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(3.0, 3.0)).unwrap());
        tr.update(0.0, &[det(&cam, CourtPoint::new(3.0, 3.0), vec![])]);
        let id = tr.selected_id().unwrap();
        for k in 1..=5 {
            let s = tr.update(k as f64 * 0.1, &[]);
            assert_eq!(tr.selected_position(&s), None);
        }
        let s = tr.update(
            0.6,
            &[
                det(&cam, CourtPoint::new(3.4, 3.0), vec![]),
                det(&cam, CourtPoint::new(3.0, 10.0), vec![]),
            ],
        );
        assert_eq!(tr.selected_id(), Some(id));
        assert!(
            tr.selected_position(&s)
                .unwrap()
                .dist(CourtPoint::new(3.4, 3.0))
                < 0.2
        );
    }

    #[test]
    fn never_hands_the_user_over_to_someone_across_the_net() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.0, 2.0)).unwrap());
        tr.update(0.0, &[det(&cam, CourtPoint::new(2.0, 2.0), vec![])]);
        // The user disappears; a newcomer shows up across the net.
        let mut last = vec![];
        for k in 1..=30 {
            last = tr.update(
                k as f64 * 0.1,
                &[det(&cam, CourtPoint::new(3.0, 10.0), vec![])],
            );
        }
        assert!(tr.selected_position(&last).is_none());
    }

    #[test]
    fn reacquires_after_long_occlusion() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.0, 2.0)).unwrap());
        tr.update(
            0.0,
            &[
                det(&cam, CourtPoint::new(2.0, 2.0), RED.to_vec()),
                det(&cam, CourtPoint::new(4.0, 11.0), BLUE.to_vec()),
            ],
        );
        for k in 1..=30 {
            tr.update(
                k as f64 * 0.1,
                &[det(&cam, CourtPoint::new(4.0, 11.0), BLUE.to_vec())],
            );
        }
        let s = tr.update(
            3.1,
            &[
                det(&cam, CourtPoint::new(4.0, 11.0), BLUE.to_vec()),
                det(&cam, CourtPoint::new(2.5, 2.5), RED.to_vec()),
            ],
        );
        let s = if tr.selected_position(&s).is_none() {
            tr.update(
                3.2,
                &[
                    det(&cam, CourtPoint::new(4.0, 11.0), BLUE.to_vec()),
                    det(&cam, CourtPoint::new(2.5, 2.5), RED.to_vec()),
                ],
            )
        } else {
            s
        };
        assert!(
            tr.selected_position(&s)
                .unwrap()
                .dist(CourtPoint::new(2.5, 2.5))
                < 0.2
        );
    }

    #[test]
    fn low_score_detections_extend_but_do_not_create_tracks() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        let mut weak = det(&cam, CourtPoint::new(3.0, 3.0), vec![]);
        weak.score = 0.3;
        assert!(tr.update(0.0, std::slice::from_ref(&weak)).is_empty());
        tr.update(0.1, &[det(&cam, CourtPoint::new(3.0, 3.0), vec![])]);
        let s = tr.update(0.2, &[weak]);
        assert!(s.len() == 1 && s[0].observed);
    }

    #[test]
    fn refinds_the_user_by_shirt_colour_after_a_long_loss() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.0, 2.0)).unwrap());
        for k in 0..10 {
            tr.update(
                k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(2.0, 2.0), RED.to_vec()),
                    det(&cam, CourtPoint::new(4.5, 4.0), BLUE.to_vec()),
                ],
            );
        }
        // We vanish for 8 s (behind the partner, out of frame), then come back 4 m away while
        // the partner stays put. The first frames start a track; it is no longer "new" by the
        // time it is far from where we were lost, so only colour can bring it back.
        let mut t = 1.0;
        while t < 9.0 {
            tr.update(t, &[det(&cam, CourtPoint::new(4.5, 4.0), BLUE.to_vec())]);
            t += 0.1;
        }
        let mut s = vec![];
        for k in 0..10 {
            s = tr.update(
                t + k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(4.5, 4.0), BLUE.to_vec()),
                    det(&cam, CourtPoint::new(1.0, 5.5), RED.to_vec()),
                ],
            );
        }
        let me = tr.selected_position(&s).expect("user found again");
        assert!(me.dist(CourtPoint::new(1.0, 5.5)) < 0.3);
    }

    #[test]
    fn takes_the_user_back_after_the_id_jumps_to_the_partner() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.0, 3.0)).unwrap());
        for k in 0..20 {
            tr.update(
                k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(2.0, 3.0), RED.to_vec()),
                    det(&cam, CourtPoint::new(4.0, 3.0), BLUE.to_vec()),
                ],
            );
        }
        // They swap places in one step (a crossing the detector missed): position says the
        // user is now in blue, colour says otherwise.
        let mut s = vec![];
        for k in 20..30 {
            s = tr.update(
                k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(2.2, 3.0), BLUE.to_vec()),
                    det(&cam, CourtPoint::new(3.8, 3.0), RED.to_vec()),
                ],
            );
        }
        let me = tr.selected_position(&s).expect("user tracked");
        assert!(
            me.dist(CourtPoint::new(3.8, 3.0)) < 0.3,
            "still on the partner at {me:?}"
        );
    }

    #[test]
    fn a_coasting_user_track_does_not_jump_across_the_net() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.5, 1.0)).unwrap());
        for k in 0..10 {
            tr.update(
                k as f64 * 0.1,
                &[det(&cam, CourtPoint::new(2.5, 1.0), RED.to_vec())],
            );
        }
        // We step off the court behind the baseline (no detection) while someone in a similar
        // shirt stands across the net, within the gate a 1.5 s coast would otherwise allow.
        let mut s = vec![];
        for k in 10..25 {
            s = tr.update(
                k as f64 * 0.1,
                &[det(&cam, CourtPoint::new(2.8, 8.5), RED.to_vec())],
            );
        }
        assert!(
            tr.selected_position(&s).is_none(),
            "picked the player across the net"
        );
    }

    #[test]
    fn picked_partner_and_user_keep_their_own_tracks_through_a_swap() {
        let cam = camera();
        let mut tr = Tracker::new(cam.clone(), 1280.0, TrackerConfig::default());
        tr.seed(cam.unproject(CourtPoint::new(2.0, 3.0)).unwrap());
        let partner = tr.add_target(cam.unproject(CourtPoint::new(4.0, 3.0)).unwrap());
        for k in 0..20 {
            tr.update(
                k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(2.0, 3.0), RED.to_vec()),
                    det(&cam, CourtPoint::new(4.0, 3.0), BLUE.to_vec()),
                ],
            );
        }
        // They swap places in one step: both ids land on the wrong person by position.
        let mut s = vec![];
        for k in 20..30 {
            s = tr.update(
                k as f64 * 0.1,
                &[
                    det(&cam, CourtPoint::new(2.2, 3.0), BLUE.to_vec()),
                    det(&cam, CourtPoint::new(3.8, 3.0), RED.to_vec()),
                ],
            );
        }
        let me = tr.target_state(0, &s).expect("user tracked").pos;
        let them = tr.target_state(partner, &s).expect("partner tracked").pos;
        assert!(me.dist(CourtPoint::new(3.8, 3.0)) < 0.3, "user at {me:?}");
        assert!(
            them.dist(CourtPoint::new(2.2, 3.0)) < 0.3,
            "partner at {them:?}"
        );
    }
}
