//! Everyone on our court as stable player slots, grouped by side of the net.
//!
//! The tracker's ids change when someone is lost for a while (occlusion, a passer-by in
//! front of the camera). Slots are the layer above: a slot belongs to one side of the net
//! (players never cross it) and is handed to a new track on that side when its old track
//! dies, so per-player stats survive id changes. Slot 0 is always the user (the tapped
//! track). Short visitors — someone fetching a shuttle from the next court — get a slot
//! too, but are dropped afterwards because they are rarely present (`presence`).

use crate::court::{Court, CourtPoint};
use crate::metrics::TimelinePoint;
use crate::tracker::{Rect, TrackState};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    /// The camera's half (court y < 6.7 m).
    Near,
    Far,
}

impl Side {
    pub fn of(p: CourtPoint) -> Self {
        if p.y < Court::LENGTH / 2.0 {
            Side::Near
        } else {
            Side::Far
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RosterConfig {
    /// How far outside the doubles lines someone still counts as playing on our court (m).
    /// Narrow across (neighbouring courts are close), wider behind the baselines.
    pub margin_side_m: f64,
    pub margin_end_m: f64,
    /// Players per side: 2 covers doubles; singles simply leaves the second slot empty.
    pub per_side: usize,
    /// Frames a new track must be seen on court before it gets a slot (~0.5 s at 10 fps).
    pub min_frames: u32,
    /// A slot whose track has not been seen for this long can be handed to a new track (s).
    pub release_s: f64,
    /// A slot's track counts as having crossed the net once this far past it (m).
    pub net_slack_m: f64,
}

impl Default for RosterConfig {
    fn default() -> Self {
        Self {
            margin_side_m: 0.8,
            margin_end_m: 1.5,
            per_side: 2,
            min_frames: 5,
            release_s: 1.0,
            net_slack_m: 0.7,
        }
    }
}

/// One player seen in this frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlotObs {
    pub slot: u32,
    pub side: Side,
    pub pos: CourtPoint,
    pub bbox: Rect,
}

#[derive(Clone, Debug)]
struct Slot {
    side: Side,
    track: Option<u32>,
    last: CourtPoint,
    last_t: f64,
    seen: u32,
}

#[derive(Clone, Debug)]
pub struct Roster {
    cfg: RosterConfig,
    /// Index = slot id. Slot 0 is the user once known (a placeholder until then).
    slots: Vec<Slot>,
    pending: Vec<(u32, u32)>,
    frames: u32,
}

impl Roster {
    pub fn new(cfg: RosterConfig) -> Self {
        Self {
            cfg,
            slots: vec![],
            pending: vec![],
            frames: 0,
        }
    }

    fn on_court(&self, p: CourtPoint) -> bool {
        let (sx, ey) = (self.cfg.margin_side_m, self.cfg.margin_end_m);
        p.x >= -sx && p.x <= Court::WIDTH + sx && p.y >= -ey && p.y <= Court::LENGTH + ey
    }

    /// Feed one frame's tracker output; `me` is the tracker's selected (user) track.
    pub fn update(&mut self, t: f64, states: &[TrackState], me: Option<u32>) -> Vec<SlotObs> {
        self.frames += 1;
        let mut out = vec![];

        // Slot 0 follows the user's track wherever the tracker says it is.
        let me_state = me.and_then(|id| states.iter().find(|s| s.id == id && s.observed));
        if self.slots.is_empty() {
            match me_state {
                Some(s) => self.slots.push(Slot {
                    side: Side::of(s.pos),
                    track: Some(s.id),
                    last: s.pos,
                    last_t: t,
                    seen: 0,
                }),
                // Nothing to anchor on yet; others wait until the user is known.
                None => return out,
            }
        }
        if let Some(id) = me {
            for s in self.slots.iter_mut().skip(1) {
                if s.track == Some(id) {
                    s.track = None;
                }
            }
            self.slots[0].track = Some(id);
        }
        if let Some(s) = me_state {
            out.push(self.observe(0, t, s));
        }

        let present: Vec<u32> = states.iter().map(|s| s.id).collect();
        let mut seen_now = vec![];
        for s in states.iter().filter(|s| s.observed && Some(s.id) != me) {
            if !self.on_court(s.pos) {
                continue;
            }
            seen_now.push(s.id);
            if let Some(i) = self.slots.iter().position(|sl| sl.track == Some(s.id)) {
                if self.crossed(self.slots[i].side, s.pos) {
                    // The tracker switched this id onto someone across the net: that is not
                    // this slot's player any more. The track starts over as a newcomer.
                    self.slots[i].track = None;
                    self.pending.retain(|(id, _)| *id != s.id);
                } else {
                    out.push(self.observe(i, t, s));
                    continue;
                }
            }
            let count = match self.pending.iter_mut().find(|(id, _)| *id == s.id) {
                Some((_, n)) => {
                    *n += 1;
                    *n
                }
                None => {
                    self.pending.push((s.id, 1));
                    1
                }
            };
            if count < self.cfg.min_frames {
                continue;
            }
            if let Some(i) = self.free_slot(s.pos, t, &present) {
                self.slots[i].track = Some(s.id);
                out.push(self.observe(i, t, s));
            }
        }
        self.pending.retain(|(id, _)| seen_now.contains(id));
        out
    }

    /// Clearly on the other side of the net from `side` (the net zone itself is ambiguous).
    fn crossed(&self, side: Side, p: CourtPoint) -> bool {
        let mid = Court::LENGTH / 2.0;
        match side {
            Side::Near => p.y > mid + self.cfg.net_slack_m,
            Side::Far => p.y < mid - self.cfg.net_slack_m,
        }
    }

    /// A slot on `pos`'s side that can take a new track: an idle slot (nearest last
    /// position first), else a new slot while the side has room.
    fn free_slot(&mut self, pos: CourtPoint, t: f64, present: &[u32]) -> Option<usize> {
        let side = Side::of(pos);
        let idle = self
            .slots
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, s)| s.side == side)
            .filter(|(_, s)| match s.track {
                None => true,
                Some(id) => !present.contains(&id) || t - s.last_t > self.cfg.release_s,
            })
            .min_by(|a, b| a.1.last.dist(pos).total_cmp(&b.1.last.dist(pos)))
            .map(|(i, _)| i);
        if idle.is_some() {
            return idle;
        }
        let on_side = self.slots.iter().filter(|s| s.side == side).count();
        (on_side < self.cfg.per_side).then(|| {
            self.slots.push(Slot {
                side,
                track: None,
                last: pos,
                last_t: t,
                seen: 0,
            });
            self.slots.len() - 1
        })
    }

    fn observe(&mut self, i: usize, t: f64, s: &TrackState) -> SlotObs {
        let sl = &mut self.slots[i];
        sl.last = s.pos;
        sl.last_t = t;
        sl.seen += 1;
        SlotObs {
            slot: i as u32,
            side: sl.side,
            pos: s.pos,
            bbox: s.bbox,
        }
    }

    /// Share of frames each slot was seen in, by slot id.
    pub fn presence(&self) -> Vec<f64> {
        let n = f64::from(self.frames.max(1));
        self.slots.iter().map(|s| f64::from(s.seen) / n).collect()
    }

    pub fn sides(&self) -> Vec<Side> {
        self.slots.iter().map(|s| s.side).collect()
    }
}

/// How a doubles pair stood while the shuttle was in play.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PairShape {
    /// Seconds where both players were seen during play.
    pub seen_s: f64,
    /// Share of that time in attack (one behind the other) vs defence (side by side).
    pub front_back_share: f64,
    pub side_by_side_share: f64,
    /// Average distance between the two (m).
    pub mean_gap_m: f64,
    /// Share of front-back time with player `a` at the front (nearer the net).
    pub a_front_share: f64,
}

/// Formation of a pair from their timelines (same frames, same order), counting only
/// samples inside `active` windows (rallies). An empty `active` counts everything.
pub fn pair_shape(a: &[TimelinePoint], b: &[TimelinePoint], active: &[(f64, f64)]) -> PairShape {
    let n = a.len().min(b.len());
    let (mut seen, mut fb, mut sbs, mut gap, mut a_front) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let t = a[i].t;
        if !active.is_empty() && !active.iter().any(|(s, e)| t >= *s && t < *e) {
            continue;
        }
        let (Some(p), Some(q)) = (a[i].pos, b[i].pos) else {
            continue;
        };
        let dt = if i + 1 < n {
            (a[i + 1].t - t).clamp(0.0, 0.5)
        } else {
            0.0
        };
        seen += dt;
        gap += p.dist(q) * dt;
        let (dx, dy) = ((p.x - q.x).abs(), (p.y - q.y).abs());
        if dy > dx {
            fb += dt;
            // Nearer the net = closer to the middle line in y.
            let mid = Court::LENGTH / 2.0;
            if (p.y - mid).abs() < (q.y - mid).abs() {
                a_front += dt;
            }
        } else {
            sbs += dt;
        }
    }
    if seen <= 0.0 {
        return PairShape::default();
    }
    PairShape {
        seen_s: seen,
        front_back_share: fb / seen,
        side_by_side_share: sbs / seen,
        mean_gap_m: gap / seen,
        a_front_share: if fb > 0.0 { a_front / fb } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(id: u32, x: f64, y: f64) -> TrackState {
        TrackState {
            id,
            pos: CourtPoint::new(x, y),
            bbox: Rect {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 30.0,
            },
            observed: true,
        }
    }

    fn run(
        roster: &mut Roster,
        frames: std::ops::Range<u32>,
        f: impl Fn(f64) -> (Vec<TrackState>, Option<u32>),
    ) -> Vec<Vec<SlotObs>> {
        frames
            .map(|i| {
                let t = f64::from(i) / 10.0;
                let (s, me) = f(t);
                roster.update(t, &s, me)
            })
            .collect()
    }

    #[test]
    fn doubles_gets_four_slots_by_side_and_ignores_the_next_court() {
        let mut r = Roster::new(RosterConfig::default());
        let out = run(&mut r, 0..50, |_| {
            (
                vec![
                    st(1, 2.0, 2.0),
                    st(2, 4.5, 4.0),
                    st(3, 1.5, 10.0),
                    st(4, 4.0, 11.5),
                    st(5, 9.0, 3.0), // next court over
                ],
                Some(1),
            )
        });
        let last = out.last().unwrap();
        assert_eq!(last.len(), 4);
        assert_eq!(last[0].slot, 0);
        assert_eq!(
            r.sides(),
            vec![Side::Near, Side::Near, Side::Far, Side::Far]
        );
        assert!(r.presence()[0] > 0.95 && r.presence()[3] > 0.85);
    }

    #[test]
    fn a_new_track_for_the_same_player_keeps_the_slot() {
        let mut r = Roster::new(RosterConfig::default());
        // Opponent is track 7, then lost behind a passer-by and comes back as track 9.
        run(&mut r, 0..30, |_| {
            (vec![st(1, 3.0, 2.0), st(7, 3.0, 10.0)], Some(1))
        });
        run(&mut r, 30..45, |_| (vec![st(1, 3.0, 2.0)], Some(1)));
        let out = run(&mut r, 45..60, |_| {
            (vec![st(1, 3.0, 2.0), st(9, 3.2, 10.3)], Some(1))
        });
        assert_eq!(out.last().unwrap()[1].slot, 1);
        assert_eq!(
            r.sides().len(),
            2,
            "no extra slot for the returning opponent"
        );
    }

    #[test]
    fn an_id_that_jumps_across_the_net_leaves_its_slot() {
        let mut r = Roster::new(RosterConfig::default());
        // Track 7 is the far opponent; at 3 s the tracker hands id 7 to the user's partner.
        let out = run(&mut r, 0..60, |t| {
            let opp = if t < 3.0 {
                st(7, 3.0, 10.0)
            } else {
                st(7, 2.0, 3.0)
            };
            (vec![st(1, 4.0, 2.0), opp], Some(1))
        });
        let near_slots: Vec<u32> = out
            .last()
            .unwrap()
            .iter()
            .filter(|o| o.side == Side::Near)
            .map(|o| o.slot)
            .collect();
        assert_eq!(
            out.last()
                .unwrap()
                .iter()
                .filter(|o| o.side == Side::Far)
                .count(),
            0
        );
        assert_eq!(
            near_slots.len(),
            2,
            "partner gets a near slot of its own: {:?}",
            out.last()
        );
    }

    #[test]
    fn short_visitors_are_not_players() {
        let mut r = Roster::new(RosterConfig::default());
        run(&mut r, 0..100, |t| {
            let mut s = vec![st(1, 3.0, 2.0), st(2, 3.0, 10.0)];
            if (2.0..2.3).contains(&t) {
                s.push(st(3, 5.0, 3.0)); // 3 frames: below min_frames
            }
            if (5.0..6.0).contains(&t) {
                s.push(st(4, 5.5, 4.0)); // a second: gets a slot but low presence
            }
            (s, Some(1))
        });
        let p = r.presence();
        assert_eq!(p.len(), 3);
        assert!(p[2] < 0.1, "{p:?}");
    }

    fn tl(points: &[(f64, f64)]) -> Vec<TimelinePoint> {
        points
            .iter()
            .enumerate()
            .map(|(i, (x, y))| TimelinePoint {
                t: i as f64 * 0.1,
                pos: Some(CourtPoint::new(*x, *y)),
                distance_m: 0.0,
                speed_mps: 0.0,
            })
            .collect()
    }

    #[test]
    fn pair_shape_tells_attack_from_defence() {
        // 10 samples front-back (a at the net), then 10 side by side, 2 m apart.
        let mut a = vec![(3.0, 5.0); 10];
        a.extend(vec![(2.0, 3.0); 10]);
        let mut b = vec![(3.0, 3.0); 10];
        b.extend(vec![(4.0, 3.0); 10]);
        let s = pair_shape(&tl(&a), &tl(&b), &[]);
        assert!((s.front_back_share - 0.5).abs() < 0.06, "{s:?}");
        assert!((s.mean_gap_m - 2.0).abs() < 1e-9);
        assert!((s.a_front_share - 1.0).abs() < 1e-9);
        let only_first = pair_shape(&tl(&a), &tl(&b), &[(0.0, 0.95)]);
        assert!((only_first.front_back_share - 1.0).abs() < 1e-9);
    }
}
