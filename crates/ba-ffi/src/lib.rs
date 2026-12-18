//! UniFFI surface of ba-core for the iOS and Android apps.
//!
//! Kept deliberately small: a calibration object (homography), a tracker object, and a
//! session accumulator that returns `SessionStats` as JSON (docs/schema/session_stats.json),
//! so the apps decode one schema instead of mirroring every Rust type.

use std::sync::{Arc, Mutex};

use ba_core::{court, lines, metrics, players, rally, shuttle, tracker};

uniffi::setup_scaffolding!();

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum CoreError {
    #[error("court corners do not form a valid court: {reason}")]
    BadCalibration { reason: String },
}

/// Image point, oriented-frame pixels (top-left origin).
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

/// Court point in metres.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct CourtPos {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct BoxRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Clone, Debug, uniffi::Record)]
pub struct PersonDetection {
    pub bbox: BoxRect,
    pub foot: Point2,
    pub score: f64,
    /// L1-normalised torso colour histogram; empty if unavailable.
    pub hist: Vec<f32>,
}

/// The user's player in one frame: court position and image box (for the replay overlay).
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct TrackedPlayer {
    pub pos: CourtPos,
    pub bbox: BoxRect,
}

/// One replay sample; same order and count as the samples added to `SessionAccumulator`.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct ReplaySample {
    pub t: f64,
    /// Smoothed court position, when the player was seen.
    pub pos: Option<CourtPos>,
    /// Distance covered so far, metres.
    pub distance_m: f64,
    /// Current speed, m/s (0 while standing).
    pub speed_mps: f64,
}

impl From<Point2> for court::Px {
    fn from(p: Point2) -> Self {
        court::Px::new(p.x, p.y)
    }
}

impl From<court::CourtPoint> for CourtPos {
    fn from(p: court::CourtPoint) -> Self {
        CourtPos { x: p.x, y: p.y }
    }
}

#[uniffi::export]
pub fn core_version() -> String {
    ba_core::CORE_VERSION.to_string()
}

/// All 30 line intersections usable as calibration points (court metres).
#[uniffi::export]
pub fn court_intersections() -> Vec<CourtPos> {
    court::Court::intersections()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// How far (px, RMS) the marked points are from the best real camera looking at a flat
/// court; None when no camera fits at all. A few px is normal; much more means a point sits
/// on the wrong intersection or was dropped at the frame edge for a corner out of view.
#[uniffi::export]
pub fn camera_fit_rms_px(
    image: Vec<Point2>,
    court: Vec<CourtPos>,
    width: f64,
    height: f64,
) -> Option<f64> {
    let img: Vec<court::Px> = image.into_iter().map(Into::into).collect();
    let crt: Vec<court::CourtPoint> = court
        .iter()
        .map(|c| court::CourtPoint::new(c.x, c.y))
        .collect();
    shuttle::Camera::fit(&img, &crt, width, height).map(|c| c.rms_px)
}

/// The painted court lines found in a frame, to check and sharpen the user's court points.
#[derive(uniffi::Object)]
pub struct CourtLines {
    map: lines::LineMap,
    /// Frame px per map px: frames bigger than 1080p are shrunk first (see `shrink`).
    scale: f64,
}

/// The line finder is tuned for 1080p (line widths, gaps and blur in px): a 4K frame is
/// averaged down by a whole factor until its long side is at most 1920 px. Returns the
/// shrunk pixels, their size and the factor.
fn shrink(
    px: &[u8],
    channels: usize,
    width: usize,
    height: usize,
) -> (Vec<u8>, usize, usize, usize) {
    let k = width.max(height).div_ceil(1920).max(1);
    if k == 1 || px.len() < width * height * channels {
        return (px.to_vec(), width, height, 1);
    }
    let (w, h) = (width / k, height / k);
    let mut out = vec![0u8; w * h * channels];
    let n = (k * k) as u32;
    for y in 0..h {
        for x in 0..w {
            for c in 0..channels {
                let mut sum = 0u32;
                for dy in 0..k {
                    let row = (y * k + dy) * width;
                    for dx in 0..k {
                        sum += px[(row + x * k + dx) * channels + c] as u32;
                    }
                }
                out[(y * w + x) * channels + c] = (sum / n) as u8;
            }
        }
    }
    (out, w, h, k)
}

/// A court found in a frame on its own.
#[derive(Clone, Debug, uniffi::Record)]
pub struct DetectedCourt {
    pub image: Vec<Point2>,
    pub court: Vec<CourtPos>,
    /// Share (0–1) of the court lines in view that sit on painted ones.
    pub matched: f64,
}

/// Court points moved onto the painted lines, and how well the lines matched before and after (0–1).
#[derive(Clone, Debug, uniffi::Record)]
pub struct RefinedCourt {
    pub image: Vec<Point2>,
    pub match_before: f64,
    pub match_after: f64,
}

#[uniffi::export]
impl CourtLines {
    /// `luma`: width × height grey levels, tightly packed, display orientation.
    #[uniffi::constructor]
    pub fn new(luma: Vec<u8>, width: u32, height: u32) -> Result<Arc<Self>, CoreError> {
        let (px, w, h, k) = shrink(&luma, 1, width as usize, height as usize);
        lines::LineMap::new(&px, w, h)
            .map(|map| {
                Arc::new(Self {
                    map,
                    scale: k as f64,
                })
            })
            .ok_or_else(|| CoreError::BadCalibration {
                reason: "frame too small".into(),
            })
    }

    /// `rgba`: width × height × 4 bytes (RGBA/RGBX), tightly packed, display orientation.
    /// Knows the floor's colour, so only lines painted on the floor count (not walls, roof
    /// trusses or lights): use this when the colour frame is at hand.
    #[uniffi::constructor]
    pub fn from_rgba(rgba: Vec<u8>, width: u32, height: u32) -> Result<Arc<Self>, CoreError> {
        let (px, w, h, k) = shrink(&rgba, 4, width as usize, height as usize);
        lines::LineMap::from_rgba(&px, w, h)
            .map(|map| {
                Arc::new(Self {
                    map,
                    scale: k as f64,
                })
            })
            .ok_or_else(|| CoreError::BadCalibration {
                reason: "frame too small or no floor colour".into(),
            })
    }

    /// Share (0–1) of the court lines in view that sit on a painted line; None without a fit.
    pub fn match_ratio(&self, image: Vec<Point2>, court: Vec<CourtPos>) -> Option<f64> {
        let img = self.to_map(image);
        let crt: Vec<court::CourtPoint> = court
            .iter()
            .map(|c| court::CourtPoint::new(c.x, c.y))
            .collect();
        lines::match_ratio(&self.map, &img, &crt, 3.0)
    }

    /// The court found in the frame without help (the biggest one whose lines sit on the
    /// paint): court points with their place in the picture; None when nothing convincing.
    pub fn detect_court(&self) -> Option<DetectedCourt> {
        lines::detect_court(&self.map).map(|d| DetectedCourt {
            image: d.image.into_iter().map(|p| self.to_frame(p)).collect(),
            court: d
                .court
                .iter()
                .map(|c| CourtPos { x: c.x, y: c.y })
                .collect(),
            matched: d.matched,
        })
    }

    /// Where two painted lines cross nearest `point` within `radius` px (a corner, T or +),
    /// to place a court point from a rough finger tap; None when there's no clear crossing.
    pub fn snap_crossing(&self, point: Point2, radius: f64) -> Option<Point2> {
        let p = self.to_map_px(point);
        self.map
            .snap_crossing(p, radius / self.scale)
            .map(|p| self.to_frame(p))
    }

    /// The same court points nudged so the court's lines sit on the painted ones; None when
    /// that doesn't improve the match (points too far off, or already right).
    pub fn refine(&self, image: Vec<Point2>, court: Vec<CourtPos>) -> Option<RefinedCourt> {
        let img = self.to_map(image);
        let crt: Vec<court::CourtPoint> = court
            .iter()
            .map(|c| court::CourtPoint::new(c.x, c.y))
            .collect();
        lines::refine(&self.map, &img, &crt).map(|r| RefinedCourt {
            image: r.image.into_iter().map(|p| self.to_frame(p)).collect(),
            match_before: r.match_before,
            match_after: r.match_after,
        })
    }
}

impl CourtLines {
    /// A map px covers `scale` × `scale` frame px; px coordinates are pixel centres.
    fn offset(&self) -> f64 {
        (self.scale - 1.0) / 2.0
    }

    fn to_map_px(&self, p: Point2) -> court::Px {
        let c = self.offset();
        court::Px::new((p.x - c) / self.scale, (p.y - c) / self.scale)
    }

    fn to_map(&self, image: Vec<Point2>) -> Vec<court::Px> {
        image.into_iter().map(|p| self.to_map_px(p)).collect()
    }

    fn to_frame(&self, p: court::Px) -> Point2 {
        let c = self.offset();
        Point2 {
            x: p.x * self.scale + c,
            y: p.y * self.scale + c,
        }
    }
}

/// The court in an RGBA frame (width × height × 4, display orientation), found on its own as
/// the app's court search does: black bars around the picture left out, a court whose net
/// would stand where the picture shows none thrown out. `wide` is the second, wider look for
/// a video where the first found nothing on any frame (filmed from just behind the court,
/// near corners out of view). None when nothing convincing.
#[uniffi::export]
pub fn find_court(rgba: Vec<u8>, width: u32, height: u32, wide: bool) -> Option<DetectedCourt> {
    let (px, w, h, k) = shrink(&rgba, 4, width as usize, height as usize);
    let d = lines::find_court(&px, 4, w, h, wide)?;
    let k = k as f64;
    let c = (k - 1.0) / 2.0;
    Some(DetectedCourt {
        image: d
            .image
            .into_iter()
            .map(|p| Point2 {
                x: p.x * k + c,
                y: p.y * k + c,
            })
            .collect(),
        court: d
            .court
            .iter()
            .map(|c| CourtPos { x: c.x, y: c.y })
            .collect(),
        matched: d.matched,
    })
}

/// Black bars along two opposite sides of an RGBA frame (a landscape video posted in a
/// portrait frame): the rectangle holding the picture as x, y, width, height; the whole frame
/// when there are none.
#[uniffi::export]
pub fn picture_rect(rgba: Vec<u8>, width: u32, height: u32) -> Vec<u32> {
    let (w, h) = (width as usize, height as usize);
    if rgba.len() < w * h * 4 {
        return vec![0, 0, width, height];
    }
    let luma: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| ((77 * u32::from(c[0]) + 150 * u32::from(c[1]) + 29 * u32::from(c[2])) >> 8) as u8)
        .collect();
    let (x, y, rw, rh) = lines::content_rect(&luma, w, h);
    vec![x as u32, y as u32, rw as u32, rh as u32]
}

/// The court most frames agree on: which one, and how many frames found it.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct AgreedCourt {
    pub index: u32,
    pub agreeing: u32,
}

/// Of courts found in several frames of one video, the one most agree on (see
/// `lines::agreed_court`); None for an empty list.
#[uniffi::export]
pub fn agreed_court(found: Vec<DetectedCourt>, width: u32, height: u32) -> Option<AgreedCourt> {
    let found: Vec<lines::Detected> = found
        .into_iter()
        .map(|d| lines::Detected {
            image: d.image.into_iter().map(Into::into).collect(),
            court: d
                .court
                .iter()
                .map(|c| court::CourtPoint::new(c.x, c.y))
                .collect(),
            matched: d.matched,
        })
        .collect();
    lines::agreed_court(&found, width as usize, height as usize).map(|(i, n)| AgreedCourt {
        index: i as u32,
        agreeing: n as u32,
    })
}

/// Court calibration: image <-> court homography.
#[derive(uniffi::Object)]
pub struct CourtCalibration {
    h: court::Homography,
    /// A court point known to be in view; decides which side of the camera is "in front".
    reference: court::CourtPoint,
    inliers: Vec<bool>,
}

#[uniffi::export]
impl CourtCalibration {
    /// Four outer corners in order near-left, near-right, far-right, far-left.
    #[uniffi::constructor]
    pub fn from_corners(corners: Vec<Point2>) -> Result<Arc<Self>, CoreError> {
        if corners.len() != 4 {
            return Err(CoreError::BadCalibration {
                reason: format!("need 4 corners, got {}", corners.len()),
            });
        }
        let court: Vec<CourtPos> = court::Court::CORNERS
            .iter()
            .map(|c| CourtPos::from(*c))
            .collect();
        Self::from_keypoints(corners, court)
    }

    /// Any >= 4 image points paired with the court intersections they sit on. With more than
    /// four, RANSAC drops points placed on the wrong intersection (see `inlier_mask`).
    #[uniffi::constructor]
    pub fn from_keypoints(
        image: Vec<Point2>,
        court: Vec<CourtPos>,
    ) -> Result<Arc<Self>, CoreError> {
        if image.len() != court.len() || image.len() < 4 {
            return Err(CoreError::BadCalibration {
                reason: format!(
                    "need at least 4 matched points, got {}",
                    image.len().min(court.len())
                ),
            });
        }
        let src: Vec<court::Px> = image.into_iter().map(Into::into).collect();
        let dst: Vec<court::CourtPoint> = court
            .iter()
            .map(|c| court::CourtPoint::new(c.x, c.y))
            .collect();
        let (h, inliers) =
            court::Homography::estimate_ransac(&src, &dst, court::RansacConfig::default()).ok_or(
                CoreError::BadCalibration {
                    reason: "points are degenerate (e.g. all on one line)".into(),
                },
            )?;
        let n = inliers.iter().filter(|b| **b).count() as f64;
        let reference = dst
            .iter()
            .zip(&inliers)
            .filter(|(_, k)| **k)
            .fold(court::CourtPoint::new(0.0, 0.0), |a, (p, _)| {
                court::CourtPoint::new(a.x + p.x / n, a.y + p.y / n)
            });
        Ok(Arc::new(Self {
            h,
            reference,
            inliers,
        }))
    }

    /// Which of the points given to `from_keypoints` agree with the fit.
    pub fn inlier_mask(&self) -> Vec<bool> {
        self.inliers.clone()
    }

    pub fn project(&self, p: Point2) -> Option<CourtPos> {
        self.h.project(p.into()).map(Into::into)
    }

    /// Court -> image px; None for points behind the camera (they would draw garbage).
    pub fn unproject(&self, c: CourtPos) -> Option<Point2> {
        let c = court::CourtPoint::new(c.x, c.y);
        if !self.h.in_front(c, self.reference) {
            return None;
        }
        self.h.unproject(c).map(|p| Point2 { x: p.x, y: p.y })
    }

    pub fn metres_per_px(&self, p: Point2) -> Option<f64> {
        self.h.metres_per_px(p.into())
    }
}

/// Multi-player tracker seeded with the user's tap. Thread-safe; call `update` in frame order.
#[derive(uniffi::Object)]
pub struct PlayerTracker {
    inner: Mutex<TrackerState>,
}

struct TrackerState {
    tracker: tracker::Tracker,
    roster: players::Roster,
    last: Vec<players::SlotObs>,
    /// Every live track after the last `update`.
    states: Vec<tracker::TrackState>,
}

/// One player on our court in the last frame. Slot 0 is the user; slots keep their
/// player across tracker id changes and never change side.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct CourtPlayer {
    pub slot: u32,
    /// On the camera's side of the net.
    pub near: bool,
    pub pos: CourtPos,
    pub bbox: BoxRect,
}

/// How a doubles pair stood during rallies.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct PairShape {
    pub seen_s: f64,
    pub front_back_share: f64,
    pub side_by_side_share: f64,
    pub mean_gap_m: f64,
    /// Share of front-back time with the first player at the front.
    pub a_front_share: f64,
}

#[uniffi::export]
impl PlayerTracker {
    #[uniffi::constructor]
    pub fn new(
        calibration: Arc<CourtCalibration>,
        frame_width: f64,
        seed_foot: Point2,
    ) -> Arc<Self> {
        let mut t = tracker::Tracker::new(
            calibration.h.clone(),
            frame_width,
            tracker::TrackerConfig::default(),
        );
        t.seed(seed_foot.into());
        Arc::new(Self {
            inner: Mutex::new(TrackerState {
                tracker: t,
                roster: players::Roster::new(players::RosterConfig::default()),
                last: vec![],
                states: vec![],
            }),
        })
    }

    /// Another person picked before analysis (partner, opponent), tapped at `foot` on the
    /// first frame. Returns the index to read them back with `target`.
    pub fn add_target(&self, foot: Point2) -> u32 {
        self.inner
            .lock()
            .expect("tracker mutex poisoned")
            .tracker
            .add_target(foot.into()) as u32
    }

    /// Picked person `index` (0 = the user) if seen in the last `update`.
    pub fn target(&self, index: u32) -> Option<TrackedPlayer> {
        let st = self.inner.lock().expect("tracker mutex poisoned");
        st.tracker
            .target_state(index as usize, &st.states)
            .map(|s| TrackedPlayer {
                pos: s.pos.into(),
                bbox: BoxRect {
                    x: s.bbox.x,
                    y: s.bbox.y,
                    w: s.bbox.w,
                    h: s.bbox.h,
                },
            })
    }

    /// Feed one frame; returns the user's player if seen this frame.
    pub fn update(&self, t: f64, detections: Vec<PersonDetection>) -> Option<TrackedPlayer> {
        let dets: Vec<tracker::Detection> = detections
            .into_iter()
            .map(|d| tracker::Detection {
                bbox: tracker::Rect {
                    x: d.bbox.x,
                    y: d.bbox.y,
                    w: d.bbox.w,
                    h: d.bbox.h,
                },
                foot: d.foot.into(),
                score: d.score,
                hist: d.hist,
            })
            .collect();
        let mut guard = self.inner.lock().expect("tracker mutex poisoned");
        let st = &mut *guard;
        let states = st.tracker.update(t, &dets);
        st.last = st.roster.update(t, &states, st.tracker.selected_id());
        st.states = states.clone();
        st.tracker.selected_state(&states).map(|s| TrackedPlayer {
            pos: s.pos.into(),
            bbox: BoxRect {
                x: s.bbox.x,
                y: s.bbox.y,
                w: s.bbox.w,
                h: s.bbox.h,
            },
        })
    }

    pub fn selected_id(&self) -> Option<u32> {
        self.inner
            .lock()
            .expect("tracker mutex poisoned")
            .tracker
            .selected_id()
    }

    /// Everyone on our court in the last `update` (user first when seen).
    pub fn court_players(&self) -> Vec<CourtPlayer> {
        self.inner
            .lock()
            .expect("tracker mutex poisoned")
            .last
            .iter()
            .map(|o| CourtPlayer {
                slot: o.slot,
                near: o.side == players::Side::Near,
                pos: o.pos.into(),
                bbox: BoxRect {
                    x: o.bbox.x,
                    y: o.bbox.y,
                    w: o.bbox.w,
                    h: o.bbox.h,
                },
            })
            .collect()
    }

    /// Per slot: share of frames seen (short visitors score low) and side of the net.
    pub fn slot_presence(&self) -> Vec<f64> {
        self.inner
            .lock()
            .expect("tracker mutex poisoned")
            .roster
            .presence()
    }

    pub fn slot_near(&self) -> Vec<bool> {
        self.inner
            .lock()
            .expect("tracker mutex poisoned")
            .roster
            .sides()
            .into_iter()
            .map(|s| s == players::Side::Near)
            .collect()
    }
}

/// Collects the user's samples and produces SessionStats JSON.
#[derive(uniffi::Object)]
pub struct SessionAccumulator {
    samples: Mutex<Vec<metrics::Sample>>,
}

fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[uniffi::export]
impl SessionAccumulator {
    #[uniffi::constructor]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            samples: Mutex::new(vec![]),
        })
    }

    pub fn add(&self, t: f64, pos: Option<CourtPos>, m_per_px: Option<f64>) {
        if !t.is_finite() {
            return;
        }
        self.samples
            .lock()
            .expect("samples mutex poisoned")
            .push(metrics::Sample {
                t,
                pos: pos
                    .filter(|p| p.x.is_finite() && p.y.is_finite())
                    .map(|p| court::CourtPoint::new(p.x, p.y)),
                m_per_px: m_per_px.filter(|m| m.is_finite() && *m > 0.0),
            });
    }

    /// Per-sample replay data (distance so far, speed) for the live overlay.
    pub fn timeline(&self) -> Vec<ReplaySample> {
        let samples = self.samples.lock().expect("samples mutex poisoned");
        metrics::MovementConfig::default()
            .timeline(&samples)
            .into_iter()
            .filter(|p| p.t.is_finite())
            .map(|p| ReplaySample {
                t: p.t,
                pos: p
                    .pos
                    .filter(|q| q.x.is_finite() && q.y.is_finite())
                    .map(Into::into),
                distance_m: finite_or(p.distance_m, 0.0),
                speed_mps: finite_or(p.speed_mps, 0.0),
            })
            .collect()
    }

    /// SessionStats JSON matching docs/schema/session_stats.json.
    pub fn finish_json(
        &self,
        duration_s: f64,
        model_version: String,
        mode: String,
        device_tier: String,
    ) -> String {
        let samples = self.samples.lock().expect("samples mutex poisoned");
        ba_core::SessionStats::for_player(
            &samples,
            finite_or(duration_s, 0.0),
            &model_version,
            &mode,
            &device_tier,
            &metrics::MovementConfig::default(),
        )
        .to_json()
    }
}

/// One hit-like sound (a racket striking the shuttle), seconds from the start of the video.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct HitTime {
    pub t: f64,
    pub strength: f64,
}

/// One rally and what the tracked player did in it.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct RallySpan {
    pub start: f64,
    pub end: f64,
    /// Hits heard; 0 when the rally was found from movement alone (no usable sound).
    pub hits: u32,
    pub distance_m: f64,
    pub max_speed_mps: f64,
}

/// Streaming shuttle-hit detector. Feed mono audio in order with `push`, then `finish`.
#[derive(uniffi::Object)]
pub struct HitListener {
    inner: Mutex<rally::HitDetector>,
}

#[uniffi::export]
impl HitListener {
    #[uniffi::constructor]
    pub fn new(sample_rate: u32) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(rally::HitDetector::new(
                sample_rate,
                rally::HitConfig::default(),
            )),
        })
    }

    pub fn push(&self, samples: Vec<f32>) {
        self.inner
            .lock()
            .expect("hit detector mutex poisoned")
            .push(&samples);
    }

    pub fn finish(&self) -> Vec<HitTime> {
        self.inner
            .lock()
            .expect("hit detector mutex poisoned")
            .finish()
            .into_iter()
            .map(|h| HitTime {
                t: h.t,
                strength: h.strength,
            })
            .collect()
    }
}

/// Split the session into rallies from the hits heard and the player's replay timeline.
#[uniffi::export]
pub fn detect_rallies(
    hits: Vec<HitTime>,
    timeline: Vec<ReplaySample>,
    duration_s: f64,
) -> Vec<RallySpan> {
    let hits: Vec<rally::Hit> = hits
        .into_iter()
        .filter(|h| h.t.is_finite() && h.strength.is_finite())
        .map(|h| rally::Hit {
            t: h.t,
            strength: h.strength,
        })
        .collect();
    let timeline = timeline_points(timeline);
    rally::RallyConfig::default()
        .split(&hits, &timeline, finite_or(duration_s, 0.0))
        .into_iter()
        .filter(|r| r.start.is_finite() && r.end.is_finite())
        .map(|r| RallySpan {
            start: r.start,
            end: r.end,
            hits: r.hits,
            distance_m: finite_or(r.distance_m, 0.0),
            max_speed_mps: finite_or(r.max_speed_mps, 0.0),
        })
        .collect()
}

fn timeline_points(samples: Vec<ReplaySample>) -> Vec<metrics::TimelinePoint> {
    samples
        .into_iter()
        .filter(|s| s.t.is_finite())
        .map(|s| metrics::TimelinePoint {
            t: s.t,
            pos: s
                .pos
                .filter(|p| p.x.is_finite() && p.y.is_finite())
                .map(|p| court::CourtPoint::new(p.x, p.y)),
            distance_m: finite_or(s.distance_m, 0.0),
            speed_mps: finite_or(s.speed_mps, 0.0),
        })
        .collect()
}

/// Formation of a doubles pair from their replay timelines (same frames), during `rallies`.
#[uniffi::export]
pub fn pair_shape(
    a: Vec<ReplaySample>,
    b: Vec<ReplaySample>,
    rallies: Vec<RallySpan>,
) -> PairShape {
    let active: Vec<(f64, f64)> = rallies
        .iter()
        .filter(|r| r.start.is_finite() && r.end.is_finite())
        .map(|r| (r.start, r.end))
        .collect();
    let s = players::pair_shape(&timeline_points(a), &timeline_points(b), &active);
    PairShape {
        seen_s: finite_or(s.seen_s, 0.0),
        front_back_share: finite_or(s.front_back_share, 0.0),
        side_by_side_share: finite_or(s.side_by_side_share, 0.0),
        mean_gap_m: finite_or(s.mean_gap_m, 0.0),
        a_front_share: finite_or(s.a_front_share, 0.0),
    }
}

/// A point of the shuttle's flight in the image (display px) at time `t`.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct FlightPoint {
    pub t: f64,
    pub x: f64,
    pub y: f64,
}

/// Where a flight came from: the player, and the shuttle's speed off the racket.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct ShotHit {
    pub t: f64,
    /// Roster slot of the hitter (0 = the user).
    pub slot: u32,
    /// Off the racket (m/s): from the flight fitted from the contact (`fit_shot`), else, when
    /// that fit failed, flown back to the contact (not to be shown: `confident` is false).
    pub speed_mps: f64,
    /// About an 80 % band around `speed_mps` (m/s); both equal it when there is no fit.
    pub speed_low_mps: f64,
    pub speed_high_mps: f64,
    /// The speed is good enough to show.
    pub confident: bool,
    /// The speed is held by the whole flight (both ends known, or watched for long), so it may
    /// be many times the speed first seen: drag takes most of it in the first metres.
    pub held: bool,
    /// The shot flies nearly the whole court (`ShotFit::FAR_M`), so it may be faster than others.
    pub far: bool,
    /// Measured when the camera first saw the shuttle (m/s).
    pub first_seen_mps: f64,
    pub contact_height_m: f64,
}

/// One shuttle flight: its image path (from the contact when known) and the hit, if traced.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ShuttleFlight {
    pub path: Vec<FlightPoint>,
    pub hit: Option<ShotHit>,
    /// False for a shuttle let go of before a serve, and for a shot lost and found again.
    pub is_shot: bool,
    /// Fastest along the flight (m/s), from the contact when traced, else the first sighting.
    pub peak_mps: f64,
    /// Where the fitted flight comes down (court metres), if it does.
    pub landing: Option<CourtPos>,
    /// Whether it cleared the net; None when it never reached the net line (or no landing).
    pub cleared_net: Option<bool>,
    /// Height of the fitted flight when the shuttle was last seen (m): near 0 when it was
    /// watched all the way to the floor, which ends a rally.
    pub end_height_m: f64,
    /// Height of the fitted flight when the shuttle was first seen (m): near 0 for a shuttle
    /// picked up off the floor.
    pub start_height_m: f64,
}

/// How a shuttle's landing is known, the surest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum FloorSource {
    /// Seen lying there.
    Rested,
    /// Seen in the air all the way down.
    Seen,
    /// Flown on from where it was last seen, or hit back.
    Guessed,
}

/// Where a far player's shot came down on (or just off) the near half.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct FloorLanding {
    /// When (s); for a shot that was hit back, when it would have come down.
    pub t: f64,
    /// Court metres, with the one-sigma uncertainty of each.
    pub x: f64,
    pub y: f64,
    pub sigma_x: f64,
    pub sigma_y: f64,
    pub source: FloorSource,
    /// In by the singles / doubles lines; None when that is too close or too unsure to say.
    pub in_singles: Option<bool>,
    pub in_doubles: Option<bool>,
    /// When the far player hit it; None when the shuttle was only seen lying there.
    pub t_hit: Option<f64>,
    /// When it was last seen in the air: the end of its flight's `path`.
    pub t_seen: Option<f64>,
    /// It was hit back before it came down.
    pub returned: bool,
}

/// A player's positions for tracing shots back (same samples as the replay timeline).
#[derive(Clone, Debug, uniffi::Record)]
pub struct PlayerPositions {
    pub slot: u32,
    pub samples: Vec<ReplaySample>,
}

/// Streaming shuttle tracker. Construct from the calibration points, `push_frame` every video
/// frame's luma plane in order, then `finish`.
#[derive(uniffi::Object)]
pub struct ShuttleWatcher {
    inner: Mutex<shuttle::ShuttleWatcher>,
    /// What the last `finish` found, for `landings`.
    found: Mutex<(Vec<shuttle::Flight>, Vec<shuttle::Shot>)>,
}

fn player_paths(players: Vec<PlayerPositions>) -> Vec<shuttle::PlayerPath> {
    players
        .into_iter()
        .map(|p| shuttle::PlayerPath {
            slot: p.slot,
            samples: p
                .samples
                .into_iter()
                .filter(|s| s.t.is_finite())
                .map(|s| {
                    (
                        s.t,
                        s.pos
                            .filter(|q| q.x.is_finite() && q.y.is_finite())
                            .map(|q| court::CourtPoint::new(q.x, q.y)),
                    )
                })
                .collect(),
        })
        .collect()
}

#[uniffi::export]
impl ShuttleWatcher {
    /// `flipped`: the luma buffers are rotated 180° relative to the display frame.
    #[uniffi::constructor]
    pub fn new(
        image: Vec<Point2>,
        court: Vec<CourtPos>,
        width: u32,
        height: u32,
        flipped: bool,
    ) -> Result<Arc<Self>, CoreError> {
        let img: Vec<court::Px> = image.into_iter().map(Into::into).collect();
        let crt: Vec<court::CourtPoint> = court
            .iter()
            .map(|c| court::CourtPoint::new(c.x, c.y))
            .collect();
        let cam = shuttle::Camera::fit(&img, &crt, f64::from(width), f64::from(height))
            .filter(|c| c.rms_px < 25.0)
            .ok_or_else(|| CoreError::BadCalibration {
                reason: "no camera fits these points".into(),
            })?;
        Ok(Arc::new(Self {
            inner: Mutex::new(shuttle::ShuttleWatcher::new(
                cam,
                width as usize,
                height as usize,
                flipped,
            )),
            found: Mutex::default(),
        }))
    }

    pub fn focal_px(&self) -> f64 {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .camera()
            .focal_px
    }

    pub fn camera_rms_px(&self) -> f64 {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .camera()
            .rms_px
    }

    /// `luma`: width × height bytes, tightly packed. `boxes`: player boxes, display px.
    pub fn push_frame(&self, t: f64, luma: Vec<u8>, boxes: Vec<BoxRect>) {
        let b: Vec<[f64; 4]> = boxes.iter().map(|r| [r.x, r.y, r.w, r.h]).collect();
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .push(t, luma, &b);
    }

    /// Shuttle candidates for the next frame from the learned detector (display px), instead
    /// of `push_frame`. Push every frame, with an empty list when nothing was seen.
    pub fn push_points(&self, t: f64, points: Vec<Point2>) {
        let pts: Vec<court::Px> = points.into_iter().map(Into::into).collect();
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .push_points(t, &pts);
    }

    /// When the shuttle lay still on our court's floor (start times, s), after `finish`.
    /// Learned detector only: the point is over then.
    pub fn shuttle_rests(&self) -> Vec<f64> {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .shuttle_rests()
            .iter()
            .map(|r| r.0)
            .collect()
    }

    /// When each of those rests ended (s), same order: the shuttle was picked up then.
    pub fn shuttle_rest_ends(&self) -> Vec<f64> {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .shuttle_rests()
            .iter()
            .map(|r| r.1)
            .collect()
    }

    /// Everything gathered so far as JSON, so an analysis cut short can carry on.
    pub fn save_state(&self) -> String {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .save_state()
    }

    /// Carries on from `save_state`. False when `json` isn't a saved state.
    pub fn restore_state(&self, json: String) -> bool {
        self.inner
            .lock()
            .expect("shuttle mutex poisoned")
            .restore_state(&json)
    }

    /// Where the far side's shots came down on the near half, in time order, after `finish`
    /// (same players and hits). Takes seconds on a long video: call it once, at the end.
    pub fn landings(
        &self,
        players: Vec<PlayerPositions>,
        audio_hits: Vec<f64>,
    ) -> Vec<FloorLanding> {
        let w = self.inner.lock().expect("shuttle mutex poisoned");
        let found = self.found.lock().expect("shuttle mutex poisoned");
        let (flights, shots) = &*found;
        let hits: Vec<f64> = audio_hits.into_iter().filter(|t| t.is_finite()).collect();
        w.landings(flights, shots, &player_paths(players), &hits)
            .into_iter()
            .map(|l| FloorLanding {
                t: l.t,
                x: l.x,
                y: l.y,
                sigma_x: l.sigma_x,
                sigma_y: l.sigma_y,
                source: match l.source {
                    shuttle::landing::FloorSource::Rested => FloorSource::Rested,
                    shuttle::landing::FloorSource::Seen => FloorSource::Seen,
                    shuttle::landing::FloorSource::Guessed => FloorSource::Guessed,
                },
                in_singles: l.is_in(false),
                in_doubles: l.is_in(true),
                t_hit: l.t_hit,
                t_seen: l.flights.last().map(|&i| flights[i].t_end),
                returned: l.returned,
            })
            .collect()
    }

    pub fn finish(
        &self,
        players: Vec<PlayerPositions>,
        audio_hits: Vec<f64>,
    ) -> Vec<ShuttleFlight> {
        let mut w = self.inner.lock().expect("shuttle mutex poisoned");
        let paths = player_paths(players);
        let finite_hits: Vec<f64> = audio_hits.into_iter().filter(|t| t.is_finite()).collect();
        let (flights, shots) = w.finish(&paths, &finite_hits);
        *self.found.lock().expect("shuttle mutex poisoned") = (flights.clone(), shots.clone());
        let terminal = w.flight.terminal_mps;
        let cam = w.camera().clone();
        flights
            .iter()
            .map(|f| {
                let shot = shots
                    .iter()
                    .find(|s| s.flight.t0 == f.t0 && s.flight.p0 == f.p0);
                let from = shot
                    .filter(|s| s.t_hit.is_finite())
                    .map_or(f.t0, |s| s.t_hit);
                let land = f
                    .landing(terminal)
                    .filter(|l| l.t.is_finite() && l.x.is_finite() && l.y.is_finite());
                // From the racket to the first sighting along the fitted shot: the free flight
                // flown back there can be metres off.
                let fitted = shot.and_then(|s| s.fit.as_ref()).filter(|_| from < f.t0);
                let mut lead = Vec::new();
                if let Some(q) = fitted {
                    let mut t = from;
                    while t < f.t0 - 1.0 / 120.0 {
                        lead.extend(cam.project(q.position(t)).map(|p| (t, p)));
                        t += 1.0 / 60.0;
                    }
                }
                let seen_from = if fitted.is_some() { f.t0 } else { from };
                ShuttleFlight {
                    is_shot: !w.not_shots.contains(&f.t0),
                    path: lead
                        .into_iter()
                        .chain(f.image_path(&cam, seen_from, f.t_end, 1.0 / 60.0, terminal))
                        .filter(|(t, p)| t.is_finite() && p.x.is_finite() && p.y.is_finite())
                        .map(|(t, p)| FlightPoint { t, x: p.x, y: p.y })
                        .collect(),
                    hit: shot.and_then(|s| {
                        if !s.t_hit.is_finite() {
                            return None;
                        }
                        let first_seen = finite_or(s.first_seen_mps, 0.0);
                        let fit = s.fit.as_ref().filter(|q| {
                            q.speed_mps.is_finite() && q.sigma_mps.is_finite() && q.p[2].is_finite()
                        });
                        let speed = fit.map_or(finite_or(s.speed_mps, first_seen), |q| q.speed_mps);
                        let (raw_low, raw_high) = fit.map_or((speed, speed), |q| q.band());
                        let band_finite = raw_low.is_finite() && raw_high.is_finite();
                        let (low, high) = if band_finite {
                            (raw_low, raw_high)
                        } else {
                            (speed, speed)
                        };
                        Some(ShotHit {
                            t: s.t_hit,
                            slot: s.slot,
                            speed_mps: speed,
                            speed_low_mps: low,
                            speed_high_mps: high,
                            confident: fit.is_some_and(|q| q.confident && band_finite),
                            held: fit.is_some_and(|q| q.held),
                            far: fit.is_some_and(ba_core::shuttle::ShotFit::flies_far),
                            first_seen_mps: first_seen,
                            contact_height_m: finite_or(fit.map_or(s.contact[2], |q| q.p[2]), 0.0),
                        })
                    }),
                    peak_mps: finite_or(f.peak_speed_mps(from, terminal), 0.0),
                    landing: land.map(|l| CourtPos { x: l.x, y: l.y }),
                    cleared_net: land.and_then(|l| l.cleared_net),
                    end_height_m: finite_or(f.position(f.t_end, terminal)[2], 0.0),
                    start_height_m: finite_or(f.position(f.t0, terminal)[2], 0.0),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod court_lines_tests {
    use super::*;
    use ba_core::{CourtPoint, Homography, Px};

    /// Grey floor with the court's lines `width_px` wide, drawn by a known homography.
    fn frame(h: &Homography, w: usize, ht: usize, width_px: i64) -> Vec<u8> {
        let mut img = vec![120u8; w * ht];
        for (a, b) in lines::court_segments() {
            for k in 0..=4000 {
                let f = k as f64 / 4000.0;
                if let Some(p) = h.unproject(CourtPoint::new(
                    a.x + (b.x - a.x) * f,
                    a.y + (b.y - a.y) * f,
                )) {
                    for dy in -width_px / 2..=width_px / 2 {
                        for dx in -width_px / 2..=width_px / 2 {
                            let (x, y) = (p.x.round() as i64 + dx, p.y.round() as i64 + dy);
                            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < ht {
                                img[y as usize * w + x as usize] = 220;
                            }
                        }
                    }
                }
            }
        }
        img
    }

    /// A 4K frame finds the same court as the 1080p one, in 4K px.
    #[test]
    fn a_4k_frame_finds_the_court_like_1080p() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let at = |s: f64| {
            [
                Px::new(300.0, 1000.0),
                Px::new(1620.0, 1000.0),
                Px::new(1200.0, 380.0),
                Px::new(660.0, 380.0),
            ]
            .map(|p| Px::new(p.x * s, p.y * s))
        };
        for (s, (w, h), lw) in [(1.0, (1920, 1080), 3), (2.0, (3840, 2160), 6)] {
            let truth_px = at(s);
            let truth = Homography::fit(&truth_px, &corners).unwrap();
            let lines = CourtLines::new(frame(&truth, w, h, lw), w as u32, h as u32).unwrap();
            let d = lines.detect_court().expect("found");
            let img: Vec<Px> = d.image.iter().map(|p| Px::new(p.x, p.y)).collect();
            let crt: Vec<CourtPoint> = d.court.iter().map(|c| CourtPoint::new(c.x, c.y)).collect();
            let found = Homography::fit(&img, &crt).unwrap();
            for (c, t) in corners.iter().zip(&truth_px) {
                let p = found.unproject(*c).unwrap();
                assert!(p.dist(*t) < 4.0 * s, "{s}x {c:?}: {p:?} vs {t:?}");
            }
            assert!(d.matched > 0.8, "{s}x matched {}", d.matched);
            // Points in frame px go in and come out in frame px.
            let m = lines
                .match_ratio(
                    truth_px.iter().map(|p| Point2 { x: p.x, y: p.y }).collect(),
                    corners
                        .iter()
                        .map(|c| CourtPos { x: c.x, y: c.y })
                        .collect(),
                )
                .unwrap();
            assert!(m > 0.8, "{s}x match_ratio {m}");
        }
    }
}
