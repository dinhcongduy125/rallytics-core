//! Court model and image <-> court homography (T1.1).

use serde::{Deserialize, Serialize};

/// Image point in oriented-frame pixels (top-left origin).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Px {
    pub x: f64,
    pub y: f64,
}

impl Px {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn dist(self, o: Px) -> f64 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

/// Court point in metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CourtPoint {
    pub x: f64,
    pub y: f64,
}

impl CourtPoint {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn dist(self, o: CourtPoint) -> f64 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

/// Standard badminton court (BWF), doubles outline.
pub struct Court;

impl Court {
    pub const WIDTH: f64 = 6.1;
    pub const LENGTH: f64 = 13.4;
    /// Singles sideline inset from the doubles sideline.
    pub const SINGLES_INSET: f64 = 0.46;
    /// Doubles long service line inset from the baseline.
    pub const DOUBLES_LONG_SERVICE: f64 = 0.76;
    /// Short service line distance from the net.
    pub const SHORT_SERVICE: f64 = 1.98;

    /// Outer corners in calibration order: near-left, near-right, far-right, far-left.
    pub const CORNERS: [CourtPoint; 4] = [
        CourtPoint::new(0.0, 0.0),
        CourtPoint::new(Self::WIDTH, 0.0),
        CourtPoint::new(Self::WIDTH, Self::LENGTH),
        CourtPoint::new(0.0, Self::LENGTH),
    ];

    /// Line intersections usable as calibration keypoints (outer corners first).
    pub fn keypoints() -> Vec<CourtPoint> {
        let (w, l, mid) = (Self::WIDTH, Self::LENGTH, Self::LENGTH / 2.0);
        let mut k = Self::CORNERS.to_vec();
        for y in [
            mid - Self::SHORT_SERVICE,
            mid + Self::SHORT_SERVICE,
            Self::DOUBLES_LONG_SERVICE,
            l - Self::DOUBLES_LONG_SERVICE,
        ] {
            k.push(CourtPoint::new(0.0, y));
            k.push(CourtPoint::new(w, y));
            k.push(CourtPoint::new(w / 2.0, y));
        }
        k.push(CourtPoint::new(w / 2.0, 0.0));
        k.push(CourtPoint::new(w / 2.0, l));
        k
    }

    /// Every line intersection on a doubles court: x in {sideline, singles sideline, centre,
    /// singles, sideline} x y in {baseline, long service, short service, short service,
    /// long service, baseline}. Any >= 4 of these that are visible can calibrate a camera
    /// that does not see the whole court.
    pub fn intersections() -> Vec<CourtPoint> {
        let (w, l, mid) = (Self::WIDTH, Self::LENGTH, Self::LENGTH / 2.0);
        let xs = [
            0.0,
            Self::SINGLES_INSET,
            w / 2.0,
            w - Self::SINGLES_INSET,
            w,
        ];
        let ys = [
            0.0,
            Self::DOUBLES_LONG_SERVICE,
            mid - Self::SHORT_SERVICE,
            mid + Self::SHORT_SERVICE,
            l - Self::DOUBLES_LONG_SERVICE,
            l,
        ];
        ys.iter()
            .flat_map(|&y| xs.iter().map(move |&x| CourtPoint::new(x, y)))
            .collect()
    }

    pub fn contains(p: CourtPoint, margin: f64) -> bool {
        p.x >= -margin
            && p.x <= Self::WIDTH + margin
            && p.y >= -margin
            && p.y <= Self::LENGTH + margin
    }
}

/// Planar homography image px -> court metres, row-major 3x3 with m[8] == 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Homography {
    pub m: [f64; 9],
}

#[derive(Clone, Copy, Debug)]
pub struct RansacConfig {
    /// Max error in metres for an inlier...
    pub inlier_tol_m: f64,
    /// ...or in image px. At the far end of the court a pixel is several centimetres (and a
    /// phone's lens bends the lines a little), so a point marked right on its crossing can
    /// miss by more than `inlier_tol_m` there.
    pub inlier_tol_px: f64,
    pub iterations: usize,
    pub seed: u64,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            inlier_tol_m: 0.10,
            inlier_tol_px: 6.0,
            iterations: 500,
            seed: 0x5eed,
        }
    }
}

impl Homography {
    /// Least-squares DLT (Hartley-normalised) from >= 4 correspondences.
    pub fn fit(src: &[Px], dst: &[CourtPoint]) -> Option<Self> {
        if src.len() < 4 || src.len() != dst.len() {
            return None;
        }
        let (ts, s) = normalise(src.iter().map(|p| (p.x, p.y)));
        let (td, d) = normalise(dst.iter().map(|p| (p.x, p.y)));
        // Normal equations for 8 unknowns with h33 = 1.
        let mut ata = [[0.0f64; 9]; 8];
        for (&(x, y), &(u, v)) in s.iter().zip(&d) {
            for row in [
                [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u],
                [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v],
            ] {
                for i in 0..8 {
                    for j in 0..8 {
                        ata[i][j] += row[i] * row[j];
                    }
                    ata[i][8] += row[i] * row[8];
                }
            }
        }
        let h = solve8(ata)?;
        let hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];
        let m = mul(&mul(&inverse(&td)?, &hn), &ts);
        if m[8].abs() < 1e-12 {
            return None;
        }
        let out = Self {
            m: m.map(|v| v / m[8]),
        };
        // Reject degenerate fits (collinear points etc.).
        out.is_finite_on(src).then_some(out)
    }

    /// Robust fit: RANSAC over minimal 4-point samples, then refit on all inliers.
    pub fn estimate_ransac(
        src: &[Px],
        dst: &[CourtPoint],
        cfg: RansacConfig,
    ) -> Option<(Self, Vec<bool>)> {
        let n = src.len();
        if n < 4 || n != dst.len() {
            return None;
        }
        if n == 4 {
            return Self::fit(src, dst).map(|h| (h, vec![true; 4]));
        }
        let mut rng = cfg.seed | 1;
        let mut best: Option<Vec<bool>> = None;
        let mut best_count = 0;
        for _ in 0..cfg.iterations {
            let idx = sample4(&mut rng, n);
            let s: Vec<Px> = idx.iter().map(|&i| src[i]).collect();
            let d: Vec<CourtPoint> = idx.iter().map(|&i| dst[i]).collect();
            let Some(h) = Self::fit(&s, &d) else { continue };
            let inl: Vec<bool> = src
                .iter()
                .zip(dst)
                .map(|(p, q)| {
                    h.project(*p)
                        .is_some_and(|c| c.dist(*q) <= cfg.inlier_tol_m)
                        || h.unproject(*q)
                            .is_some_and(|r| r.dist(*p) <= cfg.inlier_tol_px)
                })
                .collect();
            let count = inl.iter().filter(|b| **b).count();
            if count > best_count {
                best_count = count;
                best = Some(inl);
                if count == n {
                    break;
                }
            }
        }
        let inl = best.filter(|_| best_count >= 4)?;
        let s: Vec<Px> = src
            .iter()
            .zip(&inl)
            .filter(|(_, k)| **k)
            .map(|(p, _)| *p)
            .collect();
        let d: Vec<CourtPoint> = dst
            .iter()
            .zip(&inl)
            .filter(|(_, k)| **k)
            .map(|(p, _)| *p)
            .collect();
        Self::fit(&s, &d).map(|h| (h, inl))
    }

    pub fn project(&self, p: Px) -> Option<CourtPoint> {
        let m = &self.m;
        let w = m[6] * p.x + m[7] * p.y + m[8];
        if w.abs() < 1e-12 {
            return None;
        }
        Some(CourtPoint::new(
            (m[0] * p.x + m[1] * p.y + m[2]) / w,
            (m[3] * p.x + m[4] * p.y + m[5]) / w,
        ))
    }

    /// True when court point `c` lies on the same side of the camera as `reference` (a point
    /// known to be in view). Points behind the camera project to bogus image positions.
    pub fn in_front(&self, c: CourtPoint, reference: CourtPoint) -> bool {
        let Some(inv) = inverse(&self.m) else {
            return false;
        };
        let w = |p: CourtPoint| inv[6] * p.x + inv[7] * p.y + inv[8];
        w(c) * w(reference) > 0.0
    }

    /// Court metres -> image px.
    pub fn unproject(&self, c: CourtPoint) -> Option<Px> {
        let inv = inverse(&self.m)?;
        let w = inv[6] * c.x + inv[7] * c.y + inv[8];
        if w.abs() < 1e-12 {
            return None;
        }
        Some(Px::new(
            (inv[0] * c.x + inv[1] * c.y + inv[2]) / w,
            (inv[3] * c.x + inv[4] * c.y + inv[5]) / w,
        ))
    }

    /// Metres covered by one pixel around `p` (mean of the x and y directions).
    /// Used to scale jitter thresholds with perspective.
    pub fn metres_per_px(&self, p: Px) -> Option<f64> {
        let c = self.project(p)?;
        let dx = self.project(Px::new(p.x + 1.0, p.y))?.dist(c);
        let dy = self.project(Px::new(p.x, p.y + 1.0))?.dist(c);
        Some((dx + dy) / 2.0)
    }

    /// Camera drift check: RMS pixel distance between where the calibrated homography
    /// puts known court keypoints and where they are observed now.
    pub fn drift_px(&self, court: &[CourtPoint], observed: &[Px]) -> Option<f64> {
        if court.is_empty() || court.len() != observed.len() {
            return None;
        }
        let mut sum = 0.0;
        for (c, o) in court.iter().zip(observed) {
            sum += self.unproject(*c)?.dist(*o).powi(2);
        }
        Some((sum / court.len() as f64).sqrt())
    }

    fn is_finite_on(&self, pts: &[Px]) -> bool {
        self.m.iter().all(|v| v.is_finite())
            && pts.iter().all(|p| {
                self.project(*p)
                    .is_some_and(|c| c.x.is_finite() && c.y.is_finite())
            })
    }
}

/// Hartley normalisation: centroid to origin, mean distance sqrt(2).
fn normalise(pts: impl Iterator<Item = (f64, f64)>) -> ([f64; 9], Vec<(f64, f64)>) {
    let v: Vec<(f64, f64)> = pts.collect();
    let n = v.len() as f64;
    let (cx, cy) = v
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
    let md = v.iter().map(|p| (p.0 - cx).hypot(p.1 - cy)).sum::<f64>() / n;
    let s = if md > 1e-12 {
        std::f64::consts::SQRT_2 / md
    } else {
        1.0
    };
    let t = [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0];
    (
        t,
        v.iter().map(|p| (s * (p.0 - cx), s * (p.1 - cy))).collect(),
    )
}

fn mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[i * 3 + j] = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
        }
    }
    r
}

fn inverse(m: &[f64; 9]) -> Option<[f64; 9]> {
    let [a, b, c, d, e, f, g, h, i] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-15 {
        return None;
    }
    let r = [
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    Some(r.map(|v| v / det))
}

/// Gaussian elimination with partial pivoting on an 8x9 augmented matrix.
fn solve8(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let piv = (col..8).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        for r in 0..8 {
            if r != col {
                let f = a[r][col] / a[col][col];
                if f != 0.0 {
                    let pivot_row = a[col];
                    for (dst, src) in a[r][col..].iter_mut().zip(&pivot_row[col..]) {
                        *dst -= f * src;
                    }
                }
            }
        }
    }
    Some(std::array::from_fn(|i| a[i][8] / a[i][i]))
}

/// Four distinct indices from a xorshift stream (deterministic for a given seed).
fn sample4(state: &mut u64, n: usize) -> [usize; 4] {
    let mut out = [usize::MAX; 4];
    let mut k = 0;
    while k < 4 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let i = (*state % n as u64) as usize;
        if !out[..k].contains(&i) {
            out[k] = i;
            k += 1;
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Camera behind the near baseline (same setup as the iOS tests).
    pub(crate) fn camera() -> Homography {
        let img = [
            Px::new(180.0, 690.0),
            Px::new(1100.0, 690.0),
            Px::new(860.0, 180.0),
            Px::new(420.0, 180.0),
        ];
        Homography::fit(&img, &Court::CORNERS).unwrap()
    }

    fn grid() -> Vec<CourtPoint> {
        let mut v = vec![];
        for i in 0..=10 {
            for j in 0..=20 {
                v.push(CourtPoint::new(
                    Court::WIDTH * i as f64 / 10.0,
                    Court::LENGTH * j as f64 / 20.0,
                ));
            }
        }
        v
    }

    #[test]
    fn four_point_round_trip_under_2cm() {
        let cam = camera();
        let img: Vec<Px> = Court::CORNERS
            .iter()
            .map(|c| cam.unproject(*c).unwrap())
            .collect();
        let h = Homography::fit(&img, &Court::CORNERS).unwrap();
        for p in grid() {
            let back = h.project(cam.unproject(p).unwrap()).unwrap();
            assert!(back.dist(p) < 0.02, "{p:?} -> {back:?}");
        }
    }

    #[test]
    fn ransac_rejects_mislabelled_keypoints() {
        let cam = camera();
        let court = Court::keypoints();
        let mut img: Vec<Px> = court.iter().map(|c| cam.unproject(*c).unwrap()).collect();
        // Small detector noise everywhere, two gross outliers.
        for (i, p) in img.iter_mut().enumerate() {
            p.x += ((i * 7) % 5) as f64 * 0.3 - 0.6;
            p.y += ((i * 3) % 5) as f64 * 0.3 - 0.6;
        }
        img[5].x += 120.0;
        img[9].y -= 80.0;
        let (h, inliers) =
            Homography::estimate_ransac(&img, &court, RansacConfig::default()).unwrap();
        assert!(!inliers[5] && !inliers[9]);
        assert!(inliers.iter().filter(|b| **b).count() >= court.len() - 2);
        for p in grid() {
            assert!(h.project(cam.unproject(p).unwrap()).unwrap().dist(p) < 0.02);
        }
    }

    /// Camera at the side like a phone on a chair: the near baseline is out of frame, so
    /// calibrate from the short service line, long service line and far baseline instead.
    #[test]
    fn calibrates_from_partial_court_without_near_baseline() {
        let cam = camera();
        // Short service line ends on both halves, far long service line end, far baseline centre.
        // (Points must span at least two lines in each direction: all on one line is degenerate.)
        let (w, mid) = (Court::WIDTH, Court::LENGTH / 2.0);
        let visible = vec![
            CourtPoint::new(0.0, mid - Court::SHORT_SERVICE),
            CourtPoint::new(w, mid - Court::SHORT_SERVICE),
            CourtPoint::new(0.0, mid + Court::SHORT_SERVICE),
            CourtPoint::new(w, mid + Court::SHORT_SERVICE),
            CourtPoint::new(w, Court::LENGTH - Court::DOUBLES_LONG_SERVICE),
            CourtPoint::new(w / 2.0, Court::LENGTH),
        ];
        let img: Vec<Px> = visible.iter().map(|c| cam.unproject(*c).unwrap()).collect();
        let (h, inliers) =
            Homography::estimate_ransac(&img, &visible, RansacConfig::default()).unwrap();
        assert!(inliers.iter().all(|b| *b));
        for p in grid() {
            assert!(
                h.project(cam.unproject(p).unwrap()).unwrap().dist(p) < 0.02,
                "{p:?}"
            );
        }
    }

    /// Points across the whole court, each a few px off as a lens and real marking leave
    /// them: the far ones are well over 10 cm off in court metres, yet none is an outlier.
    #[test]
    fn far_points_a_few_px_off_are_kept() {
        let cam = camera();
        let court = Court::intersections();
        let img: Vec<Px> = court
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let p = cam.unproject(*c).unwrap();
                Px::new(
                    p.x + ((i * 7) % 7) as f64 - 3.0,
                    p.y + ((i * 5) % 7) as f64 - 3.0,
                )
            })
            .collect();
        let (_, inliers) =
            Homography::estimate_ransac(&img, &court, RansacConfig::default()).unwrap();
        assert!(inliers.iter().all(|b| *b), "{inliers:?}");
    }

    #[test]
    fn points_all_on_one_line_cannot_calibrate() {
        let cam = camera();
        let y = Court::LENGTH / 2.0 - Court::SHORT_SERVICE;
        let line: Vec<CourtPoint> = [0.0, 0.46, 3.05, 5.64, 6.1]
            .iter()
            .map(|&x| CourtPoint::new(x, y))
            .collect();
        let img: Vec<Px> = line.iter().map(|c| cam.unproject(*c).unwrap()).collect();
        assert!(Homography::estimate_ransac(&img, &line, RansacConfig::default()).is_none());
    }

    #[test]
    fn intersections_cover_the_line_grid() {
        let k = Court::intersections();
        assert_eq!(k.len(), 30);
        assert!(Court::CORNERS.iter().all(|c| k.contains(c)));
    }

    #[test]
    fn points_behind_the_camera_are_flagged() {
        let cam = camera();
        let reference = CourtPoint::new(3.0, 6.7);
        assert!(cam.in_front(CourtPoint::new(0.0, 0.0), reference));
        // The camera looks along +y from behind the near baseline; far behind it is out of view.
        assert!(!cam.in_front(CourtPoint::new(3.0, -40.0), reference));
    }

    #[test]
    fn degenerate_points_rejected() {
        let collinear = [
            Px::new(0.0, 0.0),
            Px::new(1.0, 1.0),
            Px::new(2.0, 2.0),
            Px::new(3.0, 3.0),
        ];
        assert!(Homography::fit(&collinear, &Court::CORNERS).is_none());
    }

    #[test]
    fn drift_detects_camera_bump() {
        let cam = camera();
        let court = Court::keypoints();
        let still: Vec<Px> = court.iter().map(|c| cam.unproject(*c).unwrap()).collect();
        let bumped: Vec<Px> = still
            .iter()
            .map(|p| Px::new(p.x + 12.0, p.y + 5.0))
            .collect();
        assert!(cam.drift_px(&court, &still).unwrap() < 1e-6);
        assert!((cam.drift_px(&court, &bumped).unwrap() - 13.0).abs() < 1e-6);
    }

    #[test]
    fn far_court_pixels_cover_more_metres() {
        let cam = camera();
        let near = cam
            .metres_per_px(cam.unproject(CourtPoint::new(3.0, 1.0)).unwrap())
            .unwrap();
        let far = cam
            .metres_per_px(cam.unproject(CourtPoint::new(3.0, 12.0)).unwrap())
            .unwrap();
        assert!(far > 1.5 * near, "near {near} far {far}");
    }
}
