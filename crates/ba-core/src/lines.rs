//! Court lines in the picture, to check and sharpen a hand-made calibration.
//!
//! `LineMap` marks thin bright strokes (painted lines are brighter than the floor around
//! them) and keeps, for every pixel, the distance to the nearest one. `refine` then moves the
//! court model a little so its projected lines sit on painted ones: the user only has to put
//! the points roughly right, and gets told how well the lines match.

use crate::court::{CourtPoint, Homography, Px};
use crate::shuttle::{levenberg_marquardt, Camera};

/// Distances are capped here (px): further than this from any line is simply "off".
const CAP: f32 = 40.0;

pub struct LineMap {
    pub width: usize,
    pub height: usize,
    /// Distance (px) from each pixel to the nearest line pixel, capped at `CAP`.
    dist: Vec<f32>,
}

impl LineMap {
    /// `luma`: width × height, tightly packed, display orientation. Marks every thin bright
    /// stroke; prefer `from_rgb`, which also knows what the floor looks like.
    pub fn new(luma: &[u8], width: usize, height: usize) -> Option<Self> {
        if luma.len() != width * height || width < 16 || height < 16 {
            return None;
        }
        // Local mean over a (2r+1)² box via an integral image.
        let r = 7usize;
        let mut integ = vec![0u64; (width + 1) * (height + 1)];
        for y in 0..height {
            let mut row = 0u64;
            for x in 0..width {
                row += u64::from(luma[y * width + x]);
                integ[(y + 1) * (width + 1) + x + 1] = integ[y * (width + 1) + x + 1] + row;
            }
        }
        let mut mask = vec![false; width * height];
        for y in 0..height {
            let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(height));
            for x in 0..width {
                let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(width));
                let sum = integ[y1 * (width + 1) + x1] + integ[y0 * (width + 1) + x0]
                    - integ[y0 * (width + 1) + x1]
                    - integ[y1 * (width + 1) + x0];
                let mean = sum as f32 / ((y1 - y0) * (x1 - x0)) as f32;
                let l = f32::from(luma[y * width + x]);
                if l > 90.0 && l - mean > 14.0 {
                    mask[y * width + x] = true;
                }
            }
        }
        Some(Self::from_mask(&mask, width, height))
    }

    /// `rgb`: width × height × 3, tightly packed, display orientation.
    ///
    /// Court lines are painted on the floor, so a line pixel is a bright stroke with floor on
    /// both sides of it (across the stroke, horizontally or vertically). The floor is the
    /// commonest colour in the lower part of the picture. This leaves out what the plain
    /// brightness test keeps in an indoor hall: wall cladding, roof trusses, lights, nets.
    pub fn from_rgb(rgb: &[u8], width: usize, height: usize) -> Option<Self> {
        Self::from_colour(rgb, 3, width, height, false).map(|(m, _)| m)
    }

    /// `from_rgb` for 4 bytes a pixel (RGBA or RGBX; the fourth is ignored).
    pub fn from_rgba(rgba: &[u8], width: usize, height: usize) -> Option<Self> {
        Self::from_colour(rgba, 4, width, height, false).map(|(m, _)| m)
    }

    /// `from_rgb`, with the floor mask it used (true where the floor colour is).
    pub fn from_rgb_floor(rgb: &[u8], width: usize, height: usize) -> Option<(Self, Vec<bool>)> {
        Self::from_colour(rgb, 3, width, height, false)
    }

    /// As `from_rgb`/`from_rgba` (`channels` 3 or 4), also marking the thick lines right in
    /// front of a camera filming from just behind the court, where a line is wider than the
    /// usual strokes; for a second look when the usual one finds no court.
    pub fn wide(px: &[u8], channels: usize, width: usize, height: usize) -> Option<Self> {
        Self::from_colour(px, channels, width, height, true).map(|(m, _)| m)
    }

    fn from_colour(
        px: &[u8],
        channels: usize,
        width: usize,
        height: usize,
        wide: bool,
    ) -> Option<(Self, Vec<bool>)> {
        if px.len() != width * height * channels || width < 16 || height < 16 {
            return None;
        }
        let rgb = px;
        let n = width * height;
        // Luma and chroma (BT.601, offset to 0–255).
        let mut luma = vec![0u8; n];
        let mut cb = vec![0u8; n];
        let mut cr = vec![0u8; n];
        for i in 0..n {
            let (r, g, b) = (
                f32::from(rgb[channels * i]),
                f32::from(rgb[channels * i + 1]),
                f32::from(rgb[channels * i + 2]),
            );
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            luma[i] = y.clamp(0.0, 255.0) as u8;
            cb[i] = (128.0 + 0.564 * (b - y)).clamp(0.0, 255.0) as u8;
            cr[i] = (128.0 + 0.713 * (r - y)).clamp(0.0, 255.0) as u8;
        }
        let floor = floor_mask(&luma, &cb, &cr, width, height)?;
        // Floor brightness, for how much brighter a line must be.
        let mut fl: Vec<u8> = (0..n).filter(|&i| floor[i]).map(|i| luma[i]).collect();
        if fl.len() < n / 50 {
            return None;
        }
        let mid = fl.len() / 2;
        let floor_luma = f32::from(*fl.select_nth_unstable(mid).1);
        // On a bright washed-out floor (luma ~190–210), uncapped `2 * contrast` pushes the paint
        // threshold past 245 and erases slightly tinted white lines.
        let contrast = (floor_luma * 0.12).clamp(10.0, 18.0);
        let at = |x: usize, y: usize| f32::from(luma[y * width + x]);
        let fl_at = |x: usize, y: usize| floor[y * width + x];
        // Stroke half-widths tried: far lines are 1–2 px, near ones up to ~12 px at 1080p.
        let s = (height.min(width) as f64 / 1080.0).max(0.3);
        let taus: Vec<usize> = [3.0, 6.0, 10.0, 15.0, 21.0][..if wide { 5 } else { 3 }]
            .iter()
            .map(|t| ((t * s).round() as usize).max(2))
            .collect();
        let mut mask = vec![false; n];
        for y in 0..height {
            for x in 0..width {
                let l = at(x, y);
                if l < floor_luma + contrast
                    || floor[y * width + x] && l < floor_luma + 2.0 * contrast
                {
                    continue;
                }
                let mut hit = false;
                for &t in &taus {
                    if x >= t && x + t < width {
                        let (a, b) = ((x - t, y), (x + t, y));
                        if l - at(a.0, a.1) > contrast
                            && l - at(b.0, b.1) > contrast
                            && fl_at(a.0, a.1)
                            && fl_at(b.0, b.1)
                        {
                            hit = true;
                            break;
                        }
                    }
                    if y >= t && y + t < height {
                        let (a, b) = ((x, y - t), (x, y + t));
                        if l - at(a.0, a.1) > contrast
                            && l - at(b.0, b.1) > contrast
                            && fl_at(a.0, a.1)
                            && fl_at(b.0, b.1)
                        {
                            hit = true;
                            break;
                        }
                    }
                }
                mask[y * width + x] = hit;
            }
        }
        Some((Self::from_mask(&mask, width, height), floor))
    }

    /// Distance map from a mask of line pixels.
    fn from_mask(mask: &[bool], width: usize, height: usize) -> Self {
        let mut dist: Vec<f32> = mask.iter().map(|&m| if m { 0.0 } else { CAP }).collect();
        // Two-pass chamfer distance (1, √2).
        let d2 = std::f32::consts::SQRT_2;
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                let mut d = dist[i];
                if x > 0 {
                    d = d.min(dist[i - 1] + 1.0);
                }
                if y > 0 {
                    d = d.min(dist[i - width] + 1.0);
                    if x > 0 {
                        d = d.min(dist[i - width - 1] + d2);
                    }
                    if x + 1 < width {
                        d = d.min(dist[i - width + 1] + d2);
                    }
                }
                dist[i] = d;
            }
        }
        for y in (0..height).rev() {
            for x in (0..width).rev() {
                let i = y * width + x;
                let mut d = dist[i];
                if x + 1 < width {
                    d = d.min(dist[i + 1] + 1.0);
                }
                if y + 1 < height {
                    d = d.min(dist[i + width] + 1.0);
                    if x + 1 < width {
                        d = d.min(dist[i + width + 1] + d2);
                    }
                    if x > 0 {
                        d = d.min(dist[i + width - 1] + d2);
                    }
                }
                dist[i] = d.min(CAP);
            }
        }
        Self {
            width,
            height,
            dist,
        }
    }

    /// Distance to the nearest line at a sub-pixel point; None outside the picture.
    pub fn distance(&self, p: Px) -> Option<f64> {
        let (w, h) = (self.width as f64, self.height as f64);
        if !(p.x >= 0.0 && p.y >= 0.0 && p.x < w - 1.0 && p.y < h - 1.0) {
            return None;
        }
        let (x0, y0) = (p.x.floor() as usize, p.y.floor() as usize);
        let (fx, fy) = ((p.x - x0 as f64) as f32, (p.y - y0 as f64) as f32);
        let at = |x: usize, y: usize| self.dist[y * self.width + x];
        let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
        let bot = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
        Some(f64::from(top * (1.0 - fy) + bot * fy))
    }
}

/// Where the floor is: pixels of the commonest colour in the lower part of the picture
/// (where the camera looks down on the court), within a tolerance. Chroma only, so the
/// floor counts in shade and under lights alike. None when no colour clearly dominates.
fn floor_mask(luma: &[u8], cb: &[u8], cr: &[u8], width: usize, height: usize) -> Option<Vec<bool>> {
    const BINS: usize = 64; // 4 chroma levels per bin
    let mut hist = vec![0u64; BINS * BINS];
    let mut total = 0u64;
    let y0 = height * 2 / 5;
    for y in y0..height {
        // Weight rows lower in the frame more strongly so walls/spectators above the
        // horizon in court-level shots don't outvote the floor mat.
        let w = (y - y0 + 1) as u64;
        for x in (0..width).step_by(2) {
            let i = y * width + x;
            if !(30..=235).contains(&luma[i]) {
                continue;
            }
            hist[usize::from(cb[i] / 4) * BINS + usize::from(cr[i] / 4)] += w;
            total += w;
        }
    }
    // The peak, smoothed over its 3×3 neighbourhood (a floor's colour spreads over a few bins).
    let mut best = (0u64, 0usize, 0usize);
    for b in 1..BINS - 1 {
        for r in 1..BINS - 1 {
            let mut v = 0;
            for db in 0..3 {
                for dr in 0..3 {
                    v += hist[(b + db - 1) * BINS + r + dr - 1];
                }
            }
            if v > best.0 {
                best = (v, b, r);
            }
        }
    }
    if total == 0 || (best.0 as f64) < 0.15 * (total as f64) {
        return None;
    }
    // Mean and spread of the floor's chroma around the peak.
    let (pb, pr) = (best.1 as f32 * 4.0 + 2.0, best.2 as f32 * 4.0 + 2.0);
    let (mut sb, mut sr, mut sbb, mut srr, mut k) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for y in height * 2 / 5..height {
        for x in (0..width).step_by(2) {
            let i = y * width + x;
            let (b, r) = (f32::from(cb[i]), f32::from(cr[i]));
            if (b - pb).abs() <= 8.0 && (r - pr).abs() <= 8.0 && (30..=235).contains(&luma[i]) {
                sb += b;
                sr += r;
                sbb += b * b;
                srr += r * r;
                k += 1.0;
            }
        }
    }
    let (mb, mr) = (sb / k, sr / k);
    let spread = ((sbb / k - mb * mb).max(0.0) + (srr / k - mr * mr).max(0.0)).sqrt();
    let tol = (3.0 * spread).clamp(7.0, 16.0);
    // A grey or barely-coloured floor can't be told from white paint by chroma: then the
    // floor test is luma-led (darker than paint) as well.
    Some(
        (0..luma.len())
            .map(|i| {
                let (b, r) = (f32::from(cb[i]) - mb, f32::from(cr[i]) - mr);
                b.hypot(r) <= tol && luma[i] >= 20
            })
            .collect(),
    )
}

impl LineMap {
    fn is_line(&self, x: usize, y: usize) -> bool {
        self.dist[y * self.width + x] < 0.5
    }

    /// Where two painted lines cross near `p` (within `radius` px), for placing a court point
    /// with a finger: the nearest crossing to the tap, or None when there's no clear one.
    /// Lines are found with a small Hough transform over the line pixels around the tap; two
    /// lines count as crossing only where both are painted (an L, T or +).
    pub fn snap_crossing(&self, p: Px, radius: f64) -> Option<Px> {
        let r = radius.max(8.0);
        if !(p.x >= 0.0 && p.y >= 0.0 && p.x < self.width as f64 && p.y < self.height as f64) {
            return None;
        }
        let x0 = (p.x - r).floor().max(0.0) as usize;
        let y0 = (p.y - r).floor().max(0.0) as usize;
        let x1 = ((p.x + r).ceil() as usize).min(self.width - 1);
        let y1 = ((p.y + r).ceil() as usize).min(self.height - 1);
        const NT: usize = 180;
        const BIN: f64 = 1.5;
        let rho_max = r * std::f64::consts::SQRT_2;
        let nb = (2.0 * rho_max / BIN).ceil() as usize + 1;
        let trig: Vec<(f64, f64)> = (0..NT)
            .map(|t| (t as f64).to_radians())
            .map(|a| (a.cos(), a.sin()))
            .collect();
        let mut acc = vec![0u32; NT * nb];
        let mut n = 0usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (dx, dy) = (x as f64 - p.x, y as f64 - p.y);
                if dx * dx + dy * dy > r * r || !self.is_line(x, y) {
                    continue;
                }
                n += 1;
                for (t, (c, s)) in trig.iter().enumerate() {
                    let b = ((dx * c + dy * s + rho_max) / BIN) as usize;
                    acc[t * nb + b.min(nb - 1)] += 1;
                }
            }
        }
        if n < 12 {
            return None;
        }
        // Strongest lines, each suppressed around itself before looking for the next.
        let mut work = acc.clone();
        let mut peaks: Vec<(usize, (f64, f64), f64)> = vec![]; // (theta index, unit normal, rho)
        let first = *acc.iter().max()?;
        let min_votes = (first as f64 * 0.3).max(r * 0.3) as u32;
        for _ in 0..6 {
            let (i, &v) = work.iter().enumerate().max_by_key(|(_, v)| **v)?;
            if v < min_votes {
                break;
            }
            let (t, b) = (i / nb, i % nb);
            // Rho as the vote-weighted middle of the line's band (painted lines are thick).
            let (mut sw, mut sr) = (0.0, 0.0);
            for bb in b.saturating_sub(8)..(b + 9).min(nb) {
                let w = f64::from(acc[t * nb + bb]);
                if w >= f64::from(v) * 0.5 {
                    sw += w;
                    sr += w * (bb as f64 + 0.5);
                }
            }
            let rho = sr / sw * BIN - rho_max;
            peaks.push(
                self.fit_line(p, r, trig[t], rho)
                    .map_or((t, trig[t], rho), |(n, rho)| (t, n, rho)),
            );
            for dt in -6i64..=6 {
                let tt = (t as i64 + dt).rem_euclid(NT as i64) as usize;
                // Across 0°/180° the same line has the opposite rho.
                let bc = if (t as i64 + dt) < 0 || (t as i64 + dt) >= NT as i64 {
                    nb - 1 - b
                } else {
                    b
                };
                for bb in bc.saturating_sub(10)..(bc + 11).min(nb) {
                    work[tt * nb + bb] = 0;
                }
            }
        }
        let mut best: Option<(f64, Px)> = None;
        for (i, a) in peaks.iter().enumerate() {
            for b in &peaks[i + 1..] {
                let diff = (a.0 as i64 - b.0 as i64).rem_euclid(NT as i64);
                if diff.min(NT as i64 - diff) < 25 {
                    continue;
                }
                let ((c1, s1), (c2, s2)) = (a.1, b.1);
                let det = c1 * s2 - s1 * c2;
                let x = (a.2 * s2 - b.2 * s1) / det;
                let y = (c1 * b.2 - c2 * a.2) / det;
                let q = Px::new(p.x + x, p.y + y);
                let d = q.dist(p);
                if d > r || !self.painted_along(q, (-s1, c1)) || !self.painted_along(q, (-s2, c2)) {
                    continue;
                }
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, q));
                }
            }
        }
        best.map(|(_, q)| q)
    }

    /// A Hough line made exact: a straight line fitted through the line pixels within a few
    /// px of it (the Hough angle steps are 1°). Returns its unit normal and offset from `p`.
    fn fit_line(&self, p: Px, r: f64, n: (f64, f64), rho: f64) -> Option<((f64, f64), f64)> {
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut k) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let x0 = (p.x - r).floor().max(0.0) as usize;
        let y0 = (p.y - r).floor().max(0.0) as usize;
        let x1 = ((p.x + r).ceil() as usize).min(self.width - 1);
        let y1 = ((p.y + r).ceil() as usize).min(self.height - 1);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (dx, dy) = (x as f64 - p.x, y as f64 - p.y);
                if dx * dx + dy * dy > r * r
                    || !self.is_line(x, y)
                    || (dx * n.0 + dy * n.1 - rho).abs() > 4.0
                {
                    continue;
                }
                sx += dx;
                sy += dy;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
                k += 1.0;
            }
        }
        if k < 8.0 {
            return None;
        }
        let (mx, my) = (sx / k, sy / k);
        let (cxx, cyy, cxy) = (sxx / k - mx * mx, syy / k - my * my, sxy / k - mx * my);
        // Direction of most spread; the normal is across it.
        let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let normal = (-angle.sin(), angle.cos());
        // Keep the normal pointing the Hough way so angle differences stay comparable.
        let normal = if normal.0 * n.0 + normal.1 * n.1 < 0.0 {
            (-normal.0, -normal.1)
        } else {
            normal
        };
        Some((normal, mx * normal.0 + my * normal.1))
    }

    /// The line through `q` in direction `dir` is painted next to `q` (on one side at least,
    /// so the end of an L counts).
    fn painted_along(&self, q: Px, dir: (f64, f64)) -> bool {
        let tol = (self.band() * 0.5).max(1.5);
        let step = self.band();
        let hit = |k: f64| {
            self.distance(Px::new(q.x + dir.0 * k, q.y + dir.1 * k))
                .is_some_and(|d| d <= tol)
        };
        let side = |sign: f64| {
            [1.0, 2.0, 3.0, 4.0]
                .iter()
                .filter(|&&k| hit(sign * k * step))
                .count()
                >= 3
        };
        side(1.0) || side(-1.0)
    }
}

/// Every painted court line as a segment in metres (no net: it isn't painted on the floor).
pub fn court_segments() -> Vec<(CourtPoint, CourtPoint)> {
    let (w, l, mid) = (6.1, 13.4, 6.7);
    let mut s = Vec::new();
    for x in [0.0, 0.46, w - 0.46, w] {
        s.push((CourtPoint::new(x, 0.0), CourtPoint::new(x, l)));
    }
    s.push((
        CourtPoint::new(w / 2.0, 0.0),
        CourtPoint::new(w / 2.0, mid - 1.98),
    ));
    s.push((
        CourtPoint::new(w / 2.0, mid + 1.98),
        CourtPoint::new(w / 2.0, l),
    ));
    for y in [0.0, 0.76, mid - 1.98, mid + 1.98, l - 0.76, l] {
        s.push((CourtPoint::new(0.0, y), CourtPoint::new(w, y)));
    }
    s
}

/// Points along the projected court lines that fall in the picture.
fn line_samples(h: &Homography, map: &LineMap) -> Vec<Option<Px>> {
    const PER: usize = 40;
    let mut out = Vec::with_capacity(court_segments().len() * (PER + 1));
    for (a, b) in court_segments() {
        for k in 0..=PER {
            let f = k as f64 / PER as f64;
            let c = CourtPoint::new(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f);
            out.push(h.unproject(c).filter(|p| map.distance(*p).is_some()));
        }
    }
    out
}

/// Whether these points could be a real court seen by a real camera: the outline is a convex
/// quadrilateral of some size, and a pinhole camera fits it closely. A court squashed onto a
/// single painted line can "match" the lines well and still be nonsense; this catches it.
pub fn plausible(map: &LineMap, image: &[Px], court: &[CourtPoint]) -> bool {
    let Some(h) = Homography::fit(image, court) else {
        return false;
    };
    let Some(q) = outline(map, &h) else {
        return false;
    };
    let corners = [
        CourtPoint::new(0.0, 0.0),
        CourtPoint::new(6.1, 0.0),
        CourtPoint::new(6.1, 13.4),
        CourtPoint::new(0.0, 13.4),
    ];
    // Phone lenses aren't perfect pinholes (wide-angle ones leave ~15 px), so this is loose:
    // it only throws out shapes no camera could produce.
    let cam = Camera::fit(&q, &corners, map.width as f64, map.height as f64);
    // Nobody films a court from a stand 50 m away: a camera that far is a court squashed
    // onto a few painted lines near the real camera.
    cam.is_some_and(|c| {
        let o = c.centre();
        c.rms_px < 30.0 && (o[0] - 3.05).hypot(o[1] - 6.7) < 50.0
    })
}

/// The court's outline in the picture if it has a sane shape (the cheap half of
/// `plausible`): convex, of some size, no corner nearly flat.
fn outline(map: &LineMap, h: &Homography) -> Option<Vec<Px>> {
    let corners = [
        CourtPoint::new(0.0, 0.0),
        CourtPoint::new(6.1, 0.0),
        CourtPoint::new(6.1, 13.4),
        CourtPoint::new(0.0, 13.4),
    ];
    let q = corners
        .iter()
        .map(|c| h.unproject(*c))
        .collect::<Option<Vec<Px>>>()?;
    // Convex, consistently wound, no side shorter than a few px.
    let cross = |a: Px, b: Px, c: Px| (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    let turns: Vec<f64> = (0..4)
        .map(|i| cross(q[i], q[(i + 1) % 4], q[(i + 2) % 4]))
        .collect();
    if !(turns.iter().all(|t| *t > 0.0) || turns.iter().all(|t| *t < 0.0)) {
        return None;
    }
    if (0..4).any(|i| q[i].dist(q[(i + 1) % 4]) < 25.0) {
        return None;
    }
    // Area of the outline against the picture: a real court in view covers a fair share.
    let area = 0.5
        * (0..4)
            .map(|i| q[i].x * q[(i + 1) % 4].y - q[(i + 1) % 4].x * q[i].y)
            .sum::<f64>()
            .abs();
    if area < 0.03 * (map.width * map.height) as f64 {
        return None;
    }
    // A squashed outline has a corner that is nearly flat (or folded back).
    let angle = |a: Px, b: Px, c: Px| {
        let (u, v) = ((a.x - b.x, a.y - b.y), (c.x - b.x, c.y - b.y));
        ((u.0 * v.0 + u.1 * v.1) / (u.0.hypot(u.1) * v.0.hypot(v.1)))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    };
    if (0..4).any(|i| angle(q[(i + 3) % 4], q[i], q[(i + 1) % 4]) < 12.0) {
        return None;
    }
    Some(q)
}

/// How flat the camera looks at the court: the gap between the horizon and the court's far
/// end against the court's depth in the picture. A camera on a stand next to or above the
/// court gives ~0.1–2; tens means a court seen almost edge-on from far off, which is what a
/// handful of parallel lines near the real camera can be fitted as.
fn grazing(h: &Homography, q: &[Px]) -> f64 {
    // The horizon: picture points the floor reaches only at infinity (m6·x + m7·y + m8 = 0).
    let m = &h.m;
    let n = m[6].hypot(m[7]);
    if n < 1e-12 {
        return 0.0; // looking straight down: no horizon in the picture
    }
    let d: Vec<f64> = q
        .iter()
        .map(|p| ((m[6] * p.x + m[7] * p.y + m[8]) / n).abs())
        .collect();
    let (lo, hi) = d
        .iter()
        .fold((f64::MAX, 0f64), |(l, u), &v| (l.min(v), u.max(v)));
    if hi - lo < 1e-9 {
        return f64::MAX;
    }
    lo / (hi - lo)
}

/// Fast closed-form pinhole check on a court->image homography before scoring its lines:
/// an impossible aspect ratio (e.g. a 0.46 m alley mapped onto half the court) can never fit
/// a real camera in `plausible`, so filtering it early stops bogus strips from crowding out
/// the real court in `detect`.
fn pinhole_plausible(h: &Homography, width: usize, height: usize) -> bool {
    // Homography::fit maps image -> court, so invert or sample unit court vectors via unproject?
    // Even simpler and exact: unproject the 4 corners and check the projective aspect ratio via
    // Camera-compatible orthogonality on the inverse homography!
    let corners = [
        CourtPoint::new(0.0, 0.0),
        CourtPoint::new(6.1, 0.0),
        CourtPoint::new(6.1, 13.4),
        CourtPoint::new(0.0, 13.4),
    ];
    let Some(q) = corners
        .iter()
        .map(|c| h.unproject(*c))
        .collect::<Option<Vec<Px>>>()
    else {
        return false;
    };
    let Some(inv) = Homography::fit(
        &corners.map(|c| Px::new(c.x, c.y)),
        &q.iter()
            .map(|p| CourtPoint::new(p.x, p.y))
            .collect::<Vec<_>>(),
    ) else {
        return false;
    };
    let (cx, cy) = (width as f64 * 0.5, height as f64 * 0.5);
    let m = &inv.m;
    let h1 = [m[0] - cx * m[6], m[3] - cy * m[6], m[6]];
    let h2 = [m[1] - cx * m[7], m[4] - cy * m[7], m[7]];
    // Estimate f^2 from orthogonality (h1_xy·h2_xy / f^2 + h1_z·h2_z = 0) or equal norms.
    let dot_xy = h1[0] * h2[0] + h1[1] * h2[1];
    let zz = h1[2] * h2[2];
    let n1_xy = h1[0] * h1[0] + h1[1] * h1[1];
    let n2_xy = h2[0] * h2[0] + h2[1] * h2[1];
    let dz = h2[2] * h2[2] - h1[2] * h1[2];
    let f2_orth = (zz.abs() > 1e-12)
        .then(|| -dot_xy / zz)
        .filter(|&v| v > 0.0);
    let f2_norm = (dz.abs() > 1e-12)
        .then(|| (n1_xy - n2_xy) / dz)
        .filter(|&v| v > 0.0);
    let Some(f2) = f2_orth.or(f2_norm) else {
        // Overhead view (h1_z ≈ h2_z ≈ 0): norms in image px/m must match closely.
        if h1[2].hypot(h2[2]) < 1e-5 {
            let r = (n1_xy / n2_xy.max(1e-12)).sqrt();
            return (0.5..=2.0).contains(&r);
        }
        return false;
    };
    let side = width.max(height) as f64;
    let f = f2.sqrt();
    if !(0.18 * side..=4.5 * side).contains(&f) {
        return false;
    }
    let r1 = [h1[0] / f, h1[1] / f, h1[2]];
    let r2 = [h2[0] / f, h2[1] / f, h2[2]];
    let l1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let l2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt();
    if l1 < 1e-9 || l2 < 1e-9 {
        return false;
    }
    let ratio = l1 / l2;
    let cos_ang = (r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]).abs() / (l1 * l2);
    (0.55..=1.80).contains(&ratio) && cos_ang < 0.35
}

/// Share of the court lines in view that sit on a painted line (within `tol_px`), 0–1.
/// Zero for an outline no real camera could see (see `plausible`).
pub fn match_ratio(map: &LineMap, image: &[Px], court: &[CourtPoint], tol_px: f64) -> Option<f64> {
    if !plausible(map, image, court) {
        return Some(0.0);
    }
    let h = Homography::fit(image, court)?;
    let samples: Vec<Px> = line_samples(&h, map).into_iter().flatten().collect();
    if samples.len() < 20 {
        return None;
    }
    let hit = samples
        .iter()
        .filter(|p| map.distance(**p).is_some_and(|d| d <= tol_px))
        .count();
    Some(hit as f64 / samples.len() as f64)
}

#[derive(Clone, Debug)]
pub struct Refined {
    /// The same court points, moved onto the painted lines.
    pub image: Vec<Px>,
    pub match_before: f64,
    pub match_after: f64,
}

/// Nudges the calibration so its lines sit on the painted ones. Needs the points roughly
/// right (within a few tens of px); returns None when it can't do better.
pub fn refine(map: &LineMap, image: &[Px], court: &[CourtPoint]) -> Option<Refined> {
    let h0 = Homography::fit(image, court)?;
    let before = match_ratio(map, image, court, 3.0)?;
    let corners = [
        CourtPoint::new(0.0, 0.0),
        CourtPoint::new(6.1, 0.0),
        CourtPoint::new(6.1, 13.4),
        CourtPoint::new(0.0, 13.4),
    ];
    let start: Vec<Px> = corners
        .iter()
        .map(|c| h0.unproject(*c))
        .collect::<Option<_>>()?;
    let mut x: Vec<f64> = start.iter().flat_map(|p| [p.x, p.y]).collect();
    let homography = |x: &[f64]| {
        let px: Vec<Px> = (0..4).map(|i| Px::new(x[2 * i], x[2 * i + 1])).collect();
        Homography::fit(&px, &corners)
    };
    // Coarse to fine: a wide cap pulls lines in from afar, a tight one settles them.
    for cap in [30.0, 12.0, 5.0] {
        let n0 = line_samples(&h0, map).len();
        let residual = |x: &[f64]| -> Option<Vec<f64>> {
            let h = homography(x)?;
            let s = line_samples(&h, map);
            if s.len() != n0 {
                return None;
            }
            Some(
                s.into_iter()
                    .map(|p| p.and_then(|p| map.distance(p)).map_or(0.0, |d| d.min(cap)))
                    .collect(),
            )
        };
        if let Some((nx, _)) = levenberg_marquardt(x.clone(), residual, 30) {
            x = nx;
        }
    }
    let h = homography(&x)?;
    let moved: Vec<Px> = court
        .iter()
        .map(|c| h.unproject(*c))
        .collect::<Option<_>>()?;
    if !plausible(map, &moved, court) {
        return None;
    }
    let after = match_ratio(map, &moved, court, 3.0)?;
    (after > before).then_some(Refined {
        image: moved,
        match_before: before,
        match_after: after,
    })
}

/// A court found in a frame without help: court points and where they are in the picture.
#[derive(Clone, Debug)]
pub struct Detected {
    pub image: Vec<Px>,
    pub court: Vec<CourtPoint>,
    /// Share of the court lines in view that sit on painted ones, 0–1.
    pub matched: f64,
}

/// A straight line in the picture: unit normal and offset (n·p = rho).
#[derive(Clone, Copy, Debug)]
struct Line {
    n: (f64, f64),
    rho: f64,
}

impl Line {
    fn cross(&self, o: &Line) -> Option<Px> {
        let det = self.n.0 * o.n.1 - self.n.1 * o.n.0;
        if det.abs() < 0.2 {
            return None; // under ~12°: as good as parallel
        }
        Some(Px::new(
            (self.rho * o.n.1 - o.rho * self.n.1) / det,
            (self.n.0 * o.rho - o.n.0 * self.rho) / det,
        ))
    }
    fn dir(&self) -> (f64, f64) {
        (-self.n.1, self.n.0)
    }
}

impl LineMap {
    /// Half-width (px) of the band around a straight line that counts as on it: painted lines
    /// near the camera are several px thick, and lenses bend long lines a little.
    fn band(&self) -> f64 {
        (self.width.max(self.height) as f64 * 0.004).max(4.0)
    }

    /// The longest straight painted lines in the whole picture (at most `max`), strongest
    /// first. Progressive Hough: each line found is fitted to its pixels, and those pixels'
    /// votes are taken back before looking for the next, so a thick or slightly bent line
    /// comes out once rather than as several near-copies.
    fn lines(&self, max: usize) -> Vec<Line> {
        const NT: usize = 180;
        const BIN: f64 = 2.0;
        let rho_max = (self.width as f64).hypot(self.height as f64);
        let nb = (2.0 * rho_max / BIN).ceil() as usize + 1;
        let trig: Vec<(f64, f64)> = (0..NT)
            .map(|t| (t as f64).to_radians())
            .map(|a| (a.cos(), a.sin()))
            .collect();
        let mut pts: Vec<(f64, f64)> = vec![];
        for y in 0..self.height {
            for x in 0..self.width {
                if self.is_line(x, y) {
                    pts.push((x as f64, y as f64));
                }
            }
        }
        let bin = |p: (f64, f64), (c, s): (f64, f64)| -> usize {
            (((p.0 * c + p.1 * s + rho_max) / BIN) as usize).min(nb - 1)
        };
        let mut acc = vec![0i32; NT * nb];
        for &p in &pts {
            for (t, &cs) in trig.iter().enumerate() {
                acc[t * nb + bin(p, cs)] += 1;
            }
        }
        let band = self.band();
        // A line worth having runs a few percent of the picture.
        let min_votes = (self.width.max(self.height) as f64 * 0.05) as i32;
        let mut alive = vec![true; pts.len()];
        let mut out: Vec<Line> = vec![];
        let mut tries = 0;
        while out.len() < max && tries < max * 4 {
            tries += 1;
            let Some((i, &v)) = acc.iter().enumerate().max_by_key(|(_, v)| **v) else {
                break;
            };
            if v < min_votes {
                break;
            }
            let (t, b) = (i / nb, i % nb);
            let mut line = Line {
                n: trig[t],
                rho: (b as f64 + 0.5) * BIN - rho_max,
            };
            // Refit to the pixels near it, a few times (each fit sees more of a long line).
            for w in [band * 1.5, band, band] {
                let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut k) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for (j, &(x, y)) in pts.iter().enumerate() {
                    if alive[j] && (x * line.n.0 + y * line.n.1 - line.rho).abs() <= w {
                        sx += x;
                        sy += y;
                        sxx += x * x;
                        syy += y * y;
                        sxy += x * y;
                        k += 1.0;
                    }
                }
                if k < 8.0 {
                    break;
                }
                let (mx, my) = (sx / k, sy / k);
                let (cxx, cyy, cxy) = (sxx / k - mx * mx, syy / k - my * my, sxy / k - mx * my);
                let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                let n = (-angle.sin(), angle.cos());
                let n = if n.0 * line.n.0 + n.1 * line.n.1 < 0.0 {
                    (-n.0, -n.1)
                } else {
                    n
                };
                line = Line {
                    n,
                    rho: mx * n.0 + my * n.1,
                };
            }
            // Take back the votes of every pixel on it.
            let mut removed = 0;
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            let d = line.dir();
            for (j, &p) in pts.iter().enumerate() {
                if alive[j] && (p.0 * line.n.0 + p.1 * line.n.1 - line.rho).abs() <= band {
                    alive[j] = false;
                    removed += 1;
                    let along = p.0 * d.0 + p.1 * d.1;
                    lo = lo.min(along);
                    hi = hi.max(along);
                    for (tt, &cs) in trig.iter().enumerate() {
                        acc[tt * nb + bin(p, cs)] -= 1;
                    }
                }
            }
            if removed < min_votes / 2 {
                acc[i] = 0; // the peak was a mix of other lines' leftovers
                continue;
            }
            // A bent line can leave a second copy beside the first: same direction, close by
            // along the stretch where it's painted.
            let mid = (lo + hi) / 2.0;
            let centre = (
                line.n.0 * line.rho + d.0 * mid,
                line.n.1 * line.rho + d.1 * mid,
            );
            let copy = out.iter().any(|o| {
                (o.n.0 * line.n.0 + o.n.1 * line.n.1).abs() > 0.9985 // within ~3°
                    && (centre.0 * o.n.0 + centre.1 * o.n.1 - o.rho).abs() < 2.5 * band
            });
            if !copy {
                out.push(line);
            }
        }
        out
    }

    fn inside(&self, p: Px) -> bool {
        p.x >= 0.0 && p.y >= 0.0 && p.x < self.width as f64 && p.y < self.height as f64
    }

    /// How well a court mapped by `h` lies on the paint: picture length (px) of court line on
    /// paint, less a share of the length off it. Higher is better.
    fn score(&self, h: &Homography, per: usize, tol: f64, once: bool) -> f64 {
        let mut s = 0.0;
        // With `once`, a stretch of paint counts for one court line only: a court squashed so
        // that several of its lines lie on the same painted one earns nothing for the copies.
        let mut seen = std::collections::HashSet::new();
        let cell = 2.0 * tol;
        for (a, b) in court_segments() {
            let mut last: Option<Px> = None;
            for k in 0..=per {
                let f = k as f64 / per as f64;
                let p = h.unproject(CourtPoint::new(
                    a.x + (b.x - a.x) * f,
                    a.y + (b.y - a.y) * f,
                ));
                let p = p.filter(|p| self.inside(*p));
                if let (Some(p), Some(q)) = (p, last) {
                    let len = p.dist(q);
                    s += if self.distance(p).is_some_and(|d| d <= tol) {
                        if once && !seen.insert(((p.x / cell) as i64, (p.y / cell) as i64)) {
                            0.0
                        } else {
                            len
                        }
                    } else {
                        -0.7 * len
                    };
                }
                last = p;
            }
        }
        s
    }
}

/// Finds the court in a frame on its own: the strongest straight lines, every four of them
/// that box in a quadrilateral with painted corners, each matched against pairs of the
/// court's lengthwise and crosswise lines; the fit whose lines sit on the most paint (the
/// biggest court, usually the one nearest the camera) is refined and returned, its near
/// end as court y = 0 and left side as x = 0. None when nothing convincing is there.
pub fn detect_court(map: &LineMap) -> Option<Detected> {
    detect(map, false)
}

/// A second, wider look for when `detect_court` finds nothing believable (on a map made with
/// `LineMap::wide`): more lines, and a court's lines must each sit on paint of their own, so a
/// few strong lines near the camera can't pass for the whole court squashed onto them.
pub fn detect_court_wide(map: &LineMap) -> Option<Detected> {
    detect(map, true)
}

fn detect(map: &LineMap, wide: bool) -> Option<Detected> {
    let lines = map.lines(if wide { 32 } else { 24 });
    let n = lines.len();
    let debug = std::env::var_os("BA_DEBUG").is_some();
    if debug {
        eprintln!("lines: {n}");
        for l in &lines {
            eprintln!("  n=({:.3},{:.3}) rho={:.1}", l.n.0, l.n.1, l.rho);
        }
    }

    if n < 4 {
        return None;
    }
    // Painted crossings between every two lines.
    let mut crossing = vec![vec![None; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            if let Some(q) = lines[i].cross(&lines[j]).filter(|q| map.inside(*q)) {
                if map.painted_along(q, lines[i].dir()) && map.painted_along(q, lines[j].dir()) {
                    crossing[i][j] = Some(q);
                    crossing[j][i] = Some(q);
                }
            }
        }
    }
    // Pairs of lines that don't meet in a painted crossing (parallel on the floor).
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| crossing[i][j].is_none())
        .collect();
    let xs = [0.0, 0.46, 3.05, 5.64, 6.1];
    let ys = [0.0, 0.76, 4.72, 8.68, 12.64, 13.4];
    let ordered = |v: &[f64]| -> Vec<(f64, f64)> {
        let mut o = vec![];
        for i in 0..v.len() {
            for j in 0..v.len() {
                if i != j {
                    o.push((v[i], v[j]));
                }
            }
        }
        o
    };
    let (ox, oy) = (ordered(&xs), ordered(&ys));
    let tol = (map.width.max(map.height) as f64 * 0.003).max(3.0);
    // Leaders kept for the full check. The wide look keeps more: near a camera filming from
    // behind the court, strong lines can be fitted as a court seen side-on from far away (which
    // the camera check throws out), and those mustn't crowd out the real court.
    let keep = if wide { 160 } else { 40 };
    let mut best: Vec<(f64, Vec<Px>, Vec<CourtPoint>)> = vec![];
    for (pi, &(a, b)) in pairs.iter().enumerate() {
        for &(c, d) in &pairs[pi + 1..] {
            if a == c || a == d || b == c || b == d {
                continue;
            }
            let (Some(ac), Some(ad), Some(bc), Some(bd)) = (
                crossing[a][c],
                crossing[a][d],
                crossing[b][c],
                crossing[b][d],
            ) else {
                continue;
            };
            let img = [ac, ad, bc, bd];
            // (a, b) lengthwise and (c, d) crosswise, or the other way round.
            for swap in [false, true] {
                let (first, second) = if swap { (&oy, &ox) } else { (&ox, &oy) };
                for &(va, vb) in first {
                    for &(vc, vd) in second {
                        let pt = |u: f64, v: f64| {
                            if swap {
                                CourtPoint::new(v, u)
                            } else {
                                CourtPoint::new(u, v)
                            }
                        };
                        let court = [pt(va, vc), pt(va, vd), pt(vb, vc), pt(vb, vd)];
                        let Some(h) = Homography::fit(&img, &court) else {
                            continue;
                        };
                        let Some(q) = outline(map, &h) else {
                            continue;
                        };
                        if wide && grazing(&h, &q) > 4.0 {
                            continue;
                        }
                        if !pinhole_plausible(&h, map.width, map.height) {
                            continue;
                        }
                        let s = map.score(&h, 12, tol, wide);
                        if best.len() < keep || s > best.last().map_or(f64::MIN, |b| b.0) {
                            best.push((s, img.to_vec(), court.to_vec()));
                            best.sort_by(|x, y| y.0.total_cmp(&x.0));
                            best.truncate(keep);
                        }
                    }
                }
            }
        }
    }
    if debug {
        eprintln!("pairs: {} candidates kept: {}", pairs.len(), best.len());
    }
    // The leaders, checked properly: a camera could see them, and refined onto the paint.
    let mut found: Option<(f64, Vec<Px>, Vec<CourtPoint>)> = None;
    for (s0, img, court) in best {
        if !plausible(map, &img, &court) {
            if debug {
                eprintln!("  implausible {s0:.0} {court:?}");
            }
            continue;
        }
        let img = refine(map, &img, &court).map_or(img, |r| r.image);
        let Some(h) = Homography::fit(&img, &court) else {
            continue;
        };
        let s = map.score(&h, 40, tol, wide);
        if debug {
            eprintln!(
                "  cand {s0:.0} -> {s:.0} {:?}",
                court.iter().map(|c| (c.x, c.y)).collect::<Vec<_>>()
            );
        }
        if found.as_ref().is_none_or(|f| s > f.0) {
            found = Some((s, img, court));
        }
    }
    let (_, img, mut court) = found?;
    // Near end as y = 0, left side as x = 0 (the court looks the same either way round).
    let h = Homography::fit(&img, &court)?;
    let near0 = h.unproject(CourtPoint::new(3.05, 0.0))?;
    let near1 = h.unproject(CourtPoint::new(3.05, 13.4))?;
    if near1.y > near0.y {
        court = court
            .iter()
            .map(|c| CourtPoint::new(6.1 - c.x, 13.4 - c.y))
            .collect();
    }
    let h = Homography::fit(&img, &court)?;
    let (l, r) = (
        h.unproject(CourtPoint::new(0.0, 0.0))?,
        h.unproject(CourtPoint::new(6.1, 0.0))?,
    );
    if l.x > r.x {
        court = court
            .iter()
            .map(|c| CourtPoint::new(6.1 - c.x, c.y))
            .collect();
    }
    let matched = match_ratio(map, &img, &court, 3.0)?;
    if debug {
        eprintln!("matched {matched:.3}");
    }
    (matched >= 0.4).then_some(Detected {
        image: img,
        court,
        matched,
    })
}

/// The court in a colour frame (`channels` 3 or 4), as the app looks for it. `wide` is the
/// second look (`LineMap::wide`, `detect_court_wide`) for a video where the first found no
/// court on any frame. Black bars around the picture (a landscape video posted inside a
/// portrait frame) are left out; points come back in the whole frame's pixels. A court whose
/// net would stand where the picture shows none is no court (see `net_seen`).
pub fn find_court(
    px: &[u8],
    channels: usize,
    width: usize,
    height: usize,
    wide: bool,
) -> Option<Detected> {
    let luma = luma_of(px, channels, width, height)?;
    let (x0, y0, w, h) = content_rect(&luma, width, height);
    let cropped;
    // A cropped picture this small is blown up to about the size the finder is tuned for.
    let k = if (w, h) == (width, height) {
        1
    } else {
        (1400 / w.max(h)).clamp(1, 3)
    };
    let (px, luma, w, h) = if (w, h) == (width, height) {
        (px, luma, w, h)
    } else {
        cropped = enlarge(
            &crop(px, channels, width, (x0, y0, w, h)),
            channels,
            w,
            h,
            k,
        );
        let (w, h) = (w * k, h * k);
        let l = luma_of(&cropped, channels, w, h)?;
        (&cropped[..], l, w, h)
    };
    let mut d = if wide {
        detect_court_wide(&LineMap::wide(px, channels, w, h)?)?
    } else {
        detect_court(&LineMap::from_colour(px, channels, w, h, false)?.0)?
    };
    // A court built from a sliver at the picture's edge (a caption, a corner of the next
    // court) has its net out of the picture; every video worth analysing shows the net.
    // (A portrait crop may show only part of its width.)
    let hm = Homography::fit(&d.image, &d.court)?;
    let net_in_view = (0..=20).any(|k| {
        hm.unproject(CourtPoint::new(6.1 * f64::from(k) / 20.0, 6.7))
            .is_some_and(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < w as f64 && p.y < h as f64)
    });
    if !net_in_view {
        return None;
    }
    let net = net_seen(&luma, w, h, &d);
    if debug_on() {
        eprintln!("net {net:?} crop {:?}", (x0, y0, w, h));
    }
    if net.is_none_or(|n| n < 0.5) {
        return None;
    }
    let k = k as f64;
    for p in &mut d.image {
        // Pixel centres: a px of the enlarged picture is 1/k of an original one.
        p.x = (p.x + 0.5) / k - 0.5 + x0 as f64;
        p.y = (p.y + 0.5) / k - 0.5 + y0 as f64;
    }
    Some(d)
}

/// The part of the frame holding the video: without black bars along two opposite sides (a
/// 16:9 video posted in a 9:16 frame, often with captions on the bars). x, y, width, height;
/// the whole frame when there are none.
pub fn content_rect(luma: &[u8], width: usize, height: usize) -> (usize, usize, usize, usize) {
    // A bar line is nearly all black; a caption on it leaves most of it black still.
    let dark = |it: &mut dyn Iterator<Item = u8>, n: usize| {
        it.filter(|&l| l < 28).count() as f64 >= 0.7 * n as f64
    };
    let rows: Vec<bool> = (0..height)
        .map(|y| dark(&mut luma[y * width..(y + 1) * width].iter().copied(), width))
        .collect();
    let cols: Vec<bool> = (0..width)
        .map(|x| dark(&mut (0..height).map(|y| luma[y * width + x]), height))
        .collect();
    // The longest run of picture lines, kept only when bars on both sides take a fair share.
    let span = |bar: &[bool]| -> (usize, usize) {
        let n = bar.len();
        let (mut best, mut start) = ((0, n), None);
        let mut run = (0, 0);
        for (i, &b) in bar.iter().chain([true].iter()).enumerate() {
            match (b, start) {
                (false, None) => start = Some(i),
                (true, Some(s)) => {
                    if i - s > run.1 - run.0 {
                        run = (s, i);
                    }
                    start = None;
                }
                _ => {}
            }
        }
        let min_bar = (n as f64 * 0.04) as usize;
        if run.1 > run.0 && run.0 >= min_bar && n - run.1 >= min_bar && run.1 - run.0 >= n / 4 {
            best = run;
        }
        best
    };
    let (y0, y1) = span(&rows);
    let (x0, x1) = span(&cols);
    (x0, y0, x1 - x0, y1 - y0)
}

/// `px` (w × h) blown up k times, bilinear.
fn enlarge(px: &[u8], channels: usize, w: usize, h: usize, k: usize) -> Vec<u8> {
    if k == 1 {
        return px.to_vec();
    }
    let (nw, nh) = (w * k, h * k);
    let mut out = vec![0u8; nw * nh * channels];
    for y in 0..nh {
        let fy = ((y as f64 + 0.5) / k as f64 - 0.5).clamp(0.0, (h - 1) as f64);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..nw {
            let fx = ((x as f64 + 0.5) / k as f64 - 0.5).clamp(0.0, (w - 1) as f64);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..channels {
                let at = |xx: usize, yy: usize| f64::from(px[(yy * w + xx) * channels + c]);
                let v = (at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty)
                    + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty;
                out[(y * nw + x) * channels + c] = v.round() as u8;
            }
        }
    }
    out
}

fn crop(px: &[u8], channels: usize, width: usize, r: (usize, usize, usize, usize)) -> Vec<u8> {
    let (x0, y0, w, h) = r;
    let mut out = Vec::with_capacity(w * h * channels);
    for y in y0..y0 + h {
        let row = (y * width + x0) * channels;
        out.extend_from_slice(&px[row..row + w * channels]);
    }
    out
}

fn debug_on() -> bool {
    std::env::var_os("BA_DEBUG").is_some()
}

fn luma_of(px: &[u8], channels: usize, width: usize, height: usize) -> Option<Vec<u8>> {
    (px.len() == width * height * channels && channels >= 3).then(|| {
        px.chunks_exact(channels)
            .map(|c| {
                ((77 * u32::from(c[0]) + 150 * u32::from(c[1]) + 29 * u32::from(c[2])) >> 8) as u8
            })
            .collect()
    })
}

/// Share (0–1) of the net's top tape, where a camera fitted to this court would see it, that
/// shows as a thin bright line; None when too little of it would be in the picture to tell.
/// A court fitted half a court off (its far end on the real net, say) puts the tape where
/// there is none: the painted lines alone can't tell those apart, the net can.
pub fn net_seen(luma: &[u8], width: usize, height: usize, d: &Detected) -> Option<f64> {
    if luma.len() != width * height {
        return None;
    }
    let cam = Camera::fit(&d.image, &d.court, width as f64, height as f64)?;
    let s = (width.min(height) as f64 / 1080.0).max(0.3);
    // The tape is ~1.52 m up in the middle and 1.55 m at the posts; a camera fitted with the
    // principal point at the centre (a cropped video's isn't) can be a little off.
    let reach = (14.0 * s).round() as i64;
    let contrast = 18.0;
    let at = |x: i64, y: i64| f64::from(luma[y as usize * width + x as usize]);
    let (mut seen, mut total) = (0, 0);
    for k in 0..=40 {
        let x = 0.3 + 5.5 * f64::from(k) / 40.0;
        let Some(p) = cam.project([x, 6.7, 1.52]) else {
            continue;
        };
        let (px, py) = (p.x.round() as i64, p.y.round() as i64);
        let margin = (12.0 * s) as i64 + reach;
        if px < 0 || px >= width as i64 || py < margin || py >= height as i64 - margin {
            continue;
        }
        total += 1;
        let bright = (-reach..=reach).any(|dy| {
            let y = py + dy;
            let l = at(px, y);
            [2.0, 4.0, 7.0].iter().any(|&t| {
                let t = (t * s).round().max(2.0) as i64;
                l - at(px, y - t) > contrast && l - at(px, y + t) > contrast
            })
        });
        if bright {
            seen += 1;
        }
    }
    (total >= 12).then(|| f64::from(seen) / f64::from(total))
}

/// Of courts found in several frames of one video, the one most of them agree on: a camera
/// on a stand sees the same court throughout, while a frame where someone stands in front of
/// the lens can fit the court somewhere wrong. Courts agree when their net and short service
/// lines land within ~1.5 % of the picture of each other. Returns the index of the best fit in
/// the biggest group (ties: the better-matched group) and how many agree with it, None for an
/// empty list.
pub fn agreed_court(found: &[Detected], width: usize, height: usize) -> Option<(usize, usize)> {
    let marks = [
        CourtPoint::new(0.0, 6.7),
        CourtPoint::new(3.05, 6.7),
        CourtPoint::new(6.1, 6.7),
        CourtPoint::new(3.05, 4.72),
        CourtPoint::new(3.05, 8.68),
    ];
    let placed: Vec<Option<Vec<Px>>> = found
        .iter()
        .map(|d| {
            let h = Homography::fit(&d.image, &d.court)?;
            marks.iter().map(|m| h.unproject(*m)).collect()
        })
        .collect();
    let tol = (width as f64).hypot(height as f64) * 0.015;
    let close = |a: &[Px], b: &[Px]| a.iter().zip(b).all(|(p, q)| p.dist(*q) <= tol);
    let mut best: Option<(usize, f64, usize)> = None; // (group size, group match, index)
    for a in &placed {
        let Some(a) = a else { continue };
        let group: Vec<usize> = placed
            .iter()
            .enumerate()
            .filter(|(_, b)| b.as_ref().is_some_and(|b| close(a, b)))
            .map(|(j, _)| j)
            .collect();
        let total: f64 = group.iter().map(|&j| found[j].matched).sum();
        let top = *group
            .iter()
            .max_by(|&&x, &&y| found[x].matched.total_cmp(&found[y].matched))?;
        if best.is_none_or(|(n, m, _)| group.len() > n || group.len() == n && total > m) {
            best = Some((group.len(), total, top));
        }
    }
    best.map(|b| (b.2, b.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic frame: grey floor with the court's lines drawn 3 px wide by a known homography.
    fn frame(h: &Homography, w: usize, ht: usize) -> Vec<u8> {
        let mut img = vec![120u8; w * ht];
        for (a, b) in court_segments() {
            for k in 0..=2000 {
                let f = k as f64 / 2000.0;
                if let Some(p) = h.unproject(CourtPoint::new(
                    a.x + (b.x - a.x) * f,
                    a.y + (b.y - a.y) * f,
                )) {
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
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

    #[test]
    fn finds_the_court_on_its_own() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let truth_px = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(600.0, 180.0),
            Px::new(330.0, 180.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let (w, h) = (960, 600);
        let map = LineMap::new(&frame(&truth, w, h), w, h).unwrap();
        let d = detect_court(&map).expect("found");
        let found = Homography::fit(&d.image, &d.court).unwrap();
        for (c, t) in corners.iter().zip(&truth_px) {
            let p = found.unproject(*c).unwrap();
            assert!(p.dist(*t) < 4.0, "{c:?}: {p:?} vs {t:?}");
        }
        assert!(d.matched > 0.8, "{}", d.matched);
    }

    /// The court as a colour frame in a hall: green floor below, blue wall above with bright
    /// white rails and roof trusses (thin, straight and brighter than around them, like the
    /// painted lines), and the court's white lines painted on the floor. Near baseline cut
    /// off at the bottom, as from a camera standing just behind it.
    fn hall(h: &Homography, w: usize, ht: usize) -> Vec<u8> {
        let grey = frame(h, w, ht);
        let horizon = ht / 3;
        let mut rgb = vec![0u8; w * ht * 3];
        for y in 0..ht {
            for x in 0..w {
                let i = y * w + x;
                let c = if grey[i] > 200 && y > horizon {
                    [235, 240, 235]
                } else if y > horizon {
                    [40, 130, 90]
                } else if y % 37 < 2 || (x + y / 3) % 61 < 2 {
                    [230, 235, 240]
                } else {
                    [30, 50, 160]
                };
                rgb[3 * i..3 * i + 3].copy_from_slice(&c);
            }
        }
        rgb
    }

    #[test]
    fn finds_the_court_in_a_hall_not_on_the_walls() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        // Near corners below the picture (y > 600).
        let truth_px = [
            Px::new(-60.0, 700.0),
            Px::new(1020.0, 700.0),
            Px::new(640.0, 230.0),
            Px::new(320.0, 230.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let (w, h) = (960, 600);
        let rgb = hall(&truth, w, h);
        // Brightness alone takes the wall's rails and trusses for lines too.
        let map = LineMap::from_rgb(&rgb, w, h).expect("floor colour");
        let d = detect_court(&map).expect("found");
        let found = Homography::fit(&d.image, &d.court).unwrap();
        for c in [
            CourtPoint::new(3.05, 4.72),
            CourtPoint::new(0.0, 6.7),
            CourtPoint::new(6.1, 6.7),
            CourtPoint::new(0.46, 0.76),
        ] {
            let (p, t) = (found.unproject(c).unwrap(), truth.unproject(c).unwrap());
            assert!(p.dist(t) < 4.0, "{c:?}: {p:?} vs {t:?}");
        }
        // No line pixels on the wall.
        let wall_lines = (0..w * (h / 3))
            .filter(|&i| map.is_line(i % w, i / w))
            .count();
        assert_eq!(wall_lines, 0);
    }

    /// A plain hall (no rails on the wall) with the court, and with the net's top tape where
    /// a camera seeing the court this way would see it, if `net`.
    fn hall_with_net(h: &Homography, w: usize, ht: usize, net: bool) -> Vec<u8> {
        let grey = frame(h, w, ht);
        let horizon = ht / 3;
        let mut rgb = vec![0u8; w * ht * 3];
        for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let c = if i / w <= horizon {
                [30, 50, 160]
            } else if grey[i] > 200 {
                [235, 240, 235]
            } else {
                [40, 130, 90]
            };
            px.copy_from_slice(&c);
        }
        if net {
            let corners = [
                CourtPoint::new(0.0, 0.0),
                CourtPoint::new(6.1, 0.0),
                CourtPoint::new(6.1, 13.4),
                CourtPoint::new(0.0, 13.4),
            ];
            let img: Vec<Px> = corners.iter().map(|c| h.unproject(*c).unwrap()).collect();
            let cam = Camera::fit(&img, &corners, w as f64, ht as f64).unwrap();
            for k in 0..=2000 {
                let p = cam
                    .project([6.1 * f64::from(k) / 2000.0, 6.7, 1.52])
                    .unwrap();
                for dy in -1..=1 {
                    let (x, y) = (p.x.round() as i64, p.y.round() as i64 + dy);
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < ht {
                        let i = (y as usize * w + x as usize) * 3;
                        rgb[i..i + 3].copy_from_slice(&[245, 245, 245]);
                    }
                }
            }
        }
        rgb
    }

    fn near_corners_cut() -> Homography {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let px = [
            Px::new(-60.0, 700.0),
            Px::new(1020.0, 700.0),
            Px::new(640.0, 230.0),
            Px::new(320.0, 230.0),
        ];
        Homography::fit(&px, &corners).unwrap()
    }

    #[test]
    fn a_court_with_no_net_where_its_net_would_be_is_thrown_out() {
        let truth = near_corners_cut();
        let (w, h) = (960, 600);
        let with = find_court(&hall_with_net(&truth, w, h, true), 3, w, h, false);
        assert!(with.is_some());
        assert!(find_court(&hall_with_net(&truth, w, h, false), 3, w, h, false).is_none());
    }

    #[test]
    fn black_bars_around_the_video_are_left_out() {
        // A 960 × 600 picture in the middle of a 960 × 1500 portrait frame, captions on the bars.
        let truth = near_corners_cut();
        let (w, ph, fh, top) = (960usize, 600usize, 1500usize, 450usize);
        let pic = hall_with_net(&truth, w, ph, true);
        let mut rgb = vec![0u8; w * fh * 3];
        rgb[top * w * 3..(top + ph) * w * 3].copy_from_slice(&pic);
        for y in (150..230).chain(1200..1260) {
            for x in (200..760).filter(|x| x % 23 < 9) {
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[250, 250, 250]);
            }
        }
        let luma = luma_of(&rgb, 3, w, fh).unwrap();
        assert_eq!(content_rect(&luma, w, fh), (0, top, w, ph));
        let d = find_court(&rgb, 3, w, fh, false).expect("found");
        let found = Homography::fit(&d.image, &d.court).unwrap();
        for c in [
            CourtPoint::new(3.05, 4.72),
            CourtPoint::new(0.0, 6.7),
            CourtPoint::new(6.1, 6.7),
        ] {
            let t = truth.unproject(c).unwrap();
            let p = found.unproject(c).unwrap();
            assert!(
                p.dist(Px::new(t.x, t.y + top as f64)) < 4.0,
                "{c:?}: {p:?} vs {t:?}"
            );
        }
        // A frame without bars is left whole.
        let luma = luma_of(&pic, 3, w, ph).unwrap();
        assert_eq!(content_rect(&luma, w, ph), (0, 0, w, ph));
    }

    #[test]
    fn most_frames_decide_the_court() {
        let corners = vec![
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let at = |dx: f64, m: f64| Detected {
            image: vec![
                Px::new(150.0 + dx, 560.0),
                Px::new(810.0 + dx, 560.0),
                Px::new(600.0 + dx, 180.0),
                Px::new(330.0 + dx, 180.0),
            ],
            court: corners.clone(),
            matched: m,
        };
        // Three frames agree (within a px or two); one, matched best, is elsewhere.
        let found = [at(0.0, 0.7), at(300.0, 0.9), at(1.5, 0.75), at(-1.0, 0.72)];
        assert_eq!(agreed_court(&found, 960, 600), Some((2, 3)));
        assert_eq!(agreed_court(&[], 960, 600), None);
    }

    #[test]
    fn plain_floor_has_no_court() {
        let (w, h) = (480, 300);
        let map = LineMap::new(&vec![120u8; w * h], w, h).unwrap();
        assert!(detect_court(&map).is_none());
    }

    #[test]
    fn a_rough_tap_snaps_to_where_lines_cross() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let truth_px = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(600.0, 180.0),
            Px::new(330.0, 180.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let (w, h) = (960, 600);
        let map = LineMap::new(&frame(&truth, w, h), w, h).unwrap();
        // The near-left outer corner, tapped ~12 px off.
        let s = map
            .snap_crossing(Px::new(140.0, 550.0), 30.0)
            .expect("snapped");
        assert!(s.dist(Px::new(150.0, 560.0)) < 2.5, "{s:?}");
        // The T where the centre line meets the near short service line.
        let t = truth.unproject(CourtPoint::new(3.05, 6.7 - 1.98)).unwrap();
        let s = map
            .snap_crossing(Px::new(t.x + 9.0, t.y - 8.0), 30.0)
            .expect("snapped T");
        assert!(s.dist(t) < 2.5, "{s:?} vs {t:?}");
        // Plain floor: nothing to snap to.
        assert!(map.snap_crossing(Px::new(480.0, 40.0), 30.0).is_none());
    }

    #[test]
    fn rough_points_are_pulled_onto_the_lines() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let truth_px = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(600.0, 180.0),
            Px::new(330.0, 180.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let (w, h) = (960, 600);
        let map = LineMap::new(&frame(&truth, w, h), w, h).unwrap();
        // Points off by up to ~15 px.
        let rough = [
            Px::new(162.0, 552.0),
            Px::new(800.0, 571.0),
            Px::new(611.0, 172.0),
            Px::new(322.0, 189.0),
        ];
        let r = refine(&map, &rough, &corners).expect("refined");
        assert!(
            r.match_after > 0.9 && r.match_after > r.match_before + 0.3,
            "{} -> {}",
            r.match_before,
            r.match_after
        );
        for (p, t) in r.image.iter().zip(truth_px) {
            assert!(p.dist(t) < 3.0, "{p:?} vs {t:?}");
        }
    }

    #[test]
    fn a_court_squashed_onto_one_line_is_not_plausible() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let truth_px = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(600.0, 180.0),
            Px::new(330.0, 180.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let map = LineMap::new(&frame(&truth, 960, 600), 960, 600).unwrap();
        assert!(plausible(&map, &truth_px, &corners));
        let sliver = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(805.0, 548.0),
            Px::new(155.0, 549.0),
        ];
        assert!(!plausible(&map, &sliver, &corners));
        assert_eq!(match_ratio(&map, &sliver, &corners, 3.0), Some(0.0));
    }

    #[test]
    fn match_ratio_is_high_only_when_lines_line_up() {
        let corners = [
            CourtPoint::new(0.0, 0.0),
            CourtPoint::new(6.1, 0.0),
            CourtPoint::new(6.1, 13.4),
            CourtPoint::new(0.0, 13.4),
        ];
        let truth_px = [
            Px::new(150.0, 560.0),
            Px::new(810.0, 560.0),
            Px::new(600.0, 180.0),
            Px::new(330.0, 180.0),
        ];
        let truth = Homography::fit(&truth_px, &corners).unwrap();
        let map = LineMap::new(&frame(&truth, 960, 600), 960, 600).unwrap();
        assert!(match_ratio(&map, &truth_px, &corners, 3.0).unwrap() > 0.95);
        // Skewed, not slid: sliding along a line keeps it on itself.
        let off: Vec<Px> = truth_px
            .iter()
            .enumerate()
            .map(|(i, p)| {
                Px::new(
                    p.x + [25.0, -20.0, 18.0, -22.0][i],
                    p.y + [15.0, -18.0, -12.0, 20.0][i],
                )
            })
            .collect();
        assert!(match_ratio(&map, &off, &corners, 3.0).unwrap() < 0.4);
    }

    #[test]
    fn finds_the_court_on_a_bright_washed_out_floor_and_rejects_alley_stretch() {
        let truth = near_corners_cut();
        let (w, h) = (960, 600);
        let grey = frame(&truth, w, h);
        let horizon = h / 3;
        let mut rgb = vec![0u8; w * h * 3];
        // Bright washed-out mint-green floor (luma ~195) with slightly tinted white lines (~236).
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let c = if y <= horizon {
                    [40, 60, 90]
                } else if grey[i] > 200 {
                    [232, 240, 234]
                } else {
                    [170, 212, 185]
                };
                rgb[3 * i..3 * i + 3].copy_from_slice(&c);
            }
        }
        let map = LineMap::from_rgb(&rgb, w, h).expect("bright floor");
        let d = detect_court(&map).expect("found on bright floor");
        assert!(d.matched > 0.75, "matched {}", d.matched);

        // A 0.46 m alley stretched onto half the court (3.05 m) fails `pinhole_plausible`.
        let alley_court = [
            CourtPoint::new(0.0, 0.76),
            CourtPoint::new(3.05, 0.76),
            CourtPoint::new(3.05, 8.68),
            CourtPoint::new(0.0, 8.68),
        ];
        let real_alley_px: Vec<Px> = [
            CourtPoint::new(0.0, 0.76),
            CourtPoint::new(0.46, 0.76),
            CourtPoint::new(0.46, 8.68),
            CourtPoint::new(0.0, 8.68),
        ]
        .iter()
        .map(|c| truth.unproject(*c).unwrap())
        .collect();
        let stretched = Homography::fit(&real_alley_px, &alley_court).unwrap();
        assert!(!pinhole_plausible(&stretched, w, h));
        assert!(pinhole_plausible(&truth, w, h));
    }
}
