//! Shuttle speed from a single fixed camera.
//!
//! 1. `Camera::fit`: a full pinhole camera (focal length, rotation, position) from the
//!    court calibration points, so a point in the air can be projected, not just the floor.
//! 2. `Spotter`: per frame, the shuttle is a small blob that differs from both the previous
//!    and the next frame (three-frame difference). Player boxes are masked out.
//! 3. `link`: blobs are chained into image tracks with a constant-acceleration prediction.
//! 4. `fit_flight`: each smooth track is fitted with a 3D flight under gravity and quadratic
//!    air drag (terminal velocity ≈ 6.7 m/s). Gravity and drag fix the metric scale that a
//!    single camera cannot see on its own.
//! 5. `shots`: each flight is flown backwards to the player it came from; the speed there is
//!    the shot's speed off the racket. A shuttle loses most of its speed within a few tenths
//!    of a second, so this is an estimate, sharper when the track starts close to the hit.

pub mod landing;

use crate::court::{CourtPoint, Px};
use serde::{Deserialize, Serialize};

const G: f64 = 9.81;

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn norm3(a: V3) -> f64 {
    norm(a)
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rotation matrix (row-major) from an axis-angle vector.
fn rodrigues(r: V3) -> [V3; 3] {
    let th = norm(r);
    if th < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let k = scale(r, 1.0 / th);
    let (s, c) = th.sin_cos();
    let v = 1.0 - c;
    [
        [
            c + k[0] * k[0] * v,
            k[0] * k[1] * v - k[2] * s,
            k[0] * k[2] * v + k[1] * s,
        ],
        [
            k[1] * k[0] * v + k[2] * s,
            c + k[1] * k[1] * v,
            k[1] * k[2] * v - k[0] * s,
        ],
        [
            k[2] * k[0] * v - k[1] * s,
            k[2] * k[1] * v + k[0] * s,
            c + k[2] * k[2] * v,
        ],
    ]
}

/// Axis-angle vector from a rotation matrix.
fn axis_angle(m: &[V3; 3]) -> V3 {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let th = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    if th < 1e-9 {
        return [0.0; 3];
    }
    let w = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let s = 2.0 * th.sin();
    if s.abs() < 1e-6 {
        // Near 180°: axis from the diagonal.
        let a = [
            ((m[0][0] + 1.0) / 2.0).max(0.0).sqrt(),
            ((m[1][1] + 1.0) / 2.0).max(0.0).sqrt().copysign(m[0][1]),
            ((m[2][2] + 1.0) / 2.0).max(0.0).sqrt().copysign(m[0][2]),
        ];
        return scale(a, th / norm(a).max(1e-12));
    }
    scale(w, th / s)
}

fn mat_vec(m: &[V3; 3], v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
fn mat_t_vec(m: &[V3; 3], v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Solves `a x = b` (n×n, row-major) by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))?;
        if a[p * n + c].abs() < 1e-14 {
            return None;
        }
        if p != c {
            for k in 0..n {
                a.swap(p * n + k, c * n + k);
            }
            b.swap(p, c);
        }
        for r in c + 1..n {
            let f = a[r * n + c] / a[c * n + c];
            for k in c..n {
                a[r * n + k] -= f * a[c * n + k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r * n + r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Levenberg–Marquardt on a residual function with a forward-difference Jacobian.
/// Returns the parameters and the final sum of squares.
pub(crate) fn levenberg_marquardt(
    mut x: Vec<f64>,
    f: impl Fn(&[f64]) -> Option<Vec<f64>>,
    iters: usize,
) -> Option<(Vec<f64>, f64)> {
    let n = x.len();
    let mut r = f(&x)?;
    let mut cost: f64 = r.iter().map(|v| v * v).sum();
    let mut lambda = 1e-2;
    for _ in 0..iters {
        let m = r.len();
        let mut jac = vec![0.0; m * n];
        for i in 0..n {
            let h = 1e-5 * x[i].abs().max(1.0);
            let mut xp = x.clone();
            xp[i] += h;
            let rp = f(&xp)?;
            for k in 0..m {
                jac[k * n + i] = (rp[k] - r[k]) / h;
            }
        }
        let mut jtj = vec![0.0; n * n];
        let mut jtr = vec![0.0; n];
        for k in 0..m {
            for i in 0..n {
                jtr[i] += jac[k * n + i] * r[k];
                for j in 0..n {
                    jtj[i * n + j] += jac[k * n + i] * jac[k * n + j];
                }
            }
        }
        let mut improved = false;
        while lambda < 1e9 {
            let mut a = jtj.clone();
            for i in 0..n {
                a[i * n + i] += lambda * (jtj[i * n + i] + 1e-9);
            }
            let Some(step) = solve(a, jtr.iter().map(|v| -v).collect(), n) else {
                lambda *= 4.0;
                continue;
            };
            let xn: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            if let Some(rn) = f(&xn) {
                let cn: f64 = rn.iter().map(|v| v * v).sum();
                if cn < cost {
                    let small = step.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-7;
                    x = xn;
                    r = rn;
                    cost = cn;
                    lambda = (lambda / 3.0).max(1e-9);
                    improved = !small;
                    break;
                }
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    Some((x, cost))
}

/// Pinhole camera, court frame -> image px. World: court metres with z up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub focal_px: f64,
    pub cx: f64,
    pub cy: f64,
    /// World -> camera rotation (row-major).
    pub rot: [V3; 3],
    /// World -> camera translation.
    pub trans: V3,
    /// RMS reprojection error of the calibration points (px).
    pub rms_px: f64,
}

impl Camera {
    fn from_params(p: &[f64], cx: f64, cy: f64) -> Self {
        Self {
            focal_px: p[0],
            cx,
            cy,
            rot: rodrigues([p[1], p[2], p[3]]),
            trans: [p[4], p[5], p[6]],
            rms_px: 0.0,
        }
    }

    /// Image px of a court-frame point, `None` behind (or almost at) the camera.
    pub fn project(&self, p: V3) -> Option<Px> {
        let c = add(mat_vec(&self.rot, p), self.trans);
        (c[2] > 0.05 && c[0].is_finite() && c[1].is_finite() && c[2].is_finite()).then(|| {
            Px::new(
                self.cx + self.focal_px * c[0] / c[2],
                self.cy + self.focal_px * c[1] / c[2],
            )
        })
    }

    /// Camera position in the court frame.
    pub fn centre(&self) -> V3 {
        scale(mat_t_vec(&self.rot, self.trans), -1.0)
    }

    /// Unit direction (court frame) of the ray through image px `p`.
    pub fn ray(&self, p: Px) -> V3 {
        let d = mat_t_vec(
            &self.rot,
            [
                (p.x - self.cx) / self.focal_px,
                (p.y - self.cy) / self.focal_px,
                1.0,
            ],
        );
        scale(d, 1.0 / norm(d))
    }

    /// Fits focal length and pose to floor points (court z = 0), principal point at the frame
    /// centre, no lens distortion. Needs >= 4 points that are not all on one line.
    pub fn fit(image: &[Px], court: &[CourtPoint], width: f64, height: f64) -> Option<Self> {
        if image.len() < 4 || image.len() != court.len() {
            return None;
        }
        let (cx, cy) = (width / 2.0, height / 2.0);
        // World -> image homography (court -> px).
        let hom = crate::court::Homography::fit(
            &court.iter().map(|c| Px::new(c.x, c.y)).collect::<Vec<_>>(),
            &image
                .iter()
                .map(|p| CourtPoint::new(p.x, p.y))
                .collect::<Vec<_>>(),
        )?;
        let h = hom.m;
        let residual = |p: &[f64]| -> Option<Vec<f64>> {
            if p[0] < 50.0 {
                return None;
            }
            let cam = Self::from_params(p, cx, cy);
            let mut out = Vec::with_capacity(image.len() * 2);
            for (px, c) in image.iter().zip(court) {
                let q = cam.project([c.x, c.y, 0.0])?;
                out.push(q.x - px.x);
                out.push(q.y - px.y);
            }
            Some(out)
        };
        let mut best: Option<(Vec<f64>, f64)> = None;
        let mut f = 300.0;
        while f < 5000.0 {
            if let Some(init) = pose_from_homography(&h, f, cx, cy) {
                if let Some((p, cost)) = levenberg_marquardt(init, residual, 60) {
                    if best.as_ref().is_none_or(|b| cost < b.1) {
                        best = Some((p, cost));
                    }
                }
            }
            f *= 1.25;
        }
        let (p, cost) = best?;
        let mut cam = Self::from_params(&p, cx, cy);
        cam.rms_px = (cost / image.len() as f64).sqrt();
        // The camera must be above the floor and the focal length believable.
        (cam.centre()[2] > 0.0 && (150.0..20000.0).contains(&cam.focal_px)).then_some(cam)
    }
}

/// Initial pose for focal length `f` from a court -> image homography: K⁻¹H = λ[r1 r2 t].
fn pose_from_homography(h: &[f64; 9], f: f64, cx: f64, cy: f64) -> Option<Vec<f64>> {
    let col = |j: usize| -> V3 {
        [
            (h[j] - cx * h[6 + j]) / f,
            (h[3 + j] - cy * h[6 + j]) / f,
            h[6 + j],
        ]
    };
    let (m1, m2, m3) = (col(0), col(1), col(2));
    let mut lambda = 2.0 / (norm(m1) + norm(m2));
    if !lambda.is_finite() {
        return None;
    }
    // The court must be in front of the camera.
    if m3[2] * lambda < 0.0 {
        lambda = -lambda;
    }
    let r1 = scale(m1, 1.0 / norm(m1) * lambda.signum());
    let r2 = sub(scale(m2, lambda), scale(r1, dot(r1, scale(m2, lambda))));
    let r2 = scale(r2, 1.0 / norm(r2));
    let r3 = cross(r1, r2);
    // Rows of R are the camera axes in world coordinates: R = [r1 r2 r3] as columns.
    let rot = [
        [r1[0], r2[0], r3[0]],
        [r1[1], r2[1], r3[1]],
        [r1[2], r2[2], r3[2]],
    ];
    let r = axis_angle(&rot);
    let t = scale(m3, lambda);
    let v = vec![f, r[0], r[1], r[2], t[0], t[1], t[2]];
    v.iter().all(|x| x.is_finite()).then_some(v)
}

/// A shuttle-like blob in one frame (display px).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Blob {
    pub frame: u32,
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub area: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SpotConfig {
    /// Luma change (0–255) against both neighbouring frames.
    pub threshold: u8,
    pub min_area: u32,
    pub max_area: u32,
    /// Longest blob side (px); longer things are limbs or rackets.
    pub max_side: u32,
    /// Keep at most this many blobs per frame (the strongest).
    pub max_per_frame: usize,
    /// Player boxes are grown by this much before masking (px).
    pub box_margin_px: f64,
}

impl Default for SpotConfig {
    fn default() -> Self {
        Self {
            threshold: 25,
            min_area: 3,
            max_area: 400,
            max_side: 60,
            max_per_frame: 250,
            box_margin_px: 10.0,
        }
    }
}

/// Finds moving blobs with a three-frame difference. Push every frame of the video in order.
pub struct Spotter {
    cfg: SpotConfig,
    width: usize,
    height: usize,
    /// Buffer is rotated 180° relative to the display frame.
    flipped: bool,
    /// Image region where our court's airspace can appear (display px), if known.
    roi: Option<Vec<Px>>,
    /// Per buffer row, the column range inside the ROI (empty when the ROI misses the row).
    spans: Vec<(usize, usize)>,
    frames: Vec<(f64, Vec<u8>)>,
    count: u32,
    mask: Vec<u8>,
}

impl Spotter {
    pub fn new(
        cfg: SpotConfig,
        width: usize,
        height: usize,
        flipped: bool,
        roi: Option<Vec<Px>>,
    ) -> Self {
        let spans = roi.as_ref().map_or_else(Vec::new, |poly| {
            (0..height)
                .map(|row| {
                    // Display row of this buffer row.
                    let y = if flipped {
                        (height - 1 - row) as f64
                    } else {
                        row as f64
                    };
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    let n = poly.len();
                    for i in 0..n {
                        let (a, b) = (poly[i], poly[(i + 1) % n]);
                        if (a.y <= y) != (b.y <= y) {
                            let x = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
                            lo = lo.min(x);
                            hi = hi.max(x);
                        }
                    }
                    if lo > hi {
                        return (0, 0);
                    }
                    let (lo, hi) = if flipped {
                        (width as f64 - 1.0 - hi, width as f64 - 1.0 - lo)
                    } else {
                        (lo, hi)
                    };
                    let lo = lo.floor().max(0.0).min(width as f64) as usize;
                    let hi = (hi.ceil() + 1.0).max(0.0).min(width as f64) as usize;
                    (lo, hi)
                })
                .collect()
        });
        Self {
            cfg,
            width,
            height,
            flipped,
            roi,
            spans,
            frames: Vec::with_capacity(4),
            count: 0,
            mask: vec![0; width * height],
        }
    }

    /// Adds a luma plane (`width × height`, tightly packed) and returns the blobs of the
    /// previous frame (the middle of the last three). `boxes` are player boxes [x, y, w, h]
    /// in display px.
    /// Carries on from a saved watcher: `count` frames were pushed, but the frames themselves
    /// are gone, so the next two pushed only fill the buffer again.
    pub fn resume_at(&mut self, count: u32) {
        self.frames.clear();
        self.count = count;
    }

    pub fn push(&mut self, t: f64, luma: Vec<u8>, boxes: &[[f64; 4]]) -> Vec<Blob> {
        if luma.len() != self.width * self.height {
            return Vec::new();
        }
        self.frames.push((t, luma));
        self.count += 1;
        if self.frames.len() > 3 {
            self.frames.remove(0);
        }
        if self.frames.len() < 3 {
            return Vec::new();
        }
        let (w, h) = (self.width, self.height);
        let thr = self.cfg.threshold;
        let m = self.cfg.box_margin_px;
        let boxes: Vec<[f64; 4]> = boxes
            .iter()
            .map(|b| [b[0] - m, b[1] - m, b[0] + b[2] + m, b[1] + b[3] + m])
            .collect();
        // Work only inside the court's airspace, and not on the players: their limbs and
        // rackets move too and would cost a large flood fill each.
        self.mask.fill(0);
        {
            let (a, b, c) = (&self.frames[0].1, &self.frames[1].1, &self.frames[2].1);
            for y in 0..h {
                let (x0, x1) = self.spans.get(y).copied().unwrap_or((0, w));
                if x0 >= x1 {
                    continue;
                }
                let r = y * w + x0..y * w + x1;
                for (((m, &a), &b), &c) in self.mask[r.clone()]
                    .iter_mut()
                    .zip(&a[r.clone()])
                    .zip(&b[r.clone()])
                    .zip(&c[r])
                {
                    *m = u8::from(a.abs_diff(b).min(c.abs_diff(b)) > thr);
                }
            }
            for bx in &boxes {
                // Display box -> buffer rows/columns.
                let (bx0, by0, bx1, by1) = if self.flipped {
                    (
                        w as f64 - 1.0 - bx[2],
                        h as f64 - 1.0 - bx[3],
                        w as f64 - 1.0 - bx[0],
                        h as f64 - 1.0 - bx[1],
                    )
                } else {
                    (bx[0], bx[1], bx[2], bx[3])
                };
                let cl = |v: f64, n: usize| v.max(0.0).min(n as f64) as usize;
                let (x0, x1, y0, y1) = (cl(bx0, w), cl(bx1 + 1.0, w), cl(by0, h), cl(by1 + 1.0, h));
                if x0 < x1 {
                    for y in y0..y1 {
                        self.mask[y * w + x0..y * w + x1].fill(0);
                    }
                }
            }
        }
        let t_mid = self.frames[1].0;
        let frame = self.count - 2;
        let mut blobs: Vec<(Blob, u32)> = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut start = 0;
        while start < w * h {
            // Skip empty stretches eight pixels at a time.
            if start % 8 == 0
                && start + 8 <= w * h
                && self.mask[start..start + 8].iter().all(|v| *v == 0)
            {
                start += 8;
                continue;
            }
            let here = start;
            start += 1;
            if self.mask[here] == 0 {
                continue;
            }
            let start = here;
            self.mask[start] = 0;
            stack.push(start);
            let (mut area, mut sx, mut sy) = (0u32, 0.0, 0.0);
            let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0, usize::MAX, 0);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w);
                area += 1;
                sx += x as f64;
                sy += y as f64;
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
                for (dx, dy) in [
                    (-1i64, 0i64),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                ] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if self.mask[j] != 0 {
                        self.mask[j] = 0;
                        stack.push(j);
                    }
                }
            }
            let side = (x1 - x0 + 1).max(y1 - y0 + 1) as u32;
            if area < self.cfg.min_area || area > self.cfg.max_area || side > self.cfg.max_side {
                continue;
            }
            let (mut x, mut y) = (sx / f64::from(area), sy / f64::from(area));
            if self.flipped {
                x = (w - 1) as f64 - x;
                y = (h - 1) as f64 - y;
            }
            if self
                .roi
                .as_ref()
                .is_some_and(|roi| !inside_polygon(roi, Px::new(x, y)))
            {
                continue;
            }
            blobs.push((
                Blob {
                    frame,
                    t: t_mid,
                    x,
                    y,
                    area,
                },
                area,
            ));
        }
        if blobs.len() > self.cfg.max_per_frame {
            // Too busy: keep the most shuttle-sized (smallest) blobs.
            blobs.sort_by_key(|b| b.1);
            blobs.truncate(self.cfg.max_per_frame);
        }
        blobs.into_iter().map(|b| b.0).collect()
    }
}

pub fn inside_polygon(poly: &[Px], p: Px) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
    }
    inside
}

/// Convex hull (display px) of where the air above our court can appear: the box from the
/// court's margins up to `ceiling_m`, projected. Corners behind the camera are dropped.
pub fn airspace_roi(cam: &Camera, ceiling_m: f64, width: f64, height: f64) -> Option<Vec<Px>> {
    let mut pts = Vec::new();
    for &x in &[-1.5, 7.6] {
        for &y in &[-1.0, 14.9] {
            for &z in &[0.0, ceiling_m] {
                if let Some(p) = cam.project([x, y, z]) {
                    pts.push(Px::new(
                        p.x.clamp(-width, 2.0 * width),
                        p.y.clamp(-height, 2.0 * height),
                    ));
                }
            }
        }
    }
    (pts.len() >= 3).then(|| convex_hull(pts))
}

fn convex_hull(mut pts: Vec<Px>) -> Vec<Px> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let turn = |o: Px, a: Px, b: Px| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut hull: Vec<Px> = Vec::new();
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &Px>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in iter {
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

#[derive(Clone, Copy, Debug)]
pub struct LinkConfig {
    /// A third point must land this close to the straight-line prediction to start a track (px).
    pub seed_tol_px: f64,
    /// Tolerance when extending with a constant-acceleration prediction (px, +2 px per missed frame).
    pub extend_tol_px: f64,
    pub min_step_px: f64,
    pub max_step_px: f64,
    /// Frames a track may miss and still continue.
    pub max_gap: u32,
    pub min_len: usize,
}

impl Default for LinkConfig {
    fn default() -> Self {
        Self {
            seed_tol_px: 6.0,
            extend_tol_px: 10.0,
            min_step_px: 2.0,
            max_step_px: 160.0,
            max_gap: 3,
            min_len: 6,
        }
    }
}

/// An image track of one moving blob.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub t: Vec<f64>,
    pub px: Vec<Px>,
}

/// Chains blobs (sorted by frame) into tracks. Every blob joins at most one track.
pub fn link(blobs: &[Blob], cfg: LinkConfig) -> Vec<Track> {
    let Some(last) = blobs.iter().map(|b| b.frame).max() else {
        return Vec::new();
    };
    let first = blobs.iter().map(|b| b.frame).min().unwrap_or(0);
    let nfr = (last - first + 1) as usize;
    let mut by: Vec<Vec<usize>> = vec![Vec::new(); nfr];
    for (i, b) in blobs.iter().enumerate() {
        by[(b.frame - first) as usize].push(i);
    }
    let mut used = vec![false; blobs.len()];
    let p = |i: usize| Px::new(blobs[i].x, blobs[i].y);
    let mut out = Vec::new();
    for k in 0..nfr.saturating_sub(2) {
        for &ia in &by[k] {
            if used[ia] {
                continue;
            }
            let a = p(ia);
            let mut found = None;
            for &ib in &by[k + 1] {
                let d = a.dist(p(ib));
                if used[ib] || d <= cfg.min_step_px || d >= cfg.max_step_px {
                    continue;
                }
                let b = p(ib);
                let pred = Px::new(2.0 * b.x - a.x, 2.0 * b.y - a.y);
                let Some(ic) = by[k + 2]
                    .iter()
                    .copied()
                    .filter(|&ic| !used[ic])
                    .min_by(|&x, &y| p(x).dist(pred).total_cmp(&p(y).dist(pred)))
                else {
                    continue;
                };
                if p(ic).dist(pred) > cfg.seed_tol_px {
                    continue;
                }
                let mut tr: Vec<(usize, usize)> = vec![(k, ia), (k + 1, ib), (k + 2, ic)];
                let mut gap = 0;
                let mut f = k + 3;
                while gap <= cfg.max_gap && f < nfr {
                    let n = tr.len();
                    let (f1, i1) = tr[n - 3];
                    let (f2, i2) = tr[n - 2];
                    let (f3, i3) = tr[n - 1];
                    let (p1, p2, p3) = (p(i1), p(i2), p(i3));
                    let d32 = (f3 - f2) as f64;
                    let d21 = (f2 - f1) as f64;
                    let v = Px::new((p3.x - p2.x) / d32, (p3.y - p2.y) / d32);
                    let v0 = Px::new((p2.x - p1.x) / d21, (p2.y - p1.y) / d21);
                    let half = (f3 - f1) as f64 / 2.0;
                    let acc = Px::new((v.x - v0.x) / half, (v.y - v0.y) / half);
                    let dt = (f - f3) as f64;
                    let pred = Px::new(
                        p3.x + v.x * dt + 0.5 * acc.x * dt * dt,
                        p3.y + v.y * dt + 0.5 * acc.y * dt * dt,
                    );
                    let best = by[f]
                        .iter()
                        .copied()
                        .filter(|&i| !used[i])
                        .min_by(|&x, &y| p(x).dist(pred).total_cmp(&p(y).dist(pred)));
                    match best {
                        Some(i) if p(i).dist(pred) < cfg.extend_tol_px + 2.0 * dt => {
                            tr.push((f, i));
                            gap = 0;
                        }
                        _ => gap += 1,
                    }
                    f += 1;
                }
                if tr.len() >= cfg.min_len {
                    found = Some(tr);
                    break;
                }
            }
            if let Some(tr) = found {
                for &(_, i) in &tr {
                    used[i] = true;
                }
                out.push(Track {
                    t: tr.iter().map(|&(_, i)| blobs[i].t).collect(),
                    px: tr.iter().map(|&(_, i)| p(i)).collect(),
                });
            }
        }
    }
    out
}

/// Least-squares polynomial fit residual RMS of `y(t)` (degree `deg`).
fn poly_rms(t: &[f64], y: &[f64], deg: usize) -> Option<f64> {
    let n = deg + 1;
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for (&ti, &yi) in t.iter().zip(y) {
        let pw: Vec<f64> = (0..n).map(|k| ti.powi(k as i32)).collect();
        for i in 0..n {
            b[i] += pw[i] * yi;
            for j in 0..n {
                a[i * n + j] += pw[i] * pw[j];
            }
        }
    }
    let c = solve(a, b, n)?;
    let ss: f64 = t
        .iter()
        .zip(y)
        .map(|(&ti, &yi)| {
            let f: f64 = c
                .iter()
                .enumerate()
                .map(|(k, ck)| ck * ti.powi(k as i32))
                .sum();
            (f - yi).powi(2)
        })
        .sum();
    Some((ss / t.len() as f64).sqrt())
}

#[derive(Clone, Copy, Debug)]
pub struct FlightConfig {
    /// Shuttle terminal velocity (m/s); sets the drag.
    pub terminal_mps: f64,
    pub min_points: usize,
    /// Image-track smoothness gate before the 3D fit (px).
    pub max_track_rms_px: f64,
    /// Median image step a shuttle track needs (px/frame).
    pub min_step_px: f64,
    pub min_span_px: f64,
    /// Accept a 3D fit up to this reprojection RMS (px).
    pub max_fit_rms_px: f64,
    pub max_speed_mps: f64,
    /// Tracks shorter than this many points must also be slower than `short_track_max_mps`:
    /// a few points can be fitted with almost any speed.
    pub short_track_points: usize,
    pub short_track_max_mps: f64,
}

impl Default for FlightConfig {
    fn default() -> Self {
        Self {
            terminal_mps: 6.7,
            // Tuned on real footage (tests/shuttle_replay.rs): short and slightly rough tracks
            // are often real shots broken up by players and the net, and a phone calibration
            // is good to a few px, so a tighter fit gate threw most real flights away.
            min_points: 7,
            max_track_rms_px: 3.0,
            min_step_px: 4.0,
            min_span_px: 60.0,
            max_fit_rms_px: 6.0,
            // ~300 km/h: faster first sightings were noise on other courts.
            max_speed_mps: 85.0,
            short_track_points: 10,
            short_track_max_mps: 45.0,
        }
    }
}

/// A fitted 3D shuttle flight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Flight {
    pub t0: f64,
    /// Position and velocity at `t0` (court frame, metres, m/s).
    pub p0: V3,
    pub v0: V3,
    pub t_end: f64,
    pub rms_px: f64,
    /// The image track it was fitted to.
    pub track: Track,
}

fn accel(v: V3, k: f64) -> V3 {
    let s = norm(v);
    [-k * s * v[0], -k * s * v[1], -G - k * s * v[2]]
}

/// Where a flight comes down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    pub t: f64,
    /// Court metres.
    pub x: f64,
    pub y: f64,
    /// Whether it went over the net; None when it never reached the net line.
    pub cleared_net: Option<bool>,
}

/// RK4 step of the shuttle state (dt may be negative to fly backwards).
fn step(p: V3, v: V3, dt: f64, k: f64) -> (V3, V3) {
    let a1 = accel(v, k);
    let v2 = add(v, scale(a1, dt / 2.0));
    let a2 = accel(v2, k);
    let v3 = add(v, scale(a2, dt / 2.0));
    let a3 = accel(v3, k);
    let v4 = add(v, scale(a3, dt));
    let a4 = accel(v4, k);
    let p = add(
        p,
        scale(
            add(add(v, scale(v2, 2.0)), add(scale(v3, 2.0), v4)),
            dt / 6.0,
        ),
    );
    let v = add(
        v,
        scale(
            add(add(a1, scale(a2, 2.0)), add(scale(a3, 2.0), a4)),
            dt / 6.0,
        ),
    );
    (p, v)
}

/// Positions at times `ts` (ascending, relative to the start, >= 0).
fn simulate(p0: V3, v0: V3, ts: &[f64], k: f64) -> Vec<V3> {
    const H: f64 = 1.0 / 120.0;
    let (mut p, mut v, mut t) = (p0, v0, 0.0);
    ts.iter()
        .map(|&target| {
            while t < target - 1e-9 {
                let dt = H.min(target - t);
                (p, v) = step(p, v, dt, k);
                t += dt;
            }
            p
        })
        .collect()
}

impl Flight {
    /// Every number in it is one (no NaN or infinity).
    fn is_finite(&self) -> bool {
        [self.t0, self.t_end, self.rms_px]
            .iter()
            .chain(&self.p0)
            .chain(&self.v0)
            .chain(&self.track.t)
            .all(|c| c.is_finite())
            && self
                .track
                .px
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite())
    }

    /// Fastest the shuttle went over the flight from `from` (the contact when it was traced
    /// back, else the first sighting) to the last sighting, m/s. With drag that is usually
    /// right at the start; a steep drop can speed up towards terminal velocity instead.
    pub fn peak_speed_mps(&self, from: f64, terminal_mps: f64) -> f64 {
        const H: f64 = 1.0 / 120.0;
        if !self.p0.iter().all(|c| c.is_finite())
            || !self.v0.iter().all(|c| c.is_finite())
            || !self.t0.is_finite()
            || !self.t_end.is_finite()
            || !terminal_mps.is_finite()
            || terminal_mps <= 0.0
        {
            return 0.0;
        }
        let k = G / terminal_mps.powi(2);
        let (mut p, mut v, mut t) = (self.p0, self.v0, self.t0);
        if from.is_finite() {
            while t - H >= from {
                let (np, nv) = step(p, v, -H, k);
                if !np.iter().all(|c| c.is_finite())
                    || !nv.iter().all(|c| c.is_finite())
                    || norm(nv) > 140.0
                {
                    break;
                }
                (p, v) = (np, nv);
                t -= H;
            }
        }
        let mut peak = norm(v);
        while t < self.t_end {
            let (np, nv) = step(p, v, H, k);
            if !np.iter().all(|c| c.is_finite()) || !nv.iter().all(|c| c.is_finite()) {
                break;
            }
            (p, v) = (np, nv);
            t += H;
            let s = norm(v);
            if s.is_finite() {
                peak = peak.max(s);
            }
        }
        if peak.is_finite() {
            peak
        } else {
            0.0
        }
    }

    /// Where the fitted flight comes down (z = 0), flown on from its start, and whether it
    /// cleared the net on the way (None when it doesn't reach the net line). None when it
    /// doesn't come down within a few seconds (a bad fit).
    pub fn landing(&self, terminal_mps: f64) -> Option<Landing> {
        const H: f64 = 1.0 / 240.0;
        const NET_Y: f64 = crate::Court::LENGTH / 2.0;
        // Net tape height at the middle (1.524 m) and the posts (1.55 m).
        const NET_Z: f64 = 1.524;
        if !self.p0.iter().all(|c| c.is_finite())
            || !self.v0.iter().all(|c| c.is_finite())
            || !self.t0.is_finite()
            || !terminal_mps.is_finite()
            || terminal_mps <= 0.0
        {
            return None;
        }
        let k = G / terminal_mps.powi(2);
        let (mut p, mut v, mut t) = (self.p0, self.v0, self.t0);
        let mut cleared = None;
        while t < self.t0 + 4.0 {
            let (np, nv) = step(p, v, H, k);
            if !np.iter().all(|c| c.is_finite()) || !nv.iter().all(|c| c.is_finite()) {
                return None;
            }
            if cleared.is_none() && (p[1] - NET_Y) * (np[1] - NET_Y) <= 0.0 && np[1] != p[1] {
                let f = (NET_Y - p[1]) / (np[1] - p[1]);
                cleared = Some(p[2] + (np[2] - p[2]) * f >= NET_Z);
                if cleared == Some(false) {
                    // Into the net: it drops there.
                    return (t.is_finite() && p[0].is_finite()).then_some(Landing {
                        t,
                        x: p[0],
                        y: NET_Y,
                        cleared_net: cleared,
                    });
                }
            }
            if np[2] <= 0.0 {
                let f = p[2] / (p[2] - np[2]);
                let lt = t + H * f;
                let lx = p[0] + (np[0] - p[0]) * f;
                let ly = p[1] + (np[1] - p[1]) * f;
                return (lt.is_finite() && lx.is_finite() && ly.is_finite()).then_some(Landing {
                    t: lt,
                    x: lx,
                    y: ly,
                    cleared_net: cleared,
                });
            }
            (p, v, t) = (np, nv, t + H);
        }
        None
    }

    pub fn position(&self, t: f64, terminal_mps: f64) -> V3 {
        if !self.p0.iter().all(|c| c.is_finite())
            || !self.v0.iter().all(|c| c.is_finite())
            || !self.t0.is_finite()
            || !t.is_finite()
            || !terminal_mps.is_finite()
            || terminal_mps <= 0.0
        {
            return [0.0; 3];
        }
        let k = G / terminal_mps.powi(2);
        let p = simulate(self.p0, self.v0, &[(t - self.t0).max(0.0)], k)[0];
        if p.iter().all(|c| c.is_finite()) {
            p
        } else {
            self.p0
        }
    }

    /// The fitted path from `from` to `to` every `dt` seconds (before `t0` it is flown
    /// backwards, e.g. from the contact), projected into the image.
    pub fn image_path(
        &self,
        cam: &Camera,
        from: f64,
        to: f64,
        dt: f64,
        terminal_mps: f64,
    ) -> Vec<(f64, Px)> {
        const H: f64 = 1.0 / 120.0;
        if !self.p0.iter().all(|c| c.is_finite())
            || !self.v0.iter().all(|c| c.is_finite())
            || !self.t0.is_finite()
            || !dt.is_finite()
            || dt <= 0.0
            || !terminal_mps.is_finite()
            || terminal_mps <= 0.0
        {
            return Vec::new();
        }
        let k = G / terminal_mps.powi(2);
        let mut out = Vec::new();
        // Back part, collected in reverse.
        if from.is_finite() {
            let (mut p, mut v, mut t) = (self.p0, self.v0, self.t0);
            let mut next = self.t0 - dt;
            'back: while next >= from - 1e-9 {
                while t > next + 1e-9 {
                    let h = H.min(t - next);
                    let (np, nv) = step(p, v, -h, k);
                    if !np.iter().all(|c| c.is_finite())
                        || !nv.iter().all(|c| c.is_finite())
                        || norm(nv) > 140.0
                    {
                        break 'back;
                    }
                    (p, v) = (np, nv);
                    t -= h;
                }
                if let Some(q) = cam.project(p) {
                    if q.x.is_finite() && q.y.is_finite() && t.is_finite() {
                        out.push((t, q));
                    }
                }
                next -= dt;
            }
            out.reverse();
        }
        if to.is_finite() && ((to - self.t0) / dt).is_finite() {
            let n = ((to - self.t0) / dt).floor().max(0.0) as usize;
            let ts: Vec<f64> = (0..=n).map(|i| i as f64 * dt).collect();
            for (p, rt) in simulate(self.p0, self.v0, &ts, k).into_iter().zip(&ts) {
                if p.iter().all(|c| c.is_finite()) {
                    if let Some(q) = cam.project(p) {
                        let t_pt = self.t0 + rt;
                        if q.x.is_finite() && q.y.is_finite() && t_pt.is_finite() {
                            out.push((t_pt, q));
                        }
                    }
                }
            }
        }
        out
    }
}

/// Fits a 3D flight to an image track, or `None` when it does not look like a shuttle above
/// our court.
pub fn fit_flight(cam: &Camera, track: &Track, cfg: FlightConfig) -> Option<Flight> {
    fit_flight_trimmed(cam, track, cfg).ok()
}

/// `fit_flight_why`, and when the track is too rough or no flight fits it, again without its
/// last few points: a track often runs on past the end of the flight (the shuttle sliding
/// on the floor after landing, or the first points after the next hit), and those points
/// don't belong to the same flight. Up to a third of the track is cut, two points at a time.
pub fn fit_flight_trimmed(
    cam: &Camera,
    track: &Track,
    cfg: FlightConfig,
) -> Result<Flight, Reject> {
    let first = fit_flight_why(cam, track, cfg);
    if !matches!(first, Err(Reject::Rough | Reject::FitRms)) {
        return first;
    }
    let n = track.t.len();
    let mut keep = n.saturating_sub(2);
    while keep >= cfg.min_points.max(n - n / 3) {
        let part = Track {
            t: track.t[..keep].to_vec(),
            px: track.px[..keep].to_vec(),
        };
        if let Ok(f) = fit_flight_why(cam, &part, cfg) {
            return Ok(f);
        }
        keep -= 2;
    }
    first
}

/// Why an image track was not taken as a flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reject {
    TooFewPoints,
    Rough,
    Slow,
    ShortSpan,
    NoFit,
    FitRms,
    OutsideCourt,
    TooFast,
}

/// `fit_flight`, saying which gate a rejected track failed.
pub fn fit_flight_why(cam: &Camera, track: &Track, cfg: FlightConfig) -> Result<Flight, Reject> {
    let n = track.t.len();
    if n < cfg.min_points {
        return Err(Reject::TooFewPoints);
    }
    let t0 = track.t[0];
    let ts: Vec<f64> = track.t.iter().map(|t| t - t0).collect();
    let xs: Vec<f64> = track.px.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = track.px.iter().map(|p| p.y).collect();
    // Smoothness: quadratic fits over short windows (a long drag-bent arc is not a polynomial).
    let win = 7.min(n);
    let mut sq = 0.0;
    let mut windows = 0.0;
    for s in 0..=n - win {
        let r = &ts[s..s + win];
        let rx = poly_rms(r, &xs[s..s + win], 2).ok_or(Reject::Rough)?;
        let ry = poly_rms(r, &ys[s..s + win], 2).ok_or(Reject::Rough)?;
        sq += (rx * rx + ry * ry) / 2.0;
        windows += 1.0;
    }
    let rms = (sq / windows).sqrt();
    let mut steps: Vec<f64> = (1..n)
        .map(|i| {
            let frames = ((track.t[i] - track.t[i - 1]) * 30.0).round().max(1.0);
            track.px[i].dist(track.px[i - 1]) / frames
        })
        .collect();
    steps.sort_by(f64::total_cmp);
    let span = track.px[0].dist(track.px[n - 1]);
    if rms > cfg.max_track_rms_px {
        return Err(Reject::Rough);
    }
    if steps[steps.len() / 2] <= cfg.min_step_px {
        return Err(Reject::Slow);
    }
    if span <= cfg.min_span_px {
        return Err(Reject::ShortSpan);
    }

    let k = G / cfg.terminal_mps.powi(2);
    let residual = |x: &[f64]| -> Option<Vec<f64>> {
        let ps = simulate([x[0], x[1], x[2]], [x[3], x[4], x[5]], &ts, k);
        let mut out = Vec::with_capacity(2 * n);
        for (p, o) in ps.iter().zip(&track.px) {
            let q = cam.project(*p)?;
            if !q.x.is_finite() {
                return None;
            }
            out.push(q.x - o.x);
            out.push(q.y - o.y);
        }
        Some(out)
    };
    let c = cam.centre();
    let (r0, r2) = (cam.ray(track.px[0]), cam.ray(track.px[2]));
    let mut best: Option<(Vec<f64>, f64)> = None;
    for depth in [4.0, 7.0, 10.0, 14.0, 18.0] {
        let p0 = add(c, scale(r0, depth));
        let p2 = add(c, scale(r2, depth));
        let v0 = scale(sub(p2, p0), 1.0 / ts[2]);
        let init = vec![p0[0], p0[1], p0[2], v0[0], v0[1], v0[2]];
        if let Some((x, cost)) = levenberg_marquardt(init, residual, 40) {
            if best.as_ref().is_none_or(|b| cost < b.1) {
                best = Some((x, cost));
            }
        }
    }
    let (x, cost) = best.ok_or(Reject::NoFit)?;
    let fit_rms = (cost / n as f64).sqrt();
    let (p0, v0) = ([x[0], x[1], x[2]], [x[3], x[4], x[5]]);
    let path = simulate(p0, v0, &ts, k);
    let inside = path.iter().all(|p| {
        // Our court plus a little room for shots going out; the next courts start ~1.5 m
        // beyond the sidelines, so this keeps their shuttles out.
        (-1.2..7.3).contains(&p[0]) && (-2.5..15.9).contains(&p[1]) && (-0.3..14.0).contains(&p[2])
    });
    if fit_rms > cfg.max_fit_rms_px {
        return Err(Reject::FitRms);
    }
    if !inside {
        return Err(Reject::OutsideCourt);
    }
    if norm(v0) > cfg.max_speed_mps
        || (n < cfg.short_track_points && norm(v0) > cfg.short_track_max_mps)
    {
        return Err(Reject::TooFast);
    }
    Ok(Flight {
        t0,
        p0,
        v0,
        t_end: *track.t.last().unwrap_or(&t0),
        rms_px: fit_rms,
        track: track.clone(),
    })
}

/// Drops flights that are the same shuttle seen twice (overlapping in time and space),
/// keeping the longer track. Returns them sorted by start.
pub fn dedupe(mut flights: Vec<Flight>, terminal_mps: f64) -> Vec<Flight> {
    flights.sort_by_key(|f| std::cmp::Reverse(f.track.t.len()));
    let mut kept: Vec<Flight> = Vec::new();
    for f in flights {
        let dup = kept.iter().any(|k| {
            let (s, e) = (f.t0.max(k.t0), f.t_end.min(k.t_end));
            if e <= s {
                return false;
            }
            let m = (s + e) / 2.0;
            norm(sub(
                f.position(m, terminal_mps),
                k.position(m, terminal_mps),
            )) < 1.0
        });
        if !dup {
            kept.push(f);
        }
    }
    kept.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    kept
}

/// One player's court positions over time (feet, metres).
#[derive(Clone, Debug, Default)]
pub struct PlayerPath {
    pub slot: u32,
    pub samples: Vec<(f64, Option<CourtPoint>)>,
}

impl PlayerPath {
    /// Interpolated position at `t`, if seen within `tol` seconds on both sides (or exactly).
    fn at(&self, t: f64, tol: f64) -> Option<CourtPoint> {
        let i = self.samples.partition_point(|s| s.0 < t);
        let after = self.samples.get(i).and_then(|s| s.1.map(|p| (s.0, p)));
        let before = i
            .checked_sub(1)
            .and_then(|j| self.samples.get(j))
            .and_then(|s| s.1.map(|p| (s.0, p)));
        match (before, after) {
            (Some((ta, a)), Some((tb, b))) if tb - ta <= 2.0 * tol && tb > ta => {
                let w = (t - ta) / (tb - ta);
                Some(CourtPoint::new(
                    a.x + (b.x - a.x) * w,
                    a.y + (b.y - a.y) * w,
                ))
            }
            (Some((ta, a)), _) if t - ta <= tol => Some(a),
            (_, Some((tb, b))) if tb - t <= tol => Some(b),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ShotConfig {
    /// How far back from the first sighting to look for the hitter (s).
    pub max_back_s: f64,
    /// Horizontal reach from a player's feet to the shuttle at contact (m).
    pub reach_m: f64,
    /// The racket meets the shuttle about this far from the feet (m); tracing back stops here.
    pub contact_m: f64,
    /// Contact height range (m).
    pub height_m: (f64, f64),
    /// An audio hit this close to the geometric contact time replaces it (s).
    pub audio_snap_s: f64,
    /// Faster than this off the racket is a bad extrapolation, not a shot (m/s).
    pub max_speed_mps: f64,
    /// Slower than this is a shuttle tossed back between rallies, not a shot (m/s).
    pub min_speed_mps: f64,
}

impl Default for ShotConfig {
    fn default() -> Self {
        Self {
            max_back_s: 0.6,
            reach_m: 1.6,
            contact_m: 0.6,
            height_m: (0.2, 3.6),
            audio_snap_s: 0.2,
            max_speed_mps: 110.0,
            min_speed_mps: 4.0,
        }
    }
}

/// A shot: a flight traced back to the player who hit it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Shot {
    pub t_hit: f64,
    /// Roster slot of the hitter (0 = the user).
    pub slot: u32,
    /// Speed off the racket (m/s), extrapolated back to the contact.
    pub speed_mps: f64,
    /// Speed when the camera first saw it (m/s): measured rather than extrapolated.
    pub first_seen_mps: f64,
    /// Contact point, court frame (m).
    pub contact: V3,
    pub flight: Flight,
    /// The flight fitted from the contact (`fit_shots`): the speed off the racket to show.
    #[serde(default)]
    pub fit: Option<ShotFit>,
}

/// (t, position, velocity, nearest player in reach as (distance, slot)).
type TracedState = (f64, V3, V3, Option<(f64, u32)>);

/// Traces each flight back to the nearest player at a believable contact height.
/// `audio_hits` (seconds, sorted) sharpen the contact time when one is close.
pub fn shots(
    flights: &[Flight],
    players: &[PlayerPath],
    audio_hits: &[f64],
    terminal_mps: f64,
    cfg: ShotConfig,
) -> Vec<Shot> {
    const H: f64 = 1.0 / 120.0;
    let k = G / terminal_mps.powi(2);
    let mut out: Vec<Shot> = Vec::new();
    let mut prev_end = f64::NEG_INFINITY;
    for f in flights {
        if !f.p0.iter().all(|c| c.is_finite())
            || !f.v0.iter().all(|c| c.is_finite())
            || !f.t0.is_finite()
            || !f.t_end.is_finite()
        {
            continue;
        }
        let floor_t = (f.t0 - cfg.max_back_s).max(prev_end);
        prev_end = prev_end.max(f.t_end);
        // Back-traced states (t, p, v) with the nearest player in reach at a contact height.
        let mut states: Vec<TracedState> = Vec::new();
        let (mut p, mut v, mut t) = (f.p0, f.v0, f.t0);
        while t >= floor_t && norm(v) <= cfg.max_speed_mps * 1.5 {
            let near = (cfg.height_m.0..=cfg.height_m.1)
                .contains(&p[2])
                .then(|| {
                    players
                        .iter()
                        .filter_map(|pl| {
                            pl.at(t, 0.25)
                                .map(|q| ((p[0] - q.x).hypot(p[1] - q.y), pl.slot))
                        })
                        .filter(|(d, _)| *d <= cfg.reach_m)
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                })
                .flatten();
            states.push((t, p, v, near));
            let (np, nv) = step(p, v, -H, k);
            if !np.iter().all(|c| c.is_finite()) || !nv.iter().all(|c| c.is_finite()) {
                break;
            }
            (p, v) = (np, nv);
            t -= H;
        }
        // Contact happens in front of the body, not at the feet: the first state (going back)
        // that close, else the closest approach. Flying further back overshoots.
        let geometric = states
            .iter()
            .position(|s| s.3.is_some_and(|n| n.0 <= cfg.contact_m))
            .or_else(|| {
                states
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.3.map(|n| (i, n.0)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i)
            });
        let Some(gi) = geometric else { continue };
        let slot = states[gi].3.map_or(0, |n| n.1);
        // A hit heard while the same player was in reach pins the time down better.
        let audio = audio_hits
            .iter()
            .filter(|&&a| a <= f.t0 + 0.02 && (a - states[gi].0).abs() <= cfg.audio_snap_s)
            .filter_map(|&a| {
                let i = states
                    .iter()
                    .enumerate()
                    .min_by(|x, y| (x.1 .0 - a).abs().total_cmp(&(y.1 .0 - a).abs()))?
                    .0;
                ((states[i].0 - a).abs() < H && states[i].3.is_some_and(|n| n.1 == slot))
                    .then_some(i)
            })
            .min_by(|&x, &y| {
                (states[x].0 - states[gi].0)
                    .abs()
                    .total_cmp(&(states[y].0 - states[gi].0).abs())
            });
        let c = states[audio.unwrap_or(gi)];
        let speed = norm(c.2);
        if !(cfg.min_speed_mps..=cfg.max_speed_mps).contains(&speed) {
            continue;
        }
        out.push(Shot {
            t_hit: c.0,
            slot,
            speed_mps: speed,
            first_seen_mps: norm(f.v0),
            contact: c.1,
            flight: f.clone(),
            fit: None,
        });
    }
    out
}

/// How far (m) the camera ray through a flight's first sighting may pass from a player's
/// racket for `shots_by_ray` to give them the shot.
pub const RAY_REACH_M: f64 = 1.5;

/// Flights `shots` could not trace back (the free 3D fit is too unsure in depth to fly it
/// back to a player), given to the player the first sighting points at: whoever stands
/// closest to the camera ray through it, at racket height, within `max_ray_m`, at the hit
/// heard just before (or a frame before the first sighting). Only the hitter and the contact
/// time come from this; `fit_shots` then refits from that contact and decides if it's sure.
pub fn shots_by_ray(
    cam: &Camera,
    flights: &[Flight],
    traced: &[Shot],
    players: &[PlayerPath],
    audio_hits: &[f64],
    max_ray_m: f64,
) -> Vec<Shot> {
    let c = cam.centre();
    flights
        .iter()
        .filter(|f| {
            !traced
                .iter()
                .any(|s| s.flight.t0 == f.t0 && s.flight.p0 == f.p0)
        })
        .filter_map(|f| {
            let first = *f.track.px.first()?;
            let r = cam.ray(first);
            let t = audio_hits
                .iter()
                .copied()
                .filter(|&a| a >= f.t0 - 0.4 && a <= f.t0 + 0.02)
                .fold(f.t0 - 1.0 / 30.0, |_, a| a);
            let pick = |prefer_dir: bool| {
                players
                    .iter()
                    .filter_map(|p| {
                        let q = p.at(t, 0.45)?;
                        let toward_net = (crate::Court::LENGTH / 2.0 - q.y).signum();
                        if prefer_dir && f.v0[1].abs() > 1.5 && toward_net * f.v0[1] <= 0.0 {
                            return None;
                        }
                        let reach = if q.y > crate::Court::LENGTH / 2.0 {
                            max_ray_m * 1.2
                        } else {
                            max_ray_m
                        };
                        let at = [q.x, q.y + toward_net * ContactPrior::REACH_M, 1.8];
                        let d = sub(at, c);
                        let along = dot(d, r);
                        let perp = norm(sub(d, scale(r, along)));
                        (perp <= reach && along > 0.0).then_some((p.slot, perp, along))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
            };
            let (slot, _, along) = pick(true).or_else(|| pick(false))?;
            Some(Shot {
                t_hit: t,
                slot,
                speed_mps: norm(f.v0),
                first_seen_mps: norm(f.v0),
                contact: add(c, scale(r, along)),
                flight: f.clone(),
                fit: None,
            })
        })
        .collect()
}

/// A player's feet at some moment, and how unsure they are (m).
#[derive(Clone, Copy, Debug)]
struct Feet {
    at: CourtPoint,
    sigma: f64,
}

/// `players` as the hitter search needs them: the far player is lost for seconds at a time (a
/// few dozen px tall, hidden behind the near one), and their track can sit on someone beside
/// the court meanwhile.
struct Roster<'a> {
    players: &'a [PlayerPath],
    /// Per player: the half they play on (near = camera side) and their samples on court.
    seen: Vec<(bool, Vec<(f64, CourtPoint)>)>,
}

impl<'a> Roster<'a> {
    /// A sample this far (m) outside the lines is someone else.
    const OFF_COURT_M: f64 = 0.8;
    /// Between two sightings up to this far apart (s) the player is put on the line between.
    const BRIDGE_S: f64 = 4.0;

    fn new(players: &'a [PlayerPath]) -> Self {
        const NET_Y: f64 = crate::Court::LENGTH / 2.0;
        let seen = players
            .iter()
            .map(|p| {
                let on: Vec<(f64, CourtPoint)> = p
                    .samples
                    .iter()
                    .filter_map(|s| s.1.map(|q| (s.0, q)))
                    .filter(|(_, q)| {
                        crate::Court::contains(*q, Self::OFF_COURT_M) || q.y < NET_Y / 2.0
                    })
                    .collect();
                let near = on.iter().filter(|(_, q)| q.y < NET_Y).count() * 2 >= on.len();
                (near, on)
            })
            .collect();
        Self { players, seen }
    }

    /// Players on both halves: shots can be told apart by side.
    fn both_sides(&self) -> bool {
        self.seen.iter().any(|s| s.0) && self.seen.iter().any(|s| !s.0)
    }

    /// Which half a player is on at `t` (ends change between games).
    fn near(&self, i: usize, t: f64) -> bool {
        const NET_Y: f64 = crate::Court::LENGTH / 2.0;
        let on = &self.seen[i].1;
        let k = on.partition_point(|s| s.0 < t - 6.0);
        let around: Vec<bool> = on[k..]
            .iter()
            .take_while(|s| s.0 <= t + 6.0)
            .map(|s| s.1.y < NET_Y)
            .collect();
        if around.len() < 5 {
            return self.seen[i].0;
        }
        around.iter().filter(|n| **n).count() * 2 >= around.len()
    }

    fn feet(&self, i: usize, t: f64) -> Feet {
        const NET_Y: f64 = crate::Court::LENGTH / 2.0;
        let near = self.near(i, t);
        let on = &self.seen[i].1;
        let k = on.partition_point(|s| s.0 < t);
        let side = |s: &&(f64, CourtPoint)| (s.1.y < NET_Y) == near;
        let after = on.get(k).filter(side);
        let before = k.checked_sub(1).and_then(|j| on.get(j)).filter(side);
        // How fast the doubt grows while they're not seen (m/s), up to "somewhere in the half".
        let doubt = |dt: f64| (0.6 + 0.9 * dt).min(1.8);
        match (before, after) {
            (Some(a), Some(b)) if b.0 - a.0 <= Self::BRIDGE_S => {
                let w = if b.0 > a.0 {
                    (t - a.0) / (b.0 - a.0)
                } else {
                    0.0
                };
                Feet {
                    at: CourtPoint::new(a.1.x + (b.1.x - a.1.x) * w, a.1.y + (b.1.y - a.1.y) * w),
                    sigma: doubt((t - a.0).min(b.0 - t).max(0.0)),
                }
            }
            (Some(a), _) if t - a.0 <= 1.0 => Feet {
                at: a.1,
                sigma: doubt(t - a.0),
            },
            (_, Some(b)) if b.0 - t <= 1.0 => Feet {
                at: b.1,
                sigma: doubt(b.0 - t),
            },
            _ => Feet {
                at: CourtPoint::new(
                    crate::Court::WIDTH / 2.0,
                    if near {
                        3.4
                    } else {
                        crate::Court::LENGTH - 3.4
                    },
                ),
                sigma: 1.8,
            },
        }
    }
}

/// Who hit each flight, for flights in time order: the side by where it starts and ends in the
/// picture and how its speed there changes, and by the rule that the two sides take turns.
/// The free 3D fit is too unsure in depth to say it: flown back, most shots reached whoever
/// stood nearest the camera, and two in three came out as the same player's twice running.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hitter {
    pub near: bool,
    /// The shuttle let go of before a serve: no shot either.
    pub let_go: bool,
    /// The same shot as the flight before, lost for a moment: nobody hit it here.
    pub goes_on: bool,
    /// How much better this reading is than the other side's (log-odds).
    pub margin: f64,
}

/// Log-odds that the near side hit a flight, from the picture alone.
fn near_odds(cam: &Camera, f: &Flight, roster: &Roster) -> f64 {
    const FRAME_PX2: f64 = 1920.0 * 1080.0;
    let (Some(first), Some(last)) = (f.track.px.first(), f.track.px.last()) else {
        return 0.0;
    };
    // How densely a side's shots start (or end) at a point: around its players' racket reach.
    let density = |px: &Px, t: f64, near: bool| -> f64 {
        (0..roster.players.len())
            .filter(|&i| roster.near(i, t) == near)
            .filter_map(|i| {
                let q = roster.feet(i, t);
                let spread = 0.8 + 0.7 * (q.sigma - 0.6);
                let mid = cam.project([q.at.x, q.at.y, 1.6])?;
                let side = cam.project([q.at.x + spread, q.at.y, 1.6])?;
                let top = cam.project([q.at.x, q.at.y, 2.6])?;
                let (sx, sy) = (
                    (side.x - mid.x).abs().max(12.0),
                    (top.y - mid.y).abs().max(12.0),
                );
                let d2 = ((px.x - mid.x) / sx).powi(2) + ((px.y - mid.y) / sy).powi(2);
                Some((-0.5 * d2).exp() / (2.0 * std::f64::consts::PI * sx * sy))
            })
            .fold(0.0, f64::max)
    };
    let odds = |a: f64, b: f64| {
        let floor = 0.5 / FRAME_PX2;
        ((0.7 * a + floor) / (0.7 * b + floor))
            .ln()
            .clamp(-3.0, 3.0)
    };
    let start = odds(density(first, f.t0, true), density(first, f.t0, false));
    let end = odds(density(last, f.t_end, false), density(last, f.t_end, true));
    // Going away a shuttle slows down in the picture; coming closer it speeds up.
    let n = f.track.t.len();
    let pace = |a: usize, b: usize| {
        let dt = (f.track.t[b] - f.track.t[a]).max(1e-3);
        (f.track.px[a].dist(f.track.px[b]) / dt).max(1.0)
    };
    let third = (n / 3).max(1);
    let slows = if n >= 6 {
        (pace(0, third) / pace(n - 1 - third, n - 1))
            .ln()
            .clamp(-1.5, 1.5)
    } else {
        0.0
    };
    start + end + slows
}

/// The side letting go of the shuttle for a serve, when the flight is that: it falls straight
/// down for a moment, gathering speed as a falling thing does at that player's distance.
fn let_go(cam: &Camera, f: &Flight, roster: &Roster) -> Option<bool> {
    let (n, t0) = (f.track.t.len(), f.track.t[0]);
    let (first, last) = (*f.track.px.first()?, *f.track.px.last()?);
    let span = f.track.t[n - 1] - t0;
    let fall = last.y - first.y;
    if n < 5 || !(0.12..=0.8).contains(&span) || fall < 15.0 {
        return None;
    }
    if (last.x - first.x).abs() > 0.6 * fall {
        return None;
    }
    const TERMINAL_MPS: f64 = 6.7;
    let c = cam.centre();
    // A shuttle falling from rest (m), drag and all.
    let fallen = |t: f64| TERMINAL_MPS.powi(2) / G * (G * t / TERMINAL_MPS).cosh().ln();
    // Let go `held` s after the first sighting by player `i`.
    let score = |i: usize, held: f64| -> Option<f64> {
        let q = roster.feet(i, t0);
        let depth = (q.at.y - c[1]).max(1.0);
        let px_m = cam.focal_px / depth;
        // Less the fall, y is a straight line: where it starts and how fast.
        let ys: Vec<(f64, f64)> = (0..n)
            .map(|j| {
                let t = f.track.t[j] - t0;
                (t, f.track.px[j].y - px_m * fallen((t - held).max(0.0)))
            })
            .collect();
        let m = n as f64;
        let (mt, my) = (
            ys.iter().map(|p| p.0).sum::<f64>() / m,
            ys.iter().map(|p| p.1).sum::<f64>() / m,
        );
        let sxx: f64 = ys.iter().map(|p| (p.0 - mt).powi(2)).sum();
        let slope = ys.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum::<f64>() / sxx.max(1e-9);
        let rms = (ys
            .iter()
            .map(|p| (p.1 - my - slope * (p.0 - mt)).powi(2))
            .sum::<f64>()
            / m)
            .sqrt();
        // In the fingers it barely moves; some of the fall may have gone unseen.
        let v0 = slope / px_m;
        let fastest = if held > 0.0 { 1.0 } else { 3.5 };
        let hand = cam.project([q.at.x, q.at.y, 1.3])?;
        let (dx, dy) = ((first.x - hand.x) / px_m, (first.y - hand.y) / px_m);
        let wide = 0.5 + q.sigma;
        (rms <= 8.0 && (-1.0..=fastest).contains(&v0) && dx.abs() <= 2.0 * wide && dy.abs() <= 1.2)
            .then_some(
                (rms / 2.5).powi(2) + (dx / wide).powi(2) + (dy / 0.5).powi(2) + (v0 / 1.0).powi(2),
            )
    };
    let score = |i: usize| {
        (0..=9)
            .map(|h| f64::from(h) / 30.0)
            .filter(|h| span - h >= 0.12)
            .filter_map(|h| score(i, h))
            .min_by(f64::total_cmp)
    };
    (0..roster.players.len())
        .filter_map(|i| score(i).map(|s| (roster.near(i, t0), s)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|b| b.0)
}

/// `Hitter` per flight (in time order): the likeliest run of sides over each rally.
pub fn hitters(cam: &Camera, flights: &[Flight], players: &[PlayerPath]) -> Vec<Hitter> {
    // A quiet spell this long (s) starts afresh.
    const BREAK_S: f64 = 2.5;
    // A serve follows the letting go within this (s).
    const SERVE_S: f64 = 0.6;
    let roster = Roster::new(players);
    let served: Vec<Option<bool>> = (0..flights.len())
        .map(|i| {
            let (f, next) = (&flights[i], flights.get(i + 1)?);
            let quiet = i == 0 || f.t0 - flights[i - 1].t_end >= 0.8;
            let soon = (-0.1..=SERVE_S).contains(&(next.t0 - f.t_end));
            if !quiet || !soon {
                return None;
            }
            let_go(cam, f, &roster)
        })
        .collect();
    // The flights that may be shots, with what each says of its side; `fresh`: a serve.
    struct Seen {
        i: usize,
        odds: f64,
        fresh: bool,
    }
    let seen: Vec<Seen> = (0..flights.len())
        .filter(|&i| served[i].is_none())
        .map(|i| {
            let before = i.checked_sub(1).and_then(|j| served[j]);
            let serve = before.map_or(0.0, |near| if near { 4.0 } else { -4.0 });
            Seen {
                i,
                odds: near_odds(cam, &flights[i], &roster) + serve,
                fresh: before.is_some(),
            }
        })
        .collect();
    // The cost of the same side twice running: one shot between not seen, or the same shot
    // lost and found again.
    let again = |k: usize| {
        let gap = flights[seen[k].i].t0 - flights[seen[k - 1].i].t_end;
        if seen[k].fresh || gap > BREAK_S {
            0.0
        } else if gap > 1.2 {
            1.0
        } else if gap > 0.7 {
            2.0
        } else {
            4.0
        }
    };
    let emit = |k: usize, side: usize| (0.5 - side as f64) * seen[k].odds;
    let step = |from: [f64; 2], cost: f64, side: usize| (from[side] - cost).max(from[1 - side]);
    let n = seen.len();
    // Best score of a run up to (fwd) and after (bwd) each flight, per side (0 = near).
    let mut fwd = vec![[0.0; 2]; n];
    let mut bwd = vec![[0.0; 2]; n];
    for k in 0..n {
        for side in 0..2 {
            let before = if k == 0 {
                0.0
            } else {
                step(fwd[k - 1], again(k), side)
            };
            fwd[k][side] = before + emit(k, side);
        }
    }
    for k in (1..n).rev() {
        let next = [bwd[k][0] + emit(k, 0), bwd[k][1] + emit(k, 1)];
        bwd[k - 1] = [0, 1].map(|side| step(next, again(k), side));
    }
    let mut out: Vec<Hitter> = served
        .iter()
        .map(|s| Hitter {
            near: s.unwrap_or(true),
            let_go: s.is_some(),
            goes_on: false,
            margin: 0.0,
        })
        .collect();
    for k in 0..n {
        let total = [fwd[k][0] + bwd[k][0], fwd[k][1] + bwd[k][1]];
        let h = &mut out[seen[k].i];
        h.near = total[0] >= total[1];
        h.margin = (total[0] - total[1]).abs();
        let near = h.near;
        if k > 0 && !seen[k].fresh {
            let before = seen[k - 1].i;
            let gap = flights[seen[k].i].t0 - flights[before].t_end;
            out[seen[k].i].goes_on = out[before].near == near && gap < 0.35;
        }
    }
    out
}

/// Where and when a shot was hit, as soft constraints for `fit_shot`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactPrior {
    /// Contact time (s) and its uncertainty.
    pub t: f64,
    pub t_sigma: f64,
    /// Hitter's feet (court m) and how far the contact may be from them.
    pub feet: [f64; 2],
    pub xy_sigma: f64,
    /// Contact height (m) and its uncertainty.
    pub z: f64,
    pub z_sigma: f64,
}

impl ContactPrior {
    /// The racket meets the shuttle in front of the body: about this far from the feet,
    /// toward the net (m).
    pub const REACH_M: f64 = 0.4;

    /// A contact at `t` (± `t_sigma`) by a player standing at `feet` (court m): in front of
    /// them toward the net, anywhere from knee height to a jump smash.
    pub fn at_hitter(t: f64, t_sigma: f64, feet: [f64; 2]) -> Self {
        const NET_Y: f64 = crate::Court::LENGTH / 2.0;
        let toward_net = (NET_Y - feet[1]).signum();
        let y = if toward_net > 0.0 {
            (feet[1] + Self::REACH_M).min(NET_Y - 0.1)
        } else {
            (feet[1] - Self::REACH_M).max(NET_Y + 0.1)
        };
        Self {
            t,
            t_sigma,
            feet: [feet[0], y],
            xy_sigma: 0.6,
            z: 2.0,
            z_sigma: 0.5,
        }
    }
}

/// Where a shot's flight ends, when known: a soft constraint for `fit_shot`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum EndPrior {
    /// Last seen at time t just before it came down onto the floor (no more than 0.5 m up,
    /// down within two frames), and where it then lay (court m) when that was seen.
    Floor { t: f64, at: Option<[f64; 2]> },
    /// Taken by the next hitter, standing at court (x, y), at time t.
    Player {
        t: f64,
        x: f64,
        y: f64,
        /// How unsure the place is (m), beyond `ShotFitConfig::player_sigma_m`.
        sigma: f64,
    },
}

impl EndPrior {
    pub fn t(&self) -> f64 {
        match *self {
            EndPrior::Floor { t, .. } | EndPrior::Player { t, .. } => t,
        }
    }
}

/// A shot's flight fitted from the contact: the speed off the racket and how sure it is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShotFit {
    /// Contact time (s), position (court m) and velocity (m/s).
    pub t: f64,
    pub p: V3,
    pub v: V3,
    /// |v|, and its one-sigma uncertainty (m/s).
    pub speed_mps: f64,
    pub sigma_mps: f64,
    /// Reprojection RMS over the points kept (px), and how many were kept.
    pub rms_px: f64,
    pub inliers: usize,
    /// Speed from the chord formula (contact to end, flight time), when the end is known.
    pub chord_mps: Option<f64>,
    /// Where the fitted flight is at the end constraint's time (or the last sighting).
    pub end: V3,
    /// Good enough to show.
    pub confident: bool,
    /// The speed is held by the whole flight (its end known too, or watched for long), not read
    /// back off a short piece of it.
    #[serde(default)]
    pub held: bool,
    /// What the fit leaves unexplained (sum of squared residuals): the lower the better.
    #[serde(default)]
    pub cost: f64,
    /// Terminal speed (m/s) of the shuttle it was fitted with.
    #[serde(default = "feather")]
    pub terminal_mps: f64,
}

fn is_far(from: V3, to: V3) -> bool {
    (to[0] - from[0]).hypot(to[1] - from[1]) >= ShotFit::FAR_M
}

fn feather() -> f64 {
    FlightConfig::default().terminal_mps
}

impl ShotFit {
    /// This many points (two thirds of a second) pin the drag, and so the speed at the contact.
    pub const LONG_TRACK: usize = 20;

    /// A shot that flies this far (m, over the floor) crosses nearly the whole court.
    pub const FAR_M: f64 = 10.0;

    pub fn flies_far(&self) -> bool {
        is_far(self.p, self.end)
    }

    /// Where the shuttle is at `t` (s), from the contact on.
    pub fn position(&self, t: f64) -> V3 {
        let k = G / self.terminal_mps.powi(2);
        simulate(self.p, self.v, &[(t - self.t).max(0.0)], k)[0]
    }

    /// Speed at `t` (s), from the contact on (m/s).
    pub fn speed_at(&self, t: f64) -> f64 {
        let dt = (t - self.t).max(0.0);
        let k = G / self.terminal_mps.powi(2);
        let q = simulate(self.p, self.v, &[dt, dt + 0.01], k);
        norm(sub(q[1], q[0])) / 0.01
    }

    /// About an 80 % band (±1.3 sigma), m/s.
    pub fn band(&self) -> (f64, f64) {
        if !self.speed_mps.is_finite() {
            return (0.0, 0.0);
        }
        let s = self.speed_mps.max(0.0);
        if !self.sigma_mps.is_finite() || self.sigma_mps < 0.0 {
            return (s, s);
        }
        let low = (s - 1.3 * self.sigma_mps).max(0.0);
        let high = s + 1.3 * self.sigma_mps;
        if low.is_finite() && high.is_finite() {
            (low, high)
        } else {
            (s, s)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ShotFitConfig {
    /// Detector noise (px) and the soft-L1 knee (px).
    pub sigma_px: f64,
    pub knee_px: f64,
    /// A point this far from the first fit (px) is dropped before the refit.
    pub outlier_px: f64,
    /// End constraint uncertainty (m): height at a landing seen, the next hitter's position.
    pub floor_sigma_m: f64,
    pub player_sigma_m: f64,
    /// Where it lay afterwards, as the touch-down point (m).
    pub rest_sigma_m: f64,
    pub max_speed_mps: f64,
    /// How hard the fit is held under `max_speed_mps` (residual per m/s over).
    pub speed_stiffness: f64,
    /// Shown only when sigma/speed, the RMS and the number of points kept are within these,
    /// and the chord speed (when known) agrees within `chord_tol`.
    pub max_rel_sigma: f64,
    /// The same, when only the contact is known (`fit_shots`).
    pub max_rel_sigma_one_end: f64,
    pub max_rms_px: f64,
    pub min_inliers: usize,
    pub chord_tol: f64,
    /// Flights longer than this (s) skip the chord check.
    pub chord_max_s: f64,
    /// How far off (px) the next hitter's feet and a resting shuttle may be in the image. Far
    /// from a low camera a pixel spans a lot of court, so the end constraints widen there.
    pub foot_px: f64,
    pub rest_px: f64,
    /// Plausible speeds off the racket (m/s): a smash (hit from 2 m or higher, going down)
    /// and any other shot (a drive, a lift, a clear). Above these the number is hidden.
    pub smash_cap_mps: f64,
    pub other_cap_mps: f64,
    /// ...and for a shot that flies `FAR_M` or more: no shuttle gets that far on less.
    pub far_cap_mps: f64,
    /// A flight that climbs above `lofted_apex_m` is shown only up to `lofted_cap_mps`.
    pub lofted_apex_m: f64,
    pub lofted_cap_mps: f64,
    /// The speed off the racket may be at most this many times the fitted speed at the first
    /// sighting: beyond it the number is mostly extrapolation back through the drag.
    pub max_extrapolation: f64,
    /// The path must clear the net by about this height (m) where it crosses it: the tape is
    /// at 1.52 m, and a shot that clips it still counts, so a little under.
    pub net_clear_m: f64,
}

impl Default for ShotFitConfig {
    fn default() -> Self {
        Self {
            sigma_px: 3.0,
            knee_px: 4.0,
            outlier_px: 12.0,
            floor_sigma_m: 0.15,
            player_sigma_m: 0.8,
            rest_sigma_m: 0.4,
            max_speed_mps: 120.0,
            speed_stiffness: 1.0,
            // ±1.3 sigma within ±20 % (±15 % left about two shots a video on the eval set).
            max_rel_sigma: 0.2 / 1.3,
            max_rel_sigma_one_end: 0.2 / 1.3,
            max_rms_px: 5.0,
            min_inliers: 6,
            chord_tol: 0.3,
            chord_max_s: 0.6,
            foot_px: 8.0,
            rest_px: 3.0,
            smash_cap_mps: 300.0 / 3.6,
            other_cap_mps: 150.0 / 3.6,
            far_cap_mps: 200.0 / 3.6,
            lofted_apex_m: 4.5,
            lofted_cap_mps: 150.0 / 3.6,
            max_extrapolation: 2.2,
            net_clear_m: 1.4,
        }
    }
}

/// Speed off the racket (m/s) from the straight-line drag solution: a shot covering `dist_m`
/// in `time_s` left at L·(e^(D/L) − 1)/T, L = V_t²/g (gravity left out: right for smashes,
/// drives and drops, ~15 % low for a high clear).
pub fn chord_speed(dist_m: f64, time_s: f64, terminal_mps: f64) -> f64 {
    let l = terminal_mps * terminal_mps / G;
    l * ((dist_m / l).exp() - 1.0) / time_s.max(1e-3)
}

/// The velocity (m/s) that takes a shuttle from `from` to `to` in `time_s`, drag and gravity
/// both counted; None when no launch does.
pub fn launch_to(from: V3, to: V3, time_s: f64, terminal_mps: f64) -> Option<V3> {
    if !(0.05..=4.0).contains(&time_s) {
        return None;
    }
    let k = G / terminal_mps.powi(2);
    let d = sub(to, from);
    let dist = norm(d);
    if dist < 0.05 {
        return None;
    }
    let mut v = scale(d, chord_speed(dist, time_s, terminal_mps).min(90.0) / dist);
    v[2] += G * time_s * 0.4;
    let miss = |v: V3| sub(simulate(from, v, &[time_s], k)[0], to);
    for _ in 0..60 {
        let e = miss(v);
        if !e.iter().all(|c| c.is_finite()) {
            return None;
        }
        if norm(e) < 1e-3 {
            return Some(v);
        }
        let mut a = vec![0.0; 9];
        for j in 0..3 {
            let mut w = v;
            w[j] += 1e-3;
            let q = miss(w);
            for i in 0..3 {
                a[i * 3 + j] = (q[i] - e[i]) / 1e-3;
            }
        }
        let dv = solve(a, e.to_vec(), 3)?;
        let size = dv.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cut = (15.0 / size.max(1e-9)).min(1.0);
        for j in 0..3 {
            v[j] -= cut * dv[j];
        }
    }
    None
}

/// Soft-L1: quadratic below the knee, linear above it (as a residual whose square is the loss).
fn soft_l1(r: f64, knee: f64) -> f64 {
    r.signum() * knee * (2.0 * ((1.0 + (r / knee).powi(2)).sqrt() - 1.0)).sqrt()
}

/// Forward-difference Jacobian (row-major, m × n) of `f` at `x`.
fn jacobian(f: &impl Fn(&[f64]) -> Option<Vec<f64>>, x: &[f64], r: &[f64]) -> Option<Vec<f64>> {
    let (n, m) = (x.len(), r.len());
    let mut jac = vec![0.0; m * n];
    for i in 0..n {
        let h = 1e-5 * x[i].abs().max(1.0);
        let mut xp = x.to_vec();
        xp[i] += h;
        let rp = f(&xp)?;
        for k in 0..m {
            jac[k * n + i] = (rp[k] - r[k]) / h;
        }
    }
    Some(jac)
}

/// Inverse of an n×n matrix (row-major), by solving for each column.
fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut inv = vec![0.0; n * n];
    for c in 0..n {
        let mut e = vec![0.0; n];
        e[c] = 1.0;
        let col = solve(a.to_vec(), e, n)?;
        for r in 0..n {
            inv[r * n + c] = col[r];
        }
    }
    Some(inv)
}

/// Fits a shot's flight from the contact (docs/perf/shuttle-speed-plan.md §5). Unknowns:
/// position and velocity at the contact, and the contact time. The image track is the data
/// (soft-L1 reprojection error); the hitter and, when known, where the flight ends are soft
/// constraints. One camera sees a shot flying along its line of sight mostly as a point
/// growing and dropping, so without the two ends depth and speed trade off freely.
pub fn fit_shot(
    cam: &Camera,
    track: &Track,
    contact: ContactPrior,
    end: Option<EndPrior>,
    terminal_mps: f64,
    cfg: ShotFitConfig,
) -> Option<ShotFit> {
    fit_shot_cov(cam, track, contact, end, terminal_mps, cfg).map(|f| f.0)
}

/// `fit_shot`, with the covariance (7 × 7, row-major) of what it solved for: position and
/// velocity at the contact, and its time.
fn fit_shot_cov(
    cam: &Camera,
    track: &Track,
    contact: ContactPrior,
    end: Option<EndPrior>,
    terminal_mps: f64,
    cfg: ShotFitConfig,
) -> Option<(ShotFit, Vec<f64>)> {
    let n = track.t.len();
    if n < 4 {
        return None;
    }
    let k = G / terminal_mps.powi(2);
    let t_first = track.t[0];
    // The contact must come before the first sighting. Keep `residual` defined slightly past
    // `t_latest` via a stiff hinge so forward-difference Jacobians near `t_latest` never abort.
    let t_latest = t_first - 0.004;
    let t_c0 = contact.t.min(t_latest - 0.01);
    let end_t = end.map(|e| e.t());
    // End constraint sigmas (m, along court x and y): what the prior allows, widened by what a
    // few pixels span on the floor there.
    let floor_sigma = |x: f64, y: f64, px: f64, base: f64| -> [f64; 2] {
        let at = |dx: f64, dy: f64| cam.project([x + dx, y + dy, 0.0]);
        let span = |q: Option<Px>| {
            at(0.0, 0.0)
                .zip(q)
                .map_or(f64::INFINITY, |(a, b)| 0.1 / a.dist(b).max(1e-3))
        };
        let (mx, my) = (span(at(0.1, 0.0)), span(at(0.0, 0.1)));
        [base.hypot(px * mx).min(20.0), base.hypot(px * my).min(20.0)]
    };
    let end_sigma = match end {
        Some(EndPrior::Player { x, y, sigma, .. }) => {
            floor_sigma(x, y, cfg.foot_px, cfg.player_sigma_m.max(sigma))
        }
        Some(EndPrior::Floor {
            at: Some([x, y]), ..
        }) => floor_sigma(x, y, cfg.rest_px, cfg.rest_sigma_m),
        _ => [1.0, 1.0],
    };

    const NET_SAMPLES: usize = 16;
    const NET_Y: f64 = crate::Court::LENGTH / 2.0;
    let toward_net = (NET_Y - contact.feet[1]).signum();
    let residual = |x: &[f64], keep: &[bool]| -> Option<Vec<f64>> {
        let raw_tc = t_c0 + x[6];
        if raw_tc > t_first + 0.25 {
            return None;
        }
        let late_pen = (raw_tc - t_latest).max(0.0) * 80.0;
        let t_c = raw_tc.min(t_latest);
        let p = [x[0], x[1], x[2]];
        let v = [x[3], x[4], x[5]];
        let mut ts: Vec<f64> = track.t.iter().map(|t| (t - t_c).max(0.0)).collect();
        if let Some(te) = end_t {
            ts.push((te - t_c).max(0.0));
            // Two frames on, a landing seen must be down.
            ts.push((te - t_c).max(0.0) + 1.0 / 15.0);
        }
        // A sparse path from the contact to the end, for the net crossing.
        let net_from = ts.len();
        let span = end_t.unwrap_or(track.t[n - 1]) - t_c;
        for i in 0..=NET_SAMPLES {
            ts.push(span.max(0.0) * i as f64 / NET_SAMPLES as f64);
        }
        let mut order: Vec<usize> = (0..ts.len()).collect();
        order.sort_by(|&a, &b| ts[a].total_cmp(&ts[b]));
        let sorted: Vec<f64> = order.iter().map(|&i| ts[i]).collect();
        let at = simulate(p, v, &sorted, k);
        let mut pos = vec![[0.0; 3]; ts.len()];
        for (j, &i) in order.iter().enumerate() {
            pos[i] = at[j];
        }
        let mut out = Vec::with_capacity(2 * n + 8);
        for i in 0..n {
            if !keep[i] {
                continue;
            }
            let q = cam.project(pos[i])?;
            if !q.x.is_finite() || !q.y.is_finite() {
                return None;
            }
            out.push(soft_l1(q.x - track.px[i].x, cfg.knee_px) / cfg.sigma_px);
            out.push(soft_l1(q.y - track.px[i].y, cfg.knee_px) / cfg.sigma_px);
        }
        out.push((p[0] - contact.feet[0]) / contact.xy_sigma);
        out.push((p[1] - contact.feet[1]) / contact.xy_sigma);
        out.push((p[2] - contact.z) / contact.z_sigma);
        out.push(x[6] / contact.t_sigma);
        // Bounds as stiff hinges: contact before first sighting, height 0.1–3.8 m, speed under the cap.
        out.push(late_pen + (0.1 - p[2]).max(0.0) * 10.0 + (p[2] - 3.8).max(0.0) * 10.0);
        out.push((norm(v) - cfg.max_speed_mps).max(0.0) * cfg.speed_stiffness);
        // Hit toward the net, and over it: where the path crosses the net it is above the tape.
        out.push((-toward_net * v[1]).max(0.0) / 0.5);
        let path = &pos[net_from..];
        let over = path.windows(2).find_map(|w| {
            let (a, b) = (w[0], w[1]);
            let (da, db) = (a[1] - NET_Y, b[1] - NET_Y);
            (da * db <= 0.0 && da != db).then(|| a[2] + (b[2] - a[2]) * da / (da - db))
        });
        out.push(over.map_or(0.0, |z| (cfg.net_clear_m - z).max(0.0) / 0.1));
        match end {
            Some(EndPrior::Floor { at, .. }) => {
                let (e, after) = (pos[n], pos[n + 1]);
                let s = cfg.floor_sigma_m;
                out.push(((e[2] - 0.5).max(0.0) + (-e[2]).max(0.0)) / s);
                out.push(after[2].max(0.0) / s);
                if let Some([lx, ly]) = at {
                    // Where it touched down: between the two, at z = 0.
                    let f = if e[2] > 0.0 && after[2] < 0.0 {
                        e[2] / (e[2] - after[2])
                    } else {
                        0.0
                    };
                    let land = add(e, scale(sub(after, e), f));
                    out.push((land[0] - lx) / end_sigma[0]);
                    out.push((land[1] - ly) / end_sigma[1]);
                }
            }
            Some(EndPrior::Player { x: ex, y: ey, .. }) => {
                let e = pos[n];
                out.push((e[0] - ex) / end_sigma[0]);
                out.push((e[1] - ey) / end_sigma[1]);
                // Taken somewhere between the knees and above the head.
                out.push(((0.3 - e[2]).max(0.0) + (e[2] - 3.4).max(0.0)) / 0.3);
            }
            None => {}
        }
        Some(out)
    };

    // Starts: from the hitter toward the first sighting's ray at a few depths, at the speed
    // the chord formula gives for getting there in time.
    let p0 = [contact.feet[0], contact.feet[1], contact.z];
    let c = cam.centre();
    let ray = cam.ray(track.px[0]);
    let base = norm(sub(p0, c));
    let tau = (t_first - t_c0).max(1.0 / 60.0);
    let all = vec![true; n];
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut starts: Vec<V3> = [0.6, 0.8, 1.0, 1.25, 1.6]
        .iter()
        .filter_map(|depth| {
            let d = sub(add(c, scale(ray, base * depth)), p0);
            let dist = norm(d);
            (dist >= 0.05).then(|| {
                let s = chord_speed(dist, tau, terminal_mps).min(cfg.max_speed_mps);
                scale(d, s / dist)
            })
        })
        .collect();
    // ... and the one flight that gets from the hitter to the next in the time it took.
    if let Some(EndPrior::Player { t, x, y, .. }) = end {
        starts.extend(launch_to(p0, [x, y, 1.6], t - t_c0, terminal_mps));
    }
    for v in starts {
        let init = vec![p0[0], p0[1], p0[2], v[0], v[1], v[2], 0.0];
        if let Some((x, cost)) = levenberg_marquardt(init, |x| residual(x, &all), 25) {
            if best.as_ref().is_none_or(|b| cost < b.1) {
                best = Some((x, cost));
            }
        }
    }
    let (mut x, _) = best?;

    // Drop the points far from the fit, then refit once.
    let raw = |x: &[f64]| -> Option<Vec<f64>> {
        let t_c = t_c0 + x[6];
        let ts: Vec<f64> = track.t.iter().map(|t| t - t_c).collect();
        let at = simulate([x[0], x[1], x[2]], [x[3], x[4], x[5]], &ts, k);
        at.iter()
            .zip(&track.px)
            .map(|(p, o)| cam.project(*p).map(|q| q.dist(*o)))
            .collect()
    };
    let errs = raw(&x)?;
    let mut keep: Vec<bool> = errs.iter().map(|e| *e <= cfg.outlier_px).collect();
    if keep.iter().filter(|k| **k).count() < n - n / 3 {
        // Too many to drop: keep the best two thirds.
        let mut sorted = errs.clone();
        sorted.sort_by(f64::total_cmp);
        let cut = sorted[(n - n / 3).saturating_sub(1)];
        keep = errs.iter().map(|e| *e <= cut).collect();
    }
    if keep.iter().any(|k| !k) {
        if let Some((x2, _)) = levenberg_marquardt(x.clone(), |x| residual(x, &keep), 25) {
            x = x2;
        }
    }
    let r = residual(&x, &keep)?;
    let cost: f64 = r.iter().map(|v| v * v).sum();
    let errs = raw(&x)?;
    let inliers = keep.iter().filter(|k| **k).count();
    let rms_px = (errs
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(e, _)| e * e)
        .sum::<f64>()
        / inliers.max(1) as f64)
        .sqrt();

    // Laplace: covariance (JᵀJ)⁻¹, scaled up when the fit is worse than the noise model.
    let jac = jacobian(&|x| residual(x, &keep), &x, &r)?;
    let (m, np) = (r.len(), x.len());
    let mut jtj = vec![0.0; np * np];
    for row in 0..m {
        for i in 0..np {
            for j in 0..np {
                jtj[i * np + j] += jac[row * np + i] * jac[row * np + j];
            }
        }
    }
    let cov = invert(&jtj, np)?;
    let dof = (m as f64 - np as f64).max(1.0);
    let s2 = (cost / dof).max(1.0);
    let v = [x[3], x[4], x[5]];
    let speed = norm(v);
    let g = scale(v, 1.0 / speed.max(1e-9));
    let mut var = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            var += g[i] * cov[(3 + i) * np + 3 + j] * g[j];
        }
    }
    let sigma = (var.max(0.0) * s2).sqrt();

    let t_c = (t_c0 + x[6]).min(t_latest);
    let p = [x[0], x[1], x[2]];
    let t_stop = end_t.unwrap_or(track.t[n - 1]);
    let end_pos = simulate(p, v, &[(t_stop - t_c).max(0.0)], k)[0];
    let chord = end.map(|e| {
        let target = match e {
            EndPrior::Floor { .. } => [end_pos[0], end_pos[1], 0.0],
            EndPrior::Player { x, y, .. } => [x, y, end_pos[2]],
        };
        chord_speed(norm(sub(target, p)), e.t() - t_c, terminal_mps)
    });
    // Physical plausibility: hide a number that no shot of its kind reaches, one from a path
    // lofted high, and one extrapolated far back from where the shuttle was first seen.
    let path = {
        let span = (t_stop - t_c).max(0.0);
        let ts: Vec<f64> = (0..=40).map(|i| span * i as f64 / 40.0).collect();
        simulate(p, v, &ts, k)
    };
    let apex = path.iter().map(|q| q[2]).fold(p[2], f64::max);
    let smash = p[2] >= 2.0 && v[2] < 0.0;
    let cap = if apex > cfg.lofted_apex_m {
        cfg.lofted_cap_mps
    } else if smash {
        cfg.smash_cap_mps
    } else {
        cfg.other_cap_mps
    };
    let seen_mps = {
        let (a, b) = ((t_first - t_c - 0.005).max(0.0), t_first - t_c + 0.005);
        let q = simulate(p, v, &[a, b], k);
        norm(sub(q[1], q[0])) / (b - a)
    };
    // When both ends are anchored (contact + floor/receiver), speed is interpolated across the
    // whole flight rather than extrapolated from one end, and quadratic drag physically slows a
    // 130–145 km/h clear by ~3x in the first 0.25 s before first sighting.
    let held = (end.is_some() && inliers >= 10) || inliers >= ShotFit::LONG_TRACK;
    let max_extrap = if held {
        cfg.max_extrapolation * 1.75
    } else {
        cfg.max_extrapolation
    };
    let plausible = speed <= cap && speed <= max_extrap * seen_mps && toward_net * v[1] > 0.0;
    let confident = plausible
        && sigma <= cfg.max_rel_sigma * speed
        && rms_px <= cfg.max_rms_px
        && inliers >= cfg.min_inliers
        && speed <= cfg.max_speed_mps
        // The chord formula leaves gravity out: only a check on quick, flat shots.
        && (end_t.is_none_or(|te| te - t_c > cfg.chord_max_s)
            || chord.is_none_or(|c| (c / speed - 1.0).abs() <= cfg.chord_tol));
    if !t_c.is_finite()
        || !speed.is_finite()
        || !sigma.is_finite()
        || !rms_px.is_finite()
        || !p.iter().all(|c| c.is_finite())
        || !v.iter().all(|c| c.is_finite())
        || !end_pos.iter().all(|c| c.is_finite())
    {
        return None;
    }
    let fit = ShotFit {
        t: t_c,
        p,
        v,
        speed_mps: speed,
        sigma_mps: sigma,
        rms_px,
        inliers,
        chord_mps: chord,
        terminal_mps,
        end: end_pos,
        confident,
        held,
        cost,
    };
    Some((fit, cov.iter().map(|c| c * s2).collect()))
}

/// One shot of a rally for `chain_fit`.
#[derive(Clone, Debug)]
struct Link {
    track: Track,
    near: bool,
    /// Contact: where the hitter stands (in front of them), how unsure (court x and y, m).
    feet: [f64; 2],
    feet_sigma: [f64; 2],
    z: f64,
    z_sigma: f64,
    /// When it was hit: heard (tight) or somewhere before the first sighting.
    t: f64,
    t_sigma: f64,
    /// The next link's contact is where this flight ends.
    joined: bool,
    /// Else where it came down, when seen.
    floor: Option<(f64, Option<[f64; 2]>)>,
    /// Where the fit starts: contact position, velocity and time.
    start: [f64; 7],
}

/// A shot out of `chain_fit`: position, velocity and time of the contact, with the speed's
/// one-sigma uncertainty.
#[derive(Clone, Debug)]
struct Chained {
    p: V3,
    v: V3,
    t: f64,
    sigma: f64,
    rms_px: f64,
    inliers: usize,
    end: V3,
}

/// Fits a run of shots together: each flight ends where and when the next one starts. Every
/// contact is then held by the two flights that meet there, not just by the hitter's feet,
/// which are a metre or more off at the far end of a low camera's picture. Returns the shots
/// and the total cost.
fn chain_fit(
    cam: &Camera,
    links: &[Link],
    terminal_mps: f64,
    cfg: ShotFitConfig,
    iters: usize,
) -> Option<(Vec<Chained>, f64)> {
    const NET_Y: f64 = crate::Court::LENGTH / 2.0;
    // A flight ends on the racket the next one leaves from, within this (m).
    const JOIN_M: f64 = 0.08;
    let n = links.len();
    let kd = G / terminal_mps.powi(2);
    // Residuals of link `i` from its own 7 parameters and the next contact's (x, y, z, t).
    let residual =
        |i: usize, x: &[f64], nx: Option<&[f64; 4]>, keep: &[bool]| -> Option<Vec<f64>> {
            let l = &links[i];
            let t_first = l.track.t[0];
            let t_c = x[6].min(t_first - 0.004);
            let (p, v) = ([x[0], x[1], x[2]], [x[3], x[4], x[5]]);
            let mut ts: Vec<f64> = l.track.t.iter().map(|t| (t - t_c).max(0.0)).collect();
            let m = ts.len();
            let t_end = nx
                .map(|q| q[3])
                .or(l.floor.map(|f| f.0))
                .unwrap_or(l.track.t[m - 1]);
            let stop = (t_end - t_c).max(0.0);
            ts.push(stop);
            ts.push(stop + 1.0 / 15.0);
            for j in 1..12 {
                ts.push(stop * f64::from(j) / 12.0);
            }
            let mut order: Vec<usize> = (0..ts.len()).collect();
            order.sort_by(|&a, &b| ts[a].total_cmp(&ts[b]));
            let sorted: Vec<f64> = order.iter().map(|&j| ts[j]).collect();
            let at = simulate(p, v, &sorted, kd);
            let mut pos = vec![[0.0; 3]; ts.len()];
            for (j, &o) in order.iter().enumerate() {
                pos[o] = at[j];
            }
            let mut out = Vec::with_capacity(2 * m + 18);
            for j in 0..m {
                if !keep[j] {
                    out.extend([0.0, 0.0]);
                    continue;
                }
                let q = cam.project(pos[j])?;
                out.push(soft_l1(q.x - l.track.px[j].x, cfg.knee_px) / cfg.sigma_px);
                out.push(soft_l1(q.y - l.track.px[j].y, cfg.knee_px) / cfg.sigma_px);
            }
            out.push((p[0] - l.feet[0]) / l.feet_sigma[0]);
            out.push((p[1] - l.feet[1]) / l.feet_sigma[1]);
            out.push((p[2] - l.z) / l.z_sigma);
            out.push(soft_l1((x[6] - l.t) / l.t_sigma, 2.0));
            out.push((x[6] - t_first + 0.004).max(0.0) * 80.0);
            out.push(((0.1 - p[2]).max(0.0) + (p[2] - 3.4).max(0.0)) * 10.0);
            out.push((norm(v) - cfg.max_speed_mps).max(0.0) * cfg.speed_stiffness);
            let toward = if l.near { 1.0 } else { -1.0 };
            out.push((-toward * v[1]).max(0.0) / 0.5);
            let mut path: Vec<V3> = vec![p];
            path.extend(&pos[m + 2..]);
            path.push(pos[m]);
            let over = path.windows(2).find_map(|w| {
                let (da, db) = (w[0][1] - NET_Y, w[1][1] - NET_Y);
                (da * db <= 0.0 && da != db).then(|| w[0][2] + (w[1][2] - w[0][2]) * da / (da - db))
            });
            out.push(over.map_or(0.0, |z| (cfg.net_clear_m - z).max(0.0) / 0.1));
            let e = pos[m];
            let mut tail = [0.0; 4];
            if let Some(q) = nx {
                for j in 0..3 {
                    tail[j] = (e[j] - q[j]) / JOIN_M;
                }
            } else if let Some((_, lay)) = l.floor {
                tail[0] = ((e[2] - 0.5).max(0.0) + (-e[2]).max(0.0)) / cfg.floor_sigma_m;
                tail[1] = pos[m + 1][2].max(0.0) / cfg.floor_sigma_m;
                if let Some([lx, ly]) = lay {
                    tail[2] = (e[0] - lx) / cfg.rest_sigma_m;
                    tail[3] = (e[1] - ly) / cfg.rest_sigma_m;
                }
            }
            out.extend(tail);
            out.iter().all(|r| r.is_finite()).then_some(out)
        };
    let next_of = |x: &[f64], i: usize| -> Option<[f64; 4]> {
        (links[i].joined && i + 1 < n).then(|| {
            let b = (i + 1) * 7;
            [x[b], x[b + 1], x[b + 2], x[b + 6]]
        })
    };
    let cost_of = |x: &[f64], keep: &[Vec<bool>]| -> Option<f64> {
        let mut c = 0.0;
        for i in 0..n {
            let r = residual(i, &x[i * 7..i * 7 + 7], next_of(x, i).as_ref(), &keep[i])?;
            c += r.iter().map(|v| v * v).sum::<f64>();
        }
        Some(c)
    };
    // Normal equations (dense, but each link only touches its own and the next contact).
    let normal = |x: &[f64], keep: &[Vec<bool>]| -> Option<(Vec<f64>, Vec<f64>)> {
        let np = 7 * n;
        let (mut a, mut g) = (vec![0.0; np * np], vec![0.0; np]);
        for i in 0..n {
            let own = &x[i * 7..i * 7 + 7];
            let nx = next_of(x, i);
            let r0 = residual(i, own, nx.as_ref(), &keep[i])?;
            let mut cols: Vec<(usize, Vec<f64>)> = Vec::new();
            for j in 0..7 {
                let mut y = own.to_vec();
                let h = if j == 6 {
                    1e-5
                } else {
                    1e-5 * y[j].abs().max(1.0)
                };
                y[j] += h;
                let r = residual(i, &y, nx.as_ref(), &keep[i])?;
                cols.push((
                    i * 7 + j,
                    r.iter().zip(&r0).map(|(a, b)| (a - b) / h).collect(),
                ));
            }
            if let Some(q) = nx {
                for (j, at) in [(0, 0), (1, 1), (2, 2), (3, 6)] {
                    let mut y = q;
                    y[j] += 1e-5;
                    let r = residual(i, own, Some(&y), &keep[i])?;
                    cols.push((
                        (i + 1) * 7 + at,
                        r.iter().zip(&r0).map(|(a, b)| (a - b) / 1e-5).collect(),
                    ));
                }
            }
            for (ca, da) in &cols {
                g[*ca] += da.iter().zip(&r0).map(|(a, b)| a * b).sum::<f64>();
                for (cb, db) in &cols {
                    a[ca * np + cb] += da.iter().zip(db).map(|(a, b)| a * b).sum::<f64>();
                }
            }
        }
        Some((a, g))
    };
    let np = 7 * n;
    let mut x: Vec<f64> = links.iter().flat_map(|l| l.start).collect();
    let mut keep: Vec<Vec<bool>> = links.iter().map(|l| vec![true; l.track.t.len()]).collect();
    let mut cost = cost_of(&x, &keep)?;
    for round in 0..2 {
        let mut lambda = 1e-2;
        for _ in 0..iters {
            let (a, g) = normal(&x, &keep)?;
            let mut better = false;
            let before = cost;
            for _ in 0..6 {
                let mut m = a.clone();
                for i in 0..np {
                    m[i * np + i] += lambda * a[i * np + i].max(1e-6);
                }
                let step = solve(m, g.clone(), np);
                if let Some(d) = step {
                    let y: Vec<f64> = x.iter().zip(&d).map(|(x, d)| x - d).collect();
                    if let Some(c) = cost_of(&y, &keep).filter(|c| *c < cost) {
                        (x, cost) = (y, c);
                        lambda = (lambda * 0.2).max(1e-9);
                        better = true;
                        break;
                    }
                }
                lambda *= 6.0;
            }
            if !better || before - cost < 1e-3 * cost.max(1.0) {
                break;
            }
        }
        if round == 0 {
            // Points far from the whole are something else.
            for i in 0..n {
                let o = &x[i * 7..i * 7 + 7];
                let ts: Vec<f64> = links[i]
                    .track
                    .t
                    .iter()
                    .map(|t| (t - o[6]).max(0.0))
                    .collect();
                let at = simulate([o[0], o[1], o[2]], [o[3], o[4], o[5]], &ts, kd);
                let err: Vec<f64> = at
                    .iter()
                    .zip(&links[i].track.px)
                    .map(|(p, q)| cam.project(*p).map_or(1e9, |z| z.dist(*q)))
                    .collect();
                let mut s = err.clone();
                s.sort_by(f64::total_cmp);
                let cut = cfg.outlier_px.max(s[(s.len() * 2 / 3).min(s.len() - 1)]);
                keep[i] = err.iter().map(|e| *e <= cut).collect();
            }
            cost = cost_of(&x, &keep)?;
        }
    }
    // A point left out costs as much as the farthest one kept.
    let left = keep.iter().flatten().filter(|k| !**k).count() as f64;
    cost += left * (soft_l1(cfg.outlier_px, cfg.knee_px) / cfg.sigma_px).powi(2);
    let (a, _) = normal(&x, &keep)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = &x[i * 7..i * 7 + 7];
        let (p, v) = ([o[0], o[1], o[2]], [o[3], o[4], o[5]]);
        let speed = norm(v).max(1e-9);
        let mut g = vec![0.0; np];
        for j in 0..3 {
            g[i * 7 + 3 + j] = v[j] / speed;
        }
        let mut m = a.clone();
        for j in 0..np {
            m[j * np + j] += 1e-9;
        }
        let w = solve(m, g.clone(), np)?;
        let var: f64 = w.iter().zip(&g).map(|(a, b)| a * b).sum();
        let l = &links[i];
        let ts: Vec<f64> = l.track.t.iter().map(|t| (t - o[6]).max(0.0)).collect();
        let at = simulate(p, v, &ts, kd);
        let (mut sq, mut c) = (0.0, 0usize);
        for j in 0..ts.len() {
            if keep[i][j] {
                let z = cam.project(at[j])?;
                sq += z.dist(l.track.px[j]).powi(2);
                c += 1;
            }
        }
        let rms_px = (sq / c.max(1) as f64).sqrt();
        let stop = next_of(&x, i).map_or(l.track.t[l.track.t.len() - 1], |q| q[3]);
        out.push(Chained {
            p,
            v,
            t: o[6],
            sigma: (var.max(0.0)).sqrt() * (rms_px / (1.4 * cfg.sigma_px)).max(1.0),
            rms_px,
            inliers: c,
            end: simulate(p, v, &[(stop - o[6]).max(0.0)], kd)[0],
        });
    }
    Some((out, cost))
}

/// The rally's shots fitted together, a run of joined ones at a time (`chain_fit`). `None`
/// for a run that has no fit. Also what the fits leave unexplained, and the points behind it.
fn fit_chains(
    cam: &Camera,
    links: &[Link],
    terminal_mps: f64,
    cfg: ShotFitConfig,
    iters: usize,
) -> (Vec<Option<Chained>>, f64, f64) {
    const LONGEST: usize = 24;
    let mut out = Vec::with_capacity(links.len());
    let (mut cost, mut points) = (0.0, 0.0);
    let mut a = 0;
    while a < links.len() {
        let mut b = a;
        while b + 1 < links.len() && links[b].joined && b - a + 1 < LONGEST {
            b += 1;
        }
        let run = &links[a..=b];
        if let Some((fits, c)) = chain_fit(cam, run, terminal_mps, cfg, iters) {
            let n: usize = run.iter().map(|l| l.track.t.len()).sum();
            // A run that fits badly whatever the shuttle must not settle which one it is.
            cost += c.min(8.0 * n as f64);
            points += n as f64;
            out.extend(fits.into_iter().map(Some));
        } else {
            out.extend(run.iter().map(|_| None));
        }
        a = b + 1;
    }
    (out, cost, points)
}

/// Where the parabola through the samples (x, cost), weighted to the cheap ones, is lowest.
fn lowest(tried: &[(f64, f64)]) -> f64 {
    let Some(k) = (0..tried.len()).min_by(|&a, &b| tried[a].1.total_cmp(&tried[b].1)) else {
        return f64::NAN;
    };
    if k == 0 || k + 1 == tried.len() {
        return tried[k].0;
    }
    let ((x0, a), (x1, b), (x2, c)) = (tried[k - 1], tried[k], tried[k + 1]);
    let bend = (a - 2.0 * b + c).max(1e-9);
    x1 + ((x2 - x0) / 4.0 * (a - c) / bend).clamp(x0 - x1, x2 - x1)
}

/// The terminal speed (m/s) of the shuttles used in this match: the one at which its shots
/// explain what was seen best. Feather and plastic, slow and fast grades, warm and cold halls
/// differ by 10 % and more, which moves the speed of a clear off the racket by twice that.
/// Leaves every link starting from its fit at the usual speed.
fn match_terminal(cam: &Camera, links: &mut [Link], cfg: ShotFitConfig) -> f64 {
    // Measured on feather and plastic shuttles: 6.05-6.97 m/s (docs/perf/shuttle-speed-plan.md).
    const USUAL: f64 = 6.4;
    const SPREAD: f64 = 0.35;
    const STEP: f64 = 0.4;
    const RANGE: (f64, f64) = (6.0, 7.0);
    // This many shots settle it; more only take time.
    const ENOUGH: usize = 90;
    let (fits, _, _) = fit_chains(cam, links, USUAL, cfg, 25);
    for (l, q) in links.iter_mut().zip(fits) {
        if let Some(q) = q {
            l.start = [q.p[0], q.p[1], q.p[2], q.v[0], q.v[1], q.v[2], q.t];
        }
    }
    let mut n = links.len().min(ENOUGH);
    while n < links.len() && n > 1 && links[n - 1].joined {
        n -= 1;
    }
    let sample = &links[..n];
    let (_, cost, points) = fit_chains(cam, sample, USUAL, cfg, 8);
    if points < 60.0 {
        return USUAL;
    }
    // In units where the fits are as good as their noise.
    let unit = (cost / points).max(1.0);
    let tried: Vec<(f64, f64)> = (0..5)
        .map(|i| {
            let v = USUAL + STEP * (f64::from(i) - 2.0);
            let c = fit_chains(cam, sample, v, cfg, 12).1 / unit;
            (v, c + ((v - USUAL) / SPREAD).powi(2))
        })
        .collect();
    let v = lowest(&tried);
    v.clamp(RANGE.0, RANGE.1)
}

/// Who hit each flight and how fast, for a match with players on both sides: the hitters from
/// `hitters`, then each shot fitted from its contact to where the next one is hit (or where it
/// came down). Returns the shots and, per flight, whether it was one (a shuttle let go of
/// before a serve isn't, nor is the same shot found again). None without players on both sides.
pub fn rally_shots(
    cam: &Camera,
    flights: &[Flight],
    rest_spots: &[(f64, [f64; 2])],
    players: &[PlayerPath],
    audio_hits: &[f64],
    terminal_mps: f64,
    cfg: ShotFitConfig,
) -> Option<(Vec<Shot>, Vec<bool>)> {
    const NET_Y: f64 = crate::Court::LENGTH / 2.0;
    // The shuttle is back off a racket within this (s) of its last sighting.
    const NEXT_S: f64 = 0.9;
    // Slower than 15 km/h is no shot.
    const MIN_MPS: f64 = 15.0 / 3.6;
    let roster = Roster::new(players);
    if !roster.both_sides() {
        return None;
    }
    let who = hitters(cam, flights, players);
    let is_shot: Vec<bool> = who.iter().map(|h| !h.let_go && !h.goes_on).collect();
    let order: Vec<usize> = (0..flights.len()).filter(|&i| is_shot[i]).collect();
    let cam_c = cam.centre();
    // Whose racket on that side the point is nearest, in the picture.
    let player_at = |near: bool, t: f64, px: Px| -> Option<usize> {
        (0..players.len())
            .filter(|&i| roster.near(i, t) == near)
            .filter_map(|i| {
                let q = roster.feet(i, t).at;
                cam.project([q.x, q.y, 1.7]).map(|m| (i, m.dist(px)))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|b| b.0)
    };
    let lay_at = |t: f64| {
        rest_spots
            .iter()
            .find(|r| r.0 >= t - 0.1 && r.0 <= t + 1.5)
            .map(|r| r.1)
    };
    let front = |q: CourtPoint| {
        if q.y < NET_Y {
            (q.y + ContactPrior::REACH_M).min(NET_Y - 0.1)
        } else {
            (q.y - ContactPrior::REACH_M).max(NET_Y + 0.1)
        }
    };
    let mut out: Vec<Shot> = Vec::with_capacity(order.len());
    let mut links: Vec<Link> = Vec::with_capacity(order.len());
    // The shot after the one being fitted: its side, player, contact time and height.
    let mut next: Option<(bool, usize, f64, f64)> = None;
    for (k, &i) in order.iter().enumerate().rev() {
        let f = &flights[i];
        let near = who[i].near;
        // The whole shot, with the pieces found again.
        let mut track = f.track.clone();
        let mut last = f;
        for j in i + 1..flights.len() {
            if !who[j].goes_on {
                break;
            }
            last = &flights[j];
            if last.t0 > track.t[track.t.len() - 1] {
                track.t.extend(&last.track.t);
                track.px.extend(&last.track.px);
            }
        }
        let (t0, t_end) = (f.t0, *track.t.last()?);
        let Some(me) = player_at(near, t0, track.px[0]) else {
            next = None;
            continue;
        };
        // Where it went.
        let end_z = last.position(last.t_end, terminal_mps)[2];
        let taken = next.filter(|n| n.0 != near && (-0.1..=NEXT_S).contains(&(n.2 - t_end)));
        let end = if let Some((_, j, t, _)) = taken {
            let q = roster.feet(j, t);
            Some(EndPrior::Player {
                t: t.max(t_end),
                x: q.at.x,
                y: front(q.at),
                sigma: q.sigma,
            })
        } else if end_z < 0.4 {
            Some(EndPrior::Floor {
                t: t_end,
                at: lay_at(t_end),
            })
        } else if end_z < 0.85 {
            lay_at(t_end).map(|spot| EndPrior::Floor {
                t: t_end + ((end_z - 0.2).max(0.0) / 5.0).min(0.2),
                at: Some(spot),
            })
        } else {
            None
        };
        // When it was hit: a hit heard since the flight before ended, else in between.
        let before = k
            .checked_sub(1)
            .map(|j| flights[order[j]].t_end)
            .filter(|&e| t0 - e < 0.5 && t0 - e > 0.0);
        let room = before.map_or(0.2, |e| (t0 - e).clamp(0.04, 0.2));
        let unheard = (t0 - room / 2.0, (room / 2.0).clamp(0.03, 0.1));
        let mut times: Vec<(f64, f64)> = audio_hits
            .iter()
            .filter(|&&a| a <= t0 + 0.02 && a >= before.map_or(t0 - 0.4, |e| e - 0.05))
            .map(|&a| (a, 0.015))
            .collect();
        times.push(unheard);
        let fit_at = |(t, t_sigma): (f64, f64), cfg: ShotFitConfig| {
            let q = roster.feet(me, t);
            let mut c = ContactPrior::at_hitter(t, t_sigma, [q.at.x, q.at.y]);
            c.xy_sigma = q.sigma;
            let along = norm(sub([c.feet[0], c.feet[1], 1.5], cam_c));
            let z_ray = (cam_c[2] + along * cam.ray(track.px[0])[2]).clamp(0.4, 3.2);
            c.z = 0.5 * 1.8 + 0.5 * z_ray;
            c.z_sigma = 0.55;
            fit_shot(cam, &track, c, end, terminal_mps, cfg).map(|mut fit| {
                // A hit heard that fits as well is the better guess.
                if t_sigma > 0.02 {
                    fit.cost += 9.0;
                }
                fit
            })
        };
        let best = |cfg: ShotFitConfig| {
            times
                .iter()
                .filter_map(|&t| fit_at(t, cfg))
                .min_by(|a, b| a.cost.total_cmp(&b.cost))
        };
        let mut fit = best(cfg);
        if let Some(q) = &fit {
            // Faster than such a shot goes: when one just within reason looks the same in the
            // picture, it is the likelier, though not a sure one.
            let smash = q.p[2] >= 2.0 && q.v[2] < 0.0;
            let cap = if smash {
                cfg.smash_cap_mps
            } else {
                cfg.other_cap_mps
            };
            if q.speed_mps > cap && q.speed_mps <= 1.5 * cap {
                let within = ShotFitConfig {
                    max_speed_mps: 0.95 * cap,
                    speed_stiffness: 3.0,
                    ..cfg
                };
                if let Some(mut w) = best(within).filter(|w| {
                    w.speed_mps <= cap && w.rms_px <= cfg.max_rms_px.max(1.3 * q.rms_px)
                }) {
                    w.confident = false;
                    fit = Some(w);
                }
            }
        }
        if let Some(q) = fit.as_mut().filter(|_| end.is_none()) {
            // Only the contact pins it: depth along the line of sight is weakly held, so ask
            // for a tighter band before showing it.
            q.confident &= q.sigma_mps <= cfg.max_rel_sigma_one_end * q.speed_mps;
        }
        let toward_net = if near { 1.0 } else { -1.0 };
        let believable = |q: &ShotFit| {
            let smash = q.p[2] >= 2.0 && q.v[2] < 0.0;
            let cap = if smash {
                cfg.smash_cap_mps
            } else {
                cfg.other_cap_mps
            };
            (MIN_MPS..=cap).contains(&q.speed_mps)
                && toward_net * q.v[1] > 0.5
                && q.p[2] < 3.5
                && q.rms_px <= 3.0 * cfg.max_rms_px
        };
        if let (Some((_, j, t2, z2)), false) = (taken, fit.as_ref().is_some_and(believable)) {
            // The picture doesn't settle it, but the two hits do: one launch gets there in time.
            // The hit may have come a little sooner, and the next a little later, than guessed.
            let t1 = fit
                .as_ref()
                .map_or(unheard.0, |q| q.t)
                .clamp(t0 - 0.3, t0 - 0.01);
            let (a, b) = (roster.feet(me, t1).at, roster.feet(j, t2).at);
            let p = [a.x, front(a), 1.7];
            let to = [b.x, front(b), z2];
            let launch = [0.0, 0.05, 0.1, 0.15].iter().find_map(|late| {
                let v = launch_to(p, to, t2 - t1 + late, terminal_mps)?;
                let cap = if v[2] < 0.0 {
                    cfg.smash_cap_mps
                } else {
                    cfg.other_cap_mps
                };
                (MIN_MPS..=cap).contains(&norm(v)).then_some(v)
            });
            if let Some(v) = launch {
                let speed = norm(v);
                fit = Some(ShotFit {
                    t: t1,
                    p,
                    v,
                    speed_mps: speed,
                    sigma_mps: 0.25 * speed,
                    rms_px: fit.as_ref().map_or(0.0, |q| q.rms_px),
                    inliers: 0,
                    chord_mps: None,
                    end: to,
                    confident: false,
                    held: true,
                    cost: f64::INFINITY,
                    terminal_mps,
                });
            }
        }
        let (t_hit, contact) = fit.as_ref().map_or_else(
            || {
                let q = roster.feet(me, unheard.0).at;
                (unheard.0, [q.x, front(q), 1.7])
            },
            |q| (q.t, q.p),
        );
        next = Some((near, me, t_hit, contact[2].clamp(0.3, 2.8)));
        {
            let q = roster.feet(me, t_hit);
            let m = |dx: f64, dy: f64| {
                let (a, b) = (
                    cam.project([q.at.x, q.at.y, 0.0]),
                    cam.project([q.at.x + dx, q.at.y + dy, 0.0]),
                );
                a.zip(b).map_or(1.0, |(a, b)| 0.1 / a.dist(b).max(1e-3))
            };
            let reach = 0.5f64.hypot(q.sigma - 0.6);
            let heard = audio_hits
                .iter()
                .copied()
                .filter(|a| (a - t_hit).abs() < 0.035)
                .min_by(|a, b| (a - t_hit).abs().total_cmp(&(b - t_hit).abs()));
            let along = norm(sub([q.at.x, front(q.at), 1.5], cam_c));
            let z_ray = (cam_c[2] + along * cam.ray(track.px[0])[2]).clamp(0.4, 3.2);
            let v0 = fit.as_ref().map_or([0.0, toward_net * 12.0, 3.0], |f| f.v);
            links.push(Link {
                track: track.clone(),
                near,
                feet: [q.at.x, front(q.at)],
                feet_sigma: [
                    reach.hypot(4.0 * m(0.1, 0.0)),
                    reach.hypot(4.0 * m(0.0, 0.1)),
                ],
                z: 0.5 * 1.8 + 0.5 * z_ray,
                z_sigma: 0.6,
                t: heard.unwrap_or(unheard.0),
                t_sigma: if heard.is_some() {
                    0.015
                } else {
                    unheard.1.max(0.04)
                },
                joined: taken.is_some(),
                floor: match end {
                    Some(EndPrior::Floor { t, at }) => Some((t, at)),
                    _ => None,
                },
                start: [
                    contact[0], contact[1], contact[2], v0[0], v0[1], v0[2], t_hit,
                ],
            });
        }
        out.push(Shot {
            t_hit,
            slot: players[me].slot,
            speed_mps: fit.as_ref().map_or(norm(f.v0), |q| q.speed_mps),
            first_seen_mps: fit.as_ref().map_or(norm(f.v0), |q| q.speed_at(t0)),
            contact,
            flight: f.clone(),
            fit,
        });
    }
    out.reverse();
    links.reverse();
    // The shots one by one are only a start: together, and with this match's own shuttle, they
    // hold each other.
    let vt = match_terminal(cam, &mut links, cfg);
    let cap_of = |q: &Chained| {
        if q.p[2] >= 2.0 && q.v[2] < 0.0 {
            cfg.smash_cap_mps
        } else if is_far(q.p, q.end) {
            cfg.far_cap_mps
        } else {
            cfg.other_cap_mps
        }
    };
    let (fits, _, _) = fit_chains(cam, &links, vt, cfg, 25);
    for (i, q) in fits.into_iter().enumerate() {
        let Some(q) = q else { continue };
        let speed = norm(q.v);
        let toward_net = if links[i].near { 1.0 } else { -1.0 };
        let fair = (MIN_MPS..=cap_of(&q)).contains(&speed)
            && toward_net * q.v[1] > 0.5
            && q.p[2] < 3.5
            && q.rms_px <= 3.0 * cfg.max_rms_px;
        if !fair {
            // Faster than such a shot goes, or no shot at all: what it gave alone, held to the
            // cap, stays as an estimate. Its neighbours keep the contacts the free fit found;
            // holding it back in the chain would drag them along.
            if let Some(f) = out[i].fit.as_mut() {
                f.confident = false;
            }
            continue;
        }
        let fit = ShotFit {
            t: q.t,
            p: q.p,
            v: q.v,
            speed_mps: speed,
            sigma_mps: q.sigma,
            rms_px: q.rms_px,
            inliers: q.inliers,
            chord_mps: None,
            end: q.end,
            confident: q.sigma <= cfg.max_rel_sigma * speed
                && q.rms_px <= cfg.max_rms_px
                && q.inliers >= cfg.min_inliers,
            held: links[i].joined || q.inliers >= ShotFit::LONG_TRACK,
            cost: 0.0,
            terminal_mps: vt,
        };
        let s = &mut out[i];
        // `t_hit` stays: rallies and winners are read from it.
        s.contact = q.p;
        s.speed_mps = speed;
        s.first_seen_mps = fit.speed_at(s.flight.t0);
        s.fit = Some(fit);
    }
    Some((out, is_shot))
}

/// Fits every shot from its contact (`fit_shot`), for the speed off the racket. The contact
/// time is the hit heard just before the first sighting when there is one (±15 ms), else the
/// traced contact (±60 ms); the place is in front of the hitter's feet. The flight's end is
/// pinned too when known: the floor point under the last sighting when the shuttle was seen
/// coming down, else the next shot's hitter when the next shot starts as this flight ends.
/// `t_hit` and the rest of each shot are left as they were.
#[allow(clippy::too_many_arguments)]
pub fn fit_shots(
    cam: &Camera,
    shots: &mut [Shot],
    flight_starts: &[f64],
    rest_spots: &[(f64, [f64; 2])],
    players: &[PlayerPath],
    audio_hits: &[f64],
    terminal_mps: f64,
    cfg: ShotFitConfig,
) {
    let feet_of = |slot: u32, t: f64| {
        players
            .iter()
            .filter(|p| p.slot == slot)
            .find_map(|p| p.at(t, 0.5))
    };
    let cam_c = cam.centre();
    let contact_for = |t: f64, sigma: f64, feet: CourtPoint, first_px: Option<Px>| {
        let mut c = ContactPrior::at_hitter(t, sigma, [feet.x, feet.y]);
        if let Some(px) = first_px {
            let r = cam.ray(px);
            let along = norm(sub([c.feet[0], c.feet[1], 1.5], cam_c));
            let z_ray = (cam_c[2] + along * r[2]).clamp(0.4, 3.2);
            c.z = 0.5 * 1.8 + 0.5 * z_ray;
            c.z_sigma = 0.55;
        }
        c
    };
    let heard_near = |t: f64, from: f64, to: f64| {
        audio_hits
            .iter()
            .copied()
            .filter(|&a| a >= from && a <= to)
            .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
    };
    // Where the shuttle lay when it came to rest within 1.5 s of `t`.
    let lay_at = |t: f64| {
        rest_spots
            .iter()
            .find(|r| r.0 >= t - 0.1 && r.0 <= t + 1.5)
            .map(|r| r.1)
    };
    let half = |y: f64| y < crate::Court::LENGTH / 2.0;
    let end_for = |i: usize, slot_me: u32, t_hit_me: f64, shots_ref: &[Shot]| -> Option<EndPrior> {
        let f = &shots_ref[i].flight;
        let last = *f.track.px.last()?;
        let end_z = f.position(f.t_end, terminal_mps)[2];
        if end_z < 0.4 {
            // Seen coming down.
            return Some(EndPrior::Floor {
                t: f.t_end,
                at: lay_at(f.t_end),
            });
        }
        // Taken by the next shot's hitter (the other side) as this flight ends.
        let mine = feet_of(slot_me, t_hit_me);
        let next = shots_ref
            .iter()
            .filter(|n| n.t_hit > t_hit_me)
            .min_by(|a, b| a.t_hit.total_cmp(&b.t_hit))
            .filter(|n| {
                let opp = mine
                    .zip(feet_of(n.slot, n.t_hit))
                    .is_none_or(|(a, b)| half(a.y) != half(b.y));
                n.slot != slot_me && opp && (f.t_end - 0.15..=f.t_end + 0.85).contains(&n.t_hit)
            });
        let (slot, t) = match next {
            Some(n) => (
                n.slot,
                heard_near(n.t_hit, n.t_hit - 0.1, n.t_hit + 0.1).unwrap_or(n.t_hit),
            ),
            None => {
                // Not traced, but hit back all the same (heard, or a flight starts as this
                // one ends): by the player across the net the last sighting points at.
                let heard = heard_near(f.t_end, f.t_end - 0.1, f.t_end + 0.4);
                let flies_on = flight_starts
                    .iter()
                    .any(|&t0| t0 > f.t0 && (f.t_end - 0.1..=f.t_end + 0.7).contains(&t0));
                if heard.is_none() && !flies_on {
                    if end_z < 0.85 {
                        if let Some(spot) = lay_at(f.t_end) {
                            return Some(EndPrior::Floor {
                                t: f.t_end + ((end_z - 0.2).max(0.0) / 5.0).min(0.2),
                                at: Some(spot),
                            });
                        }
                    }
                    return None;
                }
                let mine = mine?;
                let (c, r) = (cam.centre(), cam.ray(last));
                let slot = players
                    .iter()
                    .filter(|p| p.slot != slot_me)
                    .filter_map(|p| p.at(f.t_end, 0.5).map(|q| (p.slot, q)))
                    .filter(|(_, q)| half(q.y) != half(mine.y))
                    .map(|(slot, q)| {
                        // Distance from the player (at 1.5 m) to the last sighting's ray.
                        let d = sub([q.x, q.y, 1.5], c);
                        (slot, norm(sub(d, scale(r, dot(d, r)))))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))?
                    .0;
                (slot, heard.unwrap_or(f.t_end).max(f.t_end))
            }
        };
        let feet = feet_of(slot, t)?;
        let toward_net = (crate::Court::LENGTH / 2.0 - feet.y).signum();
        let net_y = crate::Court::LENGTH / 2.0;
        let ry = if toward_net > 0.0 {
            (feet.y + ContactPrior::REACH_M).min(net_y - 0.1)
        } else {
            (feet.y - ContactPrior::REACH_M).max(net_y + 0.1)
        };
        Some(EndPrior::Player {
            t: t.max(f.t_end),
            x: feet.x,
            y: ry,
            sigma: 0.0,
        })
    };
    let ends: Vec<Option<EndPrior>> = (0..shots.len())
        .map(|i| end_for(i, shots[i].slot, shots[i].t_hit, shots))
        .collect();
    for i in 0..shots.len() {
        let mut end = ends[i];
        let first_px = shots[i].flight.track.px.first().copied();
        let Some(feet) = feet_of(shots[i].slot, shots[i].t_hit) else {
            continue;
        };
        let t0 = shots[i].flight.t0;
        let heard = heard_near(shots[i].t_hit, t0 - 0.35, t0 + 0.02);
        let (t, sigma) = heard.map_or((shots[i].t_hit, 0.06), |a| (a, 0.015));
        let contact = contact_for(t, sigma, feet, first_px);
        let mut fit = fit_shot(cam, &shots[i].flight.track, contact, end, terminal_mps, cfg);
        // If the assigned hitter was on the wrong side of the net (e.g. a near player standing
        // along the camera ray in front of a far hitter), try the player across the net on that ray.
        let wrong_dir = fit.as_ref().is_none_or(|q| {
            let tn = (crate::Court::LENGTH / 2.0 - contact.feet[1]).signum();
            !q.confident && tn * q.v[1] <= 0.1
        });
        if wrong_dir {
            if let Some(px0) = first_px {
                let r = cam.ray(px0);
                let alt = players
                    .iter()
                    .filter_map(|p| {
                        let q = p.at(t, 0.5)?;
                        if half(q.y) == half(feet.y) {
                            return None;
                        }
                        let tn = (crate::Court::LENGTH / 2.0 - q.y).signum();
                        let at = [q.x, q.y + tn * ContactPrior::REACH_M, 1.8];
                        let d = sub(at, cam_c);
                        let along = dot(d, r);
                        let perp = norm(sub(d, scale(r, along)));
                        (perp <= RAY_REACH_M * 1.35 && along > 0.0).then_some((p.slot, q, perp))
                    })
                    .min_by(|a, b| a.2.total_cmp(&b.2));
                if let Some((alt_slot, alt_feet, _)) = alt {
                    let alt_end = end_for(i, alt_slot, t, shots);
                    let alt_c = contact_for(t, sigma, alt_feet, first_px);
                    if let Some(alt_fit) = fit_shot(
                        cam,
                        &shots[i].flight.track,
                        alt_c,
                        alt_end,
                        terminal_mps,
                        cfg,
                    ) {
                        let alt_tn = (crate::Court::LENGTH / 2.0 - alt_c.feet[1]).signum();
                        if alt_fit.confident
                            || (alt_tn * alt_fit.v[1] > 0.2
                                && fit.as_ref().is_none_or(|q| alt_fit.rms_px < q.rms_px))
                        {
                            shots[i].slot = alt_slot;
                            shots[i].t_hit = t;
                            end = alt_end;
                            fit = Some(alt_fit);
                        }
                    }
                }
            }
        }
        if end.is_none() {
            // Fitted down to the floor by the last sighting: a landing after all, so fit again
            // with it coming down there.
            let t_end = shots[i].flight.t_end;
            let floor = fit
                .as_ref()
                .filter(|q| q.end[2] < 0.6)
                .map(|_| EndPrior::Floor {
                    t: t_end,
                    at: lay_at(t_end),
                });
            if let Some(e) = floor {
                if let Some(cur_feet) = feet_of(shots[i].slot, shots[i].t_hit) {
                    let c2 = contact_for(t, sigma, cur_feet, first_px);
                    fit = fit_shot(cam, &shots[i].flight.track, c2, Some(e), terminal_mps, cfg)
                        .or(fit);
                }
            } else if let Some(q) = fit.as_mut() {
                // Only the contact pins it: depth along the line of sight is weakly held, so ask
                // for a tighter band before showing it.
                q.confident &= q.sigma_mps <= cfg.max_rel_sigma_one_end * q.speed_mps;
            }
        }
        shots[i].fit = fit;
    }
}

/// Times the shuttle lay still on our court's floor (start, end; s): a chain of candidates
/// that stays within 20 px for at least `min_frames` frames, on the floor inside the court
/// (half a metre of margin). After a landing the shuttle lies there until someone picks it
/// up, so the rally is over. Only for a learned detector's points (a frame difference never
/// sees something lying still).
pub fn rests(blobs: &[Blob], cam: &Camera, min_frames: u32) -> Vec<(f64, f64)> {
    rests_at(blobs, cam, min_frames)
        .into_iter()
        .map(|r| (r.0, r.1))
        .collect()
}

/// `rests`, with where on the floor the shuttle lay (court m).
pub fn rests_at(blobs: &[Blob], cam: &Camera, min_frames: u32) -> Vec<(f64, f64, [f64; 2])> {
    rests_within(blobs, cam, min_frames, 0.5)
}

/// `rests_at`, up to `margin` (m) outside the court's lines.
fn rests_within(
    blobs: &[Blob],
    cam: &Camera,
    min_frames: u32,
    margin: f64,
) -> Vec<(f64, f64, [f64; 2])> {
    struct Chain {
        anchor: Px,
        last: Px,
        first_frame: u32,
        last_frame: u32,
        t0: f64,
        t1: f64,
        n: u32,
    }
    let mut sorted: Vec<&Blob> = blobs.iter().collect();
    sorted.sort_by_key(|b| b.frame);
    let mut open: Vec<Chain> = Vec::new();
    let mut done: Vec<Chain> = Vec::new();
    for b in sorted {
        let p = Px::new(b.x, b.y);
        let (still, gone): (Vec<Chain>, Vec<Chain>) =
            open.into_iter().partition(|c| b.frame <= c.last_frame + 3);
        done.extend(gone);
        open = still;
        if let Some(c) = open
            .iter_mut()
            .find(|c| c.last_frame < b.frame && c.last.dist(p) <= 6.0 && c.anchor.dist(p) <= 20.0)
        {
            c.last = p;
            c.last_frame = b.frame;
            c.t1 = b.t;
            c.n += 1;
        } else {
            open.push(Chain {
                anchor: p,
                last: p,
                first_frame: b.frame,
                last_frame: b.frame,
                t0: b.t,
                t1: b.t,
                n: 1,
            });
        }
    }
    done.extend(open);
    let centre = cam.centre();
    let mut out: Vec<(f64, f64, [f64; 2])> = done
        .into_iter()
        .filter(|c| {
            c.last_frame - c.first_frame + 1 >= min_frames
                && c.n * 4 >= (c.last_frame - c.first_frame + 1) * 3
        })
        .filter(|c| {
            let r = cam.ray(c.anchor);
            if r[2] >= -1e-6 {
                return false;
            }
            let f = add(centre, scale(r, -centre[2] / r[2]));
            (-margin..crate::Court::WIDTH + margin).contains(&f[0])
                && (-margin..crate::Court::LENGTH + margin).contains(&f[1])
        })
        .map(|c| {
            let r = cam.ray(c.anchor);
            let f = add(centre, scale(r, -centre[2] / r[2]));
            (c.t0, c.t1, [f[0], f[1]])
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Everything above, streamed: push every frame, then `finish`. Blobs are linked and fitted
/// in overlapping windows so memory stays bounded on long videos.
pub struct ShuttleWatcher {
    cam: Camera,
    spotter: Spotter,
    blobs: Vec<Blob>,
    /// Frame index where the current window starts.
    window_start: u32,
    flights: Vec<Flight>,
    /// Fed by a learned detector (`push_points`) rather than luma frames.
    learned: bool,
    /// When the shuttle lay on our floor (see `rests`), learned detector only.
    rests: Vec<(f64, f64)>,
    /// Where it lay (court m), same order as `rests`.
    rest_spots: Vec<[f64; 2]>,
    /// When and where it lay on the floor, well outside the lines too (see `landing`). Apart
    /// from `rests`, which rallies are split by.
    floor_spots: Vec<(f64, f64, [f64; 2])>,
    /// Starts (`t0`) of the last `finish`'s flights that were no shot (see `rally_shots`).
    pub not_shots: Vec<f64>,
    pub link: LinkConfig,
    pub flight: FlightConfig,
    pub shot: ShotConfig,
}

/// Everything a watcher has gathered so far, to carry on after the app closed (the last two
/// decoded frames are not kept: they are 4 MB, and losing them costs two frames).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WatcherState {
    frames: u32,
    window_start: u32,
    blobs: Vec<Blob>,
    flights: Vec<Flight>,
    #[serde(default)]
    learned: bool,
    #[serde(default)]
    rests: Vec<(f64, f64)>,
    #[serde(default)]
    rest_spots: Vec<[f64; 2]>,
    #[serde(default)]
    floor_spots: Vec<(f64, f64, [f64; 2])>,
}

/// Flights last at most ~2.5 s, so windows overlap by this many frames.
const WINDOW: u32 = 450;
const OVERLAP: u32 = 90;

impl ShuttleWatcher {
    pub fn new(cam: Camera, width: usize, height: usize, flipped: bool) -> Self {
        let roi = airspace_roi(&cam, 12.0, width as f64, height as f64);
        Self {
            spotter: Spotter::new(SpotConfig::default(), width, height, flipped, roi),
            cam,
            blobs: Vec::new(),
            window_start: 0,
            flights: Vec::new(),
            learned: false,
            rests: Vec::new(),
            rest_spots: Vec::new(),
            floor_spots: Vec::new(),
            not_shots: Vec::new(),
            link: LinkConfig::default(),
            flight: FlightConfig::default(),
            shot: ShotConfig::default(),
        }
    }

    pub fn camera(&self) -> &Camera {
        &self.cam
    }

    pub fn push(&mut self, t: f64, luma: Vec<u8>, boxes: &[[f64; 4]]) {
        let new = self.spotter.push(t, luma, boxes);
        let Some(frame) = new.first().map(|b| b.frame) else {
            return;
        };
        self.blobs.extend(new);
        if frame >= self.window_start + WINDOW {
            self.process(false);
        }
    }

    /// Flight gates for points from a learned detector: they are the shuttle, not noise, so a
    /// shuttle moving slowly across the picture (a clear flying away from the camera, the top
    /// of a lob) is kept.
    pub fn learned_flight_config() -> FlightConfig {
        FlightConfig {
            min_step_px: 1.5,
            min_span_px: 30.0,
            min_points: 6,
            ..FlightConfig::default()
        }
    }

    /// One frame's shuttle candidates from a learned detector (display px), instead of the
    /// luma plane: the frame difference is skipped, only our court's airspace is kept. Push
    /// every frame in order, with an empty list when nothing was seen.
    pub fn push_points(&mut self, t: f64, points: &[Px]) {
        if !self.learned {
            self.learned = true;
            self.flight = Self::learned_flight_config();
        }
        let frame = self.spotter.count;
        self.spotter.count += 1;
        let roi = self.spotter.roi.as_ref();
        self.blobs.extend(
            points
                .iter()
                .filter(|p| roi.is_none_or(|r| inside_polygon(r, **p)))
                .map(|p| Blob {
                    frame,
                    t,
                    x: p.x,
                    y: p.y,
                    area: 1,
                }),
        );
        if frame >= self.window_start + WINDOW {
            self.process(false);
        }
    }

    /// What has been gathered so far, as JSON (see `restore_state`). Anything that isn't a
    /// number is left out: JSON would hold it as `null`, and one is enough for the whole state
    /// to be refused when it's read back.
    pub fn save_state(&self) -> String {
        // Rests and where they were go together (`finish` pairs them by index).
        let (mut rests, mut rest_spots) = (Vec::new(), Vec::new());
        for (i, r) in self.rests.iter().enumerate() {
            let spot = self.rest_spots.get(i);
            let ok = r.0.is_finite()
                && r.1.is_finite()
                && spot.is_none_or(|s| s.iter().all(|c| c.is_finite()));
            if ok {
                rests.push(*r);
                rest_spots.extend(spot);
            }
        }
        let state = WatcherState {
            frames: self.spotter.count,
            window_start: self.window_start,
            blobs: self
                .blobs
                .iter()
                .filter(|b| b.t.is_finite() && b.x.is_finite() && b.y.is_finite())
                .copied()
                .collect(),
            flights: self
                .flights
                .iter()
                .filter(|f| f.is_finite())
                .cloned()
                .collect(),
            learned: self.learned,
            rests,
            rest_spots,
            floor_spots: self
                .floor_spots
                .iter()
                .filter(|s| [s.0, s.1, s.2[0], s.2[1]].iter().all(|c| c.is_finite()))
                .copied()
                .collect(),
        };
        serde_json::to_string(&state).unwrap_or_default()
    }

    /// Picks up from `save_state`; the next frame pushed is the one after the saved ones.
    /// False (and nothing changed) when the JSON isn't a saved state.
    pub fn restore_state(&mut self, json: &str) -> bool {
        let Ok(state) = serde_json::from_str::<WatcherState>(json) else {
            return false;
        };
        self.spotter.resume_at(state.frames);
        self.window_start = state.window_start;
        self.blobs = state.blobs;
        self.flights = state.flights;
        self.rests = state.rests;
        self.rest_spots = state.rest_spots;
        self.floor_spots = state.floor_spots;
        if state.learned {
            self.learned = true;
            self.flight = Self::learned_flight_config();
        }
        true
    }

    /// Links and fits the current window. Tracks starting in the overlap are left for the next.
    fn process(&mut self, last: bool) {
        let cut = self.window_start + WINDOW - OVERLAP;
        let tracks = link(&self.blobs, self.link);
        let mut fresh: Vec<Flight> = Vec::new();
        for tr in &tracks {
            let starts_here = self
                .blobs
                .iter()
                .find(|b| b.t == tr.t[0] && b.x == tr.px[0].x && b.y == tr.px[0].y)
                .is_some_and(|b| last || b.frame < cut);
            if starts_here {
                fresh.extend(fit_flight(&self.cam, tr, self.flight));
            }
        }
        self.flights.extend(fresh);
        if self.learned {
            // A rest running into the overlap is found again by the next window: keep the first.
            let seen_to = self.rests.last().map_or(f64::NEG_INFINITY, |r| r.1);
            for r in rests_at(&self.blobs, &self.cam, 10) {
                let starts_here = last || self.blobs.iter().any(|b| b.t == r.0 && b.frame < cut);
                if starts_here && r.0 > seen_to {
                    self.rests.push((r.0, r.1));
                    self.rest_spots.push(r.2);
                }
            }
            let seen_to = self.floor_spots.last().map_or(f64::NEG_INFINITY, |r| r.1);
            for r in rests_within(&self.blobs, &self.cam, 10, landing::MARGIN_M) {
                let starts_here = last || self.blobs.iter().any(|b| b.t == r.0 && b.frame < cut);
                if starts_here && r.0 > seen_to {
                    self.floor_spots.push(r);
                }
            }
        }
        self.blobs.retain(|b| b.frame >= cut);
        self.window_start = cut;
    }

    /// When the shuttle lay still on our court's floor (start, end; s), found so far.
    pub fn shuttle_rests(&self) -> &[(f64, f64)] {
        &self.rests
    }

    /// Where the far side's shots came down on the near half, from what `finish` returned.
    /// Apart from `finish`, which runs again and again while a video is being read.
    pub fn landings(
        &self,
        flights: &[Flight],
        shots: &[Shot],
        players: &[PlayerPath],
        audio_hits: &[f64],
    ) -> Vec<landing::FloorPoint> {
        self.finder(flights, shots, players, audio_hits).landings()
    }

    /// `l` as guessed from no more than was seen until `cut_s` before its last sighting: what
    /// could be known while the shuttle was still in the air. For the eval.
    pub fn landing_seen_until(
        &self,
        flights: &[Flight],
        shots: &[Shot],
        players: &[PlayerPath],
        audio_hits: &[f64],
        l: &landing::FloorPoint,
        cut_s: f64,
    ) -> Option<landing::FloorPoint> {
        self.finder(flights, shots, players, audio_hits)
            .seen_until(l, cut_s)
    }

    fn finder<'a>(
        &'a self,
        flights: &'a [Flight],
        shots: &[Shot],
        players: &'a [PlayerPath],
        audio_hits: &'a [f64],
    ) -> landing::Finder<'a> {
        // This match's own shuttle, when its shots told it.
        let terminal_mps = shots
            .iter()
            .find_map(|s| s.fit.as_ref().map(|q| q.terminal_mps))
            .unwrap_or(self.flight.terminal_mps);
        landing::Finder::new(
            &self.cam,
            flights,
            &self.floor_spots,
            players,
            audio_hits,
            terminal_mps,
        )
    }

    /// All flights, and the shots among them traced back to a player.
    pub fn finish(
        &mut self,
        players: &[PlayerPath],
        audio_hits: &[f64],
    ) -> (Vec<Flight>, Vec<Shot>) {
        self.process(true);
        self.blobs.clear();
        let flights = dedupe(std::mem::take(&mut self.flights), self.flight.terminal_mps);
        let spots: Vec<(f64, [f64; 2])> = self
            .rests
            .iter()
            .zip(&self.rest_spots)
            .map(|(r, p)| (r.0, *p))
            .collect();
        if let Some((shots, is_shot)) = rally_shots(
            &self.cam,
            &flights,
            &spots,
            players,
            audio_hits,
            self.flight.terminal_mps,
            ShotFitConfig::default(),
        ) {
            self.not_shots = flights
                .iter()
                .zip(is_shot)
                .filter(|(_, shot)| !shot)
                .map(|(f, _)| f.t0)
                .collect();
            return (flights, shots);
        }
        self.not_shots.clear();
        let mut shots = shots(
            &flights,
            players,
            audio_hits,
            self.flight.terminal_mps,
            self.shot,
        );
        let by_ray = shots_by_ray(
            &self.cam,
            &flights,
            &shots,
            players,
            audio_hits,
            RAY_REACH_M,
        );
        shots.extend(by_ray);
        shots.sort_by(|a, b| a.t_hit.total_cmp(&b.t_hit));
        let starts: Vec<f64> = flights.iter().map(|f| f.t0).collect();
        fit_shots(
            &self.cam,
            &mut shots,
            &starts,
            &spots,
            players,
            audio_hits,
            self.flight.terminal_mps,
            ShotFitConfig::default(),
        );
        (flights, shots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_camera() -> Camera {
        // Behind the near baseline, 1.2 m up, looking down the court and slightly down.
        let pitch: f64 = 0.08;
        // Camera axes in world coordinates: x right, y down, z forward.
        let fwd = [0.0, pitch.cos(), -pitch.sin()];
        let right = [1.0, 0.0, 0.0];
        let down = cross(fwd, right);
        let rot = [right, down, fwd];
        let centre = [3.05, -3.3, 1.2];
        let trans = scale(mat_vec(&rot, centre), -1.0);
        Camera {
            focal_px: 940.0,
            cx: 960.0,
            cy: 540.0,
            rot,
            trans,
            rms_px: 0.0,
        }
    }

    fn seen(cam: &Camera, t0: f64, n: usize, at: impl Fn(f64) -> V3) -> Flight {
        let t: Vec<f64> = (0..n).map(|i| t0 + i as f64 / 30.0).collect();
        let px = t
            .iter()
            .map(|t| cam.project(at(t - t0)).expect("seen"))
            .collect();
        Flight {
            t0,
            p0: at(0.0),
            v0: scale(sub(at(0.01), at(0.0)), 100.0),
            t_end: t[n - 1],
            rms_px: 0.0,
            track: Track { t, px },
        }
    }

    fn standing(slot: u32, x: f64, y: f64) -> PlayerPath {
        PlayerPath {
            slot,
            samples: (0..200)
                .map(|i| (i as f64 * 0.1, Some(CourtPoint::new(x, y))))
                .collect(),
        }
    }

    #[test]
    fn a_saved_state_with_bad_numbers_still_restores() {
        let cam = test_camera();
        let good = seen(&cam, 1.0, 8, |t| [3.0, 2.0 + 5.0 * t, 2.0]);
        let with = |change: fn(&mut Flight)| {
            let mut f = good.clone();
            change(&mut f);
            f
        };
        let blob = |t: f64, x: f64, y: f64| Blob {
            frame: 3,
            t,
            x,
            y,
            area: 1,
        };
        let mut w = ShuttleWatcher::new(test_camera(), 1920, 1080, false);
        w.blobs = vec![
            blob(0.1, 10.0, 20.0),
            blob(f64::NAN, 10.0, 20.0),
            blob(0.1, f64::INFINITY, 20.0),
            blob(0.1, 10.0, f64::NAN),
        ];
        w.flights = vec![
            with(|f| f.t0 = f64::NAN),
            good.clone(),
            with(|f| f.t_end = f64::INFINITY),
            with(|f| f.p0[1] = f64::NAN),
            with(|f| f.v0[2] = f64::NEG_INFINITY),
            with(|f| f.rms_px = f64::NAN),
            with(|f| f.track.px[0].x = f64::NAN),
        ];
        w.rests = vec![(1.0, f64::NAN), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)];
        w.rest_spots = vec![[1.0, 1.0], [f64::NAN, 2.0], [3.0, 3.0], [4.0, 4.0]];
        let saved = w.save_state();
        assert!(!saved.contains("null"), "{saved}");

        let mut back = ShuttleWatcher::new(test_camera(), 1920, 1080, false);
        assert!(back.restore_state(&saved));
        assert_eq!(back.blobs, vec![blob(0.1, 10.0, 20.0)]);
        // Read back to the last digit or so, not bit for bit.
        assert_eq!(back.flights.len(), 1);
        assert_eq!(back.flights[0].t0, good.t0);
        assert_eq!(back.flights[0].track.px.len(), good.track.px.len());
        // Each rest keeps its own spot.
        assert_eq!(back.rests, vec![(4.0, 5.0), (6.0, 7.0)]);
        assert_eq!(back.rest_spots, vec![[3.0, 3.0], [4.0, 4.0]]);
    }

    #[test]
    fn launch_gets_there_in_time() {
        let (from, to) = ([3.0, 2.0, 2.5], [2.0, 12.0, 1.8]);
        for time in [0.5, 1.0, 1.8] {
            let v = launch_to(from, to, time, 6.7).expect("a launch");
            let p = simulate(from, v, &[time], G / 6.7f64.powi(2))[0];
            assert!(norm(sub(p, to)) < 0.01, "{time}: {p:?}");
        }
        assert!(launch_to(from, to, 0.0, 6.7).is_none());
    }

    #[test]
    fn a_match_tells_its_own_shuttle() {
        let cam = test_camera();
        let players = [standing(0, 3.0, 2.0), standing(1, 3.0, 11.4)];
        let (near, far) = ([3.2, 2.4, 2.2], [2.6, 11.0, 2.2]);
        for vt in [6.1, 6.8] {
            let k = G / f64::powi(vt, 2);
            let flights: Vec<Flight> = (0..12)
                .map(|i| {
                    let (from, to) = if i % 2 == 0 { (near, far) } else { (far, near) };
                    let v = launch_to(from, to, 1.3, vt).expect("a launch");
                    let t = 5.0 + 1.3 * f64::from(i);
                    seen(&cam, t + 0.06, 36, |dt| {
                        simulate(from, v, &[dt + 0.06], k)[0]
                    })
                })
                .collect();
            let real = norm(launch_to(near, far, 1.3, vt).expect("a launch"));
            let (shots, _) = rally_shots(
                &cam,
                &flights,
                &[],
                &players,
                &[],
                6.7,
                ShotFitConfig::default(),
            )
            .expect("players on both sides");
            let fit = shots[4].fit.as_ref().expect("a fit");
            assert!(
                (fit.terminal_mps - vt).abs() < 0.12,
                "{vt}: {}",
                fit.terminal_mps
            );
            assert!(
                (fit.speed_mps / real - 1.0).abs() < 0.06,
                "{real} {}",
                fit.speed_mps
            );
        }
    }

    #[test]
    fn letting_go_before_the_serve_is_no_shot_and_sides_take_turns() {
        let cam = test_camera();
        let k = G / 6.7f64.powi(2);
        // The far player stands right behind the near one in the picture.
        let players = [standing(0, 3.0, 3.0), standing(1, 3.0, 10.5)];
        let (near, far) = ([3.0, 3.4, 1.4], [3.0, 10.1, 1.8]);
        let hit = |t0: f64, from: V3, to: V3, time: f64| {
            let v = launch_to(from, to, time, 6.7).expect("a launch");
            seen(&cam, t0, (time * 30.0) as usize, |dt| {
                simulate(from, v, &[dt + 0.06], k)[0]
            })
        };
        let flights = vec![
            seen(&cam, 5.0, 10, |dt| {
                [3.0, 3.4, 1.3 - 0.5 * G * dt * dt * 0.85]
            }),
            hit(5.45, near, far, 1.4),
            hit(6.95, far, near, 1.2),
            hit(8.25, near, far, 1.3),
        ];
        let who = hitters(&cam, &flights, &players);
        assert!(who[0].let_go && who[0].near, "{who:?}");
        let sides: Vec<bool> = who[1..].iter().map(|h| h.near).collect();
        assert_eq!(sides, [true, false, true], "{who:?}");
        assert!(who[1..].iter().all(|h| !h.let_go && !h.goes_on), "{who:?}");
    }

    #[test]
    fn camera_fit_recovers_focal_and_position() {
        let cam = test_camera();
        let court: Vec<CourtPoint> = crate::Court::intersections();
        let image: Vec<Px> = court
            .iter()
            .map(|c| cam.project([c.x, c.y, 0.0]).unwrap())
            .collect();
        let fit = Camera::fit(&image, &court, 1920.0, 1080.0).unwrap();
        assert!((fit.focal_px - 940.0).abs() < 5.0, "f = {}", fit.focal_px);
        let c = fit.centre();
        assert!(norm(sub(c, [3.05, -3.3, 1.2])) < 0.05, "centre {c:?}");
        // A point in the air projects the same.
        let a = fit.project([1.0, 9.0, 3.0]).unwrap();
        let b = cam.project([1.0, 9.0, 3.0]).unwrap();
        assert!(a.dist(b) < 1.0);
    }

    #[test]
    fn camera_fit_works_from_the_four_corners() {
        let cam = test_camera();
        let court = crate::Court::CORNERS.to_vec();
        let image: Vec<Px> = court
            .iter()
            .map(|c| cam.project([c.x, c.y, 0.0]).unwrap())
            .collect();
        let fit = Camera::fit(&image, &court, 1920.0, 1080.0).unwrap();
        assert!((fit.focal_px - 940.0).abs() < 20.0, "f = {}", fit.focal_px);
    }

    fn synthetic_track(cam: &Camera, p0: V3, v0: V3, t0: f64, n: usize) -> Track {
        let k = G / 6.7f64.powi(2);
        let ts: Vec<f64> = (0..n).map(|i| i as f64 / 30.0).collect();
        let ps = simulate(p0, v0, &ts, k);
        Track {
            t: ts.iter().map(|t| t + t0).collect(),
            px: ps.iter().map(|p| cam.project(*p).unwrap()).collect(),
        }
    }

    #[test]
    fn a_clear_lands_deep_and_a_low_drive_hits_the_net() {
        // A clear from the near back court: high over the net, down near the far baseline.
        let clear = Flight {
            t0: 0.0,
            p0: [3.0, 1.0, 2.5],
            v0: [0.0, 32.0, 26.0],
            t_end: 0.5,
            rms_px: 0.0,
            track: Track {
                t: vec![],
                px: vec![],
            },
        };
        let l = clear.landing(6.7).expect("lands");
        assert_eq!(l.cleared_net, Some(true));
        assert!(l.y > 9.0 && l.y < 15.0, "{l:?}");
        // Hit flat and low from mid court: into the net.
        let low = Flight {
            p0: [3.0, 3.0, 0.8],
            v0: [0.0, 15.0, 1.0],
            ..clear.clone()
        };
        let l = low.landing(6.7).expect("drops");
        assert_eq!(l.cleared_net, Some(false));
        assert!((l.y - 6.7).abs() < 1e-9);
        // A drop that stays on the hitter's side never reaches the net line.
        let short = Flight {
            p0: [3.0, 2.0, 1.0],
            v0: [0.0, 2.0, 1.0],
            ..clear
        };
        assert_eq!(short.landing(6.7).expect("lands").cleared_net, None);
    }

    #[test]
    fn peak_speed_is_at_the_contact_for_a_drive() {
        let f = Flight {
            t0: 1.0,
            p0: [3.0, 2.0, 1.5],
            v0: [0.0, 30.0, 2.0],
            t_end: 1.4,
            rms_px: 0.0,
            track: Track {
                t: vec![],
                px: vec![],
            },
        };
        let at_first = f.peak_speed_mps(1.0, 6.7);
        assert!((at_first - (30.0f64.powi(2) + 4.0).sqrt()).abs() < 0.01);
        // Traced back 0.1 s to the racket it was faster still.
        assert!(f.peak_speed_mps(0.9, 6.7) > at_first + 5.0);
    }

    #[test]
    fn a_clear_is_fitted_in_3d() {
        let cam = test_camera();
        // A clear from the near court: 30 m/s, up and away.
        let v0 = [0.5, 25.0, 16.0];
        let track = synthetic_track(&cam, [2.0, 1.5, 2.4], v0, 5.0, 25);
        let f = fit_flight(&cam, &track, FlightConfig::default()).unwrap();
        assert!((norm(f.v0) - norm(v0)).abs() < 1.5, "speed {}", norm(f.v0));
        assert!(norm(sub(f.p0, [2.0, 1.5, 2.4])) < 0.5, "p0 {:?}", f.p0);
    }

    #[test]
    fn a_shot_is_traced_back_to_its_hitter() {
        let cam = test_camera();
        let k = G / 6.7f64.powi(2);
        // Smash at 60 m/s from 2.5 m above the user's head; camera first sees it 0.1 s later.
        let (p_hit, v_hit) = ([2.0, 2.0, 2.5], [0.0, 55.0, -6.0]);
        let (mut p, mut v) = (p_hit, v_hit);
        for _ in 0..12 {
            (p, v) = step(p, v, 1.0 / 120.0, k);
        }
        let track = synthetic_track(&cam, p, v, 10.1, 12);
        let f = fit_flight(&cam, &track, FlightConfig::default()).unwrap();
        let me = PlayerPath {
            slot: 0,
            samples: (90..110)
                .map(|i| (f64::from(i) * 0.1, Some(CourtPoint::new(2.2, 1.6))))
                .collect(),
        };
        let partner = PlayerPath {
            slot: 3,
            samples: (90..110)
                .map(|i| (f64::from(i) * 0.1, Some(CourtPoint::new(4.5, 2.5))))
                .collect(),
        };
        let s = shots(&[f], &[me, partner], &[], 6.7, ShotConfig::default());
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].slot, 0);
        assert!((s[0].t_hit - 10.0).abs() < 0.05, "t_hit {}", s[0].t_hit);
        let v_true = norm(v_hit);
        assert!(
            (s[0].speed_mps - v_true).abs() / v_true < 0.1,
            "speed {} vs {v_true}",
            s[0].speed_mps
        );
        assert!(s[0].first_seen_mps < s[0].speed_mps);
    }

    #[test]
    fn spotter_finds_a_small_moving_dot_and_ignores_players() {
        let (w, h) = (64, 48);
        let frame = |x: usize, y: usize, player_x: usize| {
            let mut f = vec![50u8; w * h];
            for dy in 0..2 {
                for dx in 0..2 {
                    f[(y + dy) * w + x + dx] = 250;
                }
            }
            // A moving "player" block inside its box.
            for yy in 20..40 {
                for xx in player_x..player_x + 8 {
                    f[yy * w + xx] = 10;
                }
            }
            f
        };
        let mut s = Spotter::new(SpotConfig::default(), w, h, false, None);
        let boxes = [[30.0, 18.0, 20.0, 24.0]];
        assert!(s.push(0.0, frame(5, 5, 35), &boxes).is_empty());
        assert!(s.push(1.0 / 30.0, frame(10, 6, 37), &boxes).is_empty());
        let b = s.push(2.0 / 30.0, frame(15, 7, 39), &boxes);
        assert_eq!(b.len(), 1, "{b:?}");
        assert!((b[0].x - 10.5).abs() < 0.01 && (b[0].y - 6.5).abs() < 0.01);
        assert_eq!(b[0].frame, 1);
    }

    #[test]
    fn a_restored_watcher_carries_on_numbering_frames() {
        let (w, h) = (64, 48);
        let frame = |x: usize| {
            let mut f = vec![50u8; w * h];
            for dy in 0..2 {
                for dx in 0..2 {
                    f[(10 + dy) * w + x + dx] = 250;
                }
            }
            f
        };
        let mut a = ShuttleWatcher::new(test_camera(), w, h, false);
        for k in 0..5 {
            a.push(f64::from(k) / 30.0, frame(5 + 5 * k as usize), &[]);
        }
        let saved = a.save_state();
        let mut b = ShuttleWatcher::new(test_camera(), w, h, false);
        assert!(b.restore_state(&saved));
        assert_eq!(b.save_state(), saved);
        assert_eq!(b.spotter.count, 5);
        assert!(!b.restore_state("{}"));

        // Two frames to fill the buffer again, then blobs carry the true frame number.
        let mut s = Spotter::new(SpotConfig::default(), w, h, false, None);
        s.resume_at(5);
        assert!(s.push(5.0 / 30.0, frame(30), &[]).is_empty());
        assert!(s.push(6.0 / 30.0, frame(35), &[]).is_empty());
        let found = s.push(7.0 / 30.0, frame(40), &[]);
        assert_eq!(found.first().map(|b| b.frame), Some(6), "{found:?}");
    }

    #[test]
    fn image_path_starts_at_the_contact() {
        let cam = test_camera();
        let track = synthetic_track(&cam, [2.0, 3.0, 2.0], [0.0, 20.0, 5.0], 1.0, 12);
        let f = fit_flight(&cam, &track, FlightConfig::default()).unwrap();
        let path = f.image_path(&cam, 0.9, f.t_end, 1.0 / 30.0, 6.7);
        assert!((path[0].0 - 0.9).abs() < 0.02, "{:?}", path[0]);
        let at_t0 = path.iter().find(|p| (p.0 - 1.0).abs() < 1e-6).unwrap();
        assert!(at_t0.1.dist(track.px[0]) < 0.5);
    }

    #[test]
    fn link_chains_a_parabola_and_skips_noise() {
        let mut blobs = Vec::new();
        for f in 0..20u32 {
            let t = f64::from(f);
            blobs.push(Blob {
                frame: f,
                t: t / 30.0,
                x: 100.0 + 12.0 * t,
                y: 500.0 - 30.0 * t + 1.2 * t * t,
                area: 6,
            });
            // Static-ish noise.
            blobs.push(Blob {
                frame: f,
                t: t / 30.0,
                x: 900.0 + (t * 37.0) % 50.0,
                y: 300.0 + (t * 53.0) % 40.0,
                area: 6,
            });
        }
        let tracks = link(&blobs, LinkConfig::default());
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].t.len(), 20);
    }

    #[test]
    fn learned_points_make_a_flight_down_to_the_floor_and_survive_a_restart() {
        let cam = test_camera();
        // A slow lob from the far court falling onto the near half: seen every frame, with a
        // stray point on the next court now and then.
        let tr = synthetic_track(&cam, [3.0, 11.0, 2.0], [0.0, -9.0, 6.0], 1.0, 40);
        let mut a = ShuttleWatcher::new(cam.clone(), 1920, 1080, false);
        for i in 0..20 {
            a.push_points(i as f64 / 30.0 + 1.0 - 20.0 / 30.0, &[]);
        }
        for (i, (t, p)) in tr.t.iter().zip(&tr.px).enumerate() {
            let mut pts = vec![*p];
            if i % 7 == 0 {
                pts.push(Px::new(100.0, 900.0));
            }
            a.push_points(*t, &pts);
            if i == 20 {
                let saved = a.save_state();
                a = ShuttleWatcher::new(cam.clone(), 1920, 1080, false);
                assert!(a.restore_state(&saved));
                assert_eq!(
                    a.flight.min_step_px,
                    ShuttleWatcher::learned_flight_config().min_step_px
                );
            }
        }
        let (flights, _) = a.finish(&[], &[]);
        assert_eq!(flights.len(), 1, "{flights:?}");
        let f = &flights[0];
        assert!(f.track.t.len() >= 35);
        let end = f.position(f.t_end, 6.7);
        assert!(end[2] < 1.0, "ends {end:?}");
    }

    #[test]
    fn fit_shot_handles_net_lunge_and_audio_hit_at_first_frame() {
        let cam = test_camera();
        // Net lunge at y = 6.45 m (< 6.7 m net): contact prior stays on the near side of the net,
        // and an audio hit timestamped right at the first frame `t0` still fits cleanly.
        let contact = ContactPrior::at_hitter(1.0, 0.015, [3.0, 6.45]);
        assert!(contact.feet[1] < crate::Court::LENGTH / 2.0);
        let tr = synthetic_track(&cam, [3.0, 6.55, 1.55], [0.2, 12.0, 3.5], 1.0, 14);
        let fit = fit_shot(&cam, &tr, contact, None, 6.7, ShotFitConfig::default()).expect("fits");
        assert!(fit.v[1] > 0.0 && fit.rms_px < 2.0, "{fit:?}");
    }

    #[test]
    fn backward_trace_on_fast_shot_never_produces_non_finite() {
        let cam = test_camera();
        let f = Flight {
            t0: 1.0,
            p0: [3.0, 2.0, 1.5],
            v0: [0.0, 35.0, 0.0],
            t_end: 1.4,
            rms_px: 0.0,
            track: Track {
                t: vec![],
                px: vec![],
            },
        };
        let from = f.t0 - 0.4;
        let peak = f.peak_speed_mps(from, 6.7);
        assert!(
            peak.is_finite() && (35.0..=140.0).contains(&peak),
            "peak {peak}"
        );

        let path = f.image_path(&cam, from, f.t_end, 1.0 / 60.0, 6.7);
        assert!(!path.is_empty());
        assert!(path
            .iter()
            .all(|(t, p)| t.is_finite() && p.x.is_finite() && p.y.is_finite()));

        let bad_band = ShotFit {
            t: 1.0,
            p: [3.0, 2.0, 1.5],
            v: [0.0, 35.0, 0.0],
            speed_mps: f64::NAN,
            sigma_mps: f64::INFINITY,
            rms_px: 1.0,
            inliers: 10,
            chord_mps: None,
            terminal_mps: 6.7,
            end: [3.0, 6.0, 1.0],
            confident: false,
            held: false,
            cost: 0.0,
        }
        .band();
        assert!(bad_band.0.is_finite() && bad_band.1.is_finite());

        let inf_sigma_band = ShotFit {
            t: 1.0,
            p: [3.0, 2.0, 1.5],
            v: [0.0, 35.0, 0.0],
            speed_mps: 40.0,
            sigma_mps: f64::INFINITY,
            rms_px: 1.0,
            inliers: 10,
            chord_mps: None,
            terminal_mps: 6.7,
            end: [3.0, 6.0, 1.0],
            confident: false,
            held: false,
            cost: 0.0,
        }
        .band();
        assert_eq!(inf_sigma_band, (40.0, 40.0));
    }
}
