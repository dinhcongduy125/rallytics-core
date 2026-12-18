//! Rally detection: shuttle hits heard in the audio, confirmed by the player's movement.
//!
//! A racket hitting the shuttle is a short, sharp broadband click. `HitDetector` finds such
//! onsets with band-limited spectral flux and an adaptive (median + MAD) threshold, so a
//! noisy multi-court hall raises the bar instead of flooding the output. Neighbouring
//! courts still leak through, so `split_rallies` only keeps runs of hits during which the
//! tracked player is actually moving. Clips without usable sound fall back to movement.

use crate::metrics::TimelinePoint;
use serde::{Deserialize, Serialize};

/// One detected hit-like sound.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    pub t: f64,
    /// How far the onset stands above the local background (robust z-score).
    pub strength: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct HitConfig {
    /// Analysis window (seconds); rounded up to a power-of-two sample count.
    pub window_s: f64,
    /// Frequency band where racket clicks stand out from voices and shoe squeaks (Hz).
    pub band_hz: (f64, f64),
    /// Background estimate window (seconds).
    pub background_s: f64,
    /// Robust z-score an onset needs to count as a hit.
    pub threshold: f64,
    /// Two hits closer than this are one hit (seconds).
    pub min_gap_s: f64,
}

impl Default for HitConfig {
    fn default() -> Self {
        Self {
            window_s: 0.046,
            band_hz: (1500.0, 9000.0),
            background_s: 2.0,
            threshold: 15.0,
            min_gap_s: 0.35,
        }
    }
}

/// Streaming hit detector: `push` mono samples in order, then `finish`.
pub struct HitDetector {
    cfg: HitConfig,
    sample_rate: f64,
    n: usize,
    hop: usize,
    window: Vec<f32>,
    bins: (usize, usize),
    fft: Fft,
    pending: Vec<f32>,
    prev: Vec<f32>,
    flux: Vec<f32>,
}

impl HitDetector {
    pub fn new(sample_rate: u32, cfg: HitConfig) -> Self {
        let sr = f64::from(sample_rate.max(1));
        let n = ((cfg.window_s * sr).ceil() as usize)
            .next_power_of_two()
            .max(64);
        let hop = n / 4;
        let window = (0..n)
            .map(|i| {
                let x = std::f64::consts::TAU * i as f64 / (n - 1) as f64;
                (0.5 - 0.5 * x.cos()) as f32
            })
            .collect();
        let bin = |hz: f64| ((hz * n as f64 / sr).round() as usize).clamp(1, n / 2);
        let bins = (
            bin(cfg.band_hz.0),
            bin(cfg.band_hz.1).max(bin(cfg.band_hz.0) + 1),
        );
        Self {
            cfg,
            sample_rate: sr,
            n,
            hop,
            window,
            bins,
            fft: Fft::new(n),
            pending: Vec::with_capacity(n * 2),
            prev: vec![],
            flux: vec![],
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        self.pending.extend_from_slice(samples);
        let mut start = 0;
        let mut re = vec![0f32; self.n];
        let mut im = vec![0f32; self.n];
        while start + self.n <= self.pending.len() {
            for i in 0..self.n {
                re[i] = self.pending[start + i] * self.window[i];
                im[i] = 0.0;
            }
            self.fft.run(&mut re, &mut im);
            // Magnitudes normalised by the window sum, log-compressed so loud and quiet
            // halls give comparable flux.
            let norm = 2.0 / self.n as f32;
            let logs: Vec<f32> = (self.bins.0..self.bins.1)
                .map(|k| (1.0 + 25_000.0 * norm * (re[k] * re[k] + im[k] * im[k]).sqrt()).ln())
                .collect();
            let f = if self.prev.is_empty() {
                0.0
            } else {
                logs.iter()
                    .zip(&self.prev)
                    .map(|(a, b)| (a - b).max(0.0))
                    .sum()
            };
            self.flux.push(f);
            self.prev = logs;
            start += self.hop;
        }
        self.pending.drain(..start);
    }

    /// Seconds of audio analysed so far.
    pub fn analysed_s(&self) -> f64 {
        (self.flux.len() * self.hop) as f64 / self.sample_rate
    }

    pub fn finish(&self) -> Vec<Hit> {
        let flux = &self.flux;
        if flux.len() < 3 {
            return vec![];
        }
        let frame_s = self.hop as f64 / self.sample_rate;
        let half = ((self.cfg.background_s / frame_s) as usize / 2).max(2);
        // Median/MAD of the surrounding window; recomputed every few frames (it moves slowly).
        const STRIDE: usize = 4;
        let mut z = vec![0f64; flux.len()];
        let mut scratch = Vec::with_capacity(2 * half + 1);
        let (mut med, mut mad) = (0f64, 1f64);
        for i in 0..flux.len() {
            if i % STRIDE == 0 {
                let lo = i.saturating_sub(half);
                let hi = (i + half + 1).min(flux.len());
                scratch.clear();
                scratch.extend(flux[lo..hi].iter().map(|v| f64::from(*v)));
                med = median(&mut scratch);
                for v in scratch.iter_mut() {
                    *v = (*v - med).abs();
                }
                mad = median(&mut scratch) + 1e-6;
            }
            z[i] = (f64::from(flux[i]) - med) / mad;
        }
        let mut hits: Vec<Hit> = vec![];
        for i in 1..z.len() - 1 {
            if z[i] > self.cfg.threshold && z[i] >= z[i - 1] && z[i] >= z[i + 1] {
                let t = i as f64 * frame_s;
                if hits.last().is_some_and(|h| t - h.t <= self.cfg.min_gap_s) {
                    continue;
                }
                hits.push(Hit { t, strength: z[i] });
            }
        }
        hits
    }
}

fn median(v: &mut [f64]) -> f64 {
    let m = v.len() / 2;
    *v.select_nth_unstable_by(m, f64::total_cmp).1
}

/// In-place iterative radix-2 FFT for one fixed size.
struct Fft {
    rev: Vec<usize>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let rev = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - bits))
            .collect();
        let (cos, sin) = (0..n / 2)
            .map(|k| {
                let a = -std::f64::consts::TAU * k as f64 / n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Self { rev, cos, sin }
    }

    fn run(&self, re: &mut [f32], im: &mut [f32]) {
        let n = re.len();
        for i in 0..n {
            let j = self.rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (c, s) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * c - im[b] * s;
                    let ti = re[b] * s + im[b] * c;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// One rally with what the tracked player did in it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rally {
    pub start: f64,
    pub end: f64,
    /// Hits heard (both sides; far-side hits are sometimes missed). 0 when found by movement.
    pub hits: u32,
    pub distance_m: f64,
    pub max_speed_mps: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RallyConfig {
    /// A silence longer than this between hits ends the rally (seconds).
    pub max_hit_gap_s: f64,
    pub min_hits: usize,
    /// Rally window around the first and last hit (serve preparation, shuttle landing).
    pub lead_s: f64,
    pub tail_s: f64,
    /// A run of hits counts only if the player moves at least this share of it...
    pub min_moving_share: f64,
    /// ...or covers at least this distance (m).
    pub min_distance_m: f64,
    /// Fewer hits than this in the whole clip means "no usable sound": use movement only.
    pub min_hits_for_audio: usize,
    /// Movement-only mode: still periods shorter than this stay inside one rally (seconds).
    pub max_still_s: f64,
    pub min_rally_s: f64,
}

impl Default for RallyConfig {
    fn default() -> Self {
        Self {
            max_hit_gap_s: 3.0,
            min_hits: 3,
            lead_s: 1.0,
            tail_s: 1.5,
            min_moving_share: 0.1,
            min_distance_m: 1.5,
            min_hits_for_audio: 10,
            max_still_s: 2.5,
            min_rally_s: 4.0,
        }
    }
}

impl RallyConfig {
    /// Rallies from hits plus the movement timeline, in time order, never overlapping.
    pub fn split(&self, hits: &[Hit], timeline: &[TimelinePoint], duration_s: f64) -> Vec<Rally> {
        let windows = if hits.len() >= self.min_hits_for_audio {
            self.windows_from_hits(hits, timeline)
        } else {
            self.windows_from_movement(timeline)
        };
        let mut out: Vec<Rally> = vec![];
        for (s, e, n) in windows {
            let s = s.max(0.0).max(out.last().map_or(0.0, |r| r.end));
            let e = e.min(duration_s.max(0.0));
            if e - s < 1.0 {
                continue;
            }
            let (distance_m, max_speed_mps) = movement_between(timeline, s, e);
            out.push(Rally {
                start: s,
                end: e,
                hits: n,
                distance_m,
                max_speed_mps,
            });
        }
        out
    }

    fn windows_from_hits(&self, hits: &[Hit], timeline: &[TimelinePoint]) -> Vec<(f64, f64, u32)> {
        let mut runs: Vec<&[Hit]> = vec![];
        let mut first = 0;
        for i in 1..=hits.len() {
            if i == hits.len() || hits[i].t - hits[i - 1].t > self.max_hit_gap_s {
                runs.push(&hits[first..i]);
                first = i;
            }
        }
        runs.into_iter()
            .filter(|r| r.len() >= self.min_hits)
            .filter_map(|r| {
                let (a, b) = (r[0].t, r[r.len() - 1].t);
                self.player_active(timeline, a, b).then_some((
                    a - self.lead_s,
                    b + self.tail_s,
                    r.len() as u32,
                ))
            })
            .collect()
    }

    /// The player moved during [a, b] — or was not seen at all, in which case the sound decides.
    fn player_active(&self, timeline: &[TimelinePoint], a: f64, b: f64) -> bool {
        let inside: Vec<&TimelinePoint> =
            timeline.iter().filter(|p| p.t >= a && p.t <= b).collect();
        let seen: Vec<&&TimelinePoint> = inside.iter().filter(|p| p.pos.is_some()).collect();
        if seen.len() < 3 {
            return true;
        }
        let moving = seen.iter().filter(|p| p.speed_mps > 0.0).count() as f64 / seen.len() as f64;
        let dist = movement_between(timeline, a, b).0;
        moving >= self.min_moving_share || dist >= self.min_distance_m
    }

    fn windows_from_movement(&self, timeline: &[TimelinePoint]) -> Vec<(f64, f64, u32)> {
        let mut out: Vec<(f64, f64, u32)> = vec![];
        let mut cur: Option<(f64, f64)> = None;
        for p in timeline.iter().filter(|p| p.speed_mps > 0.0) {
            cur = match cur {
                Some((s, e)) if p.t - e <= self.max_still_s => Some((s, p.t)),
                Some((s, e)) => {
                    out.push((s, e, 0));
                    Some((p.t, p.t))
                }
                None => Some((p.t, p.t)),
            };
        }
        out.extend(cur.map(|(s, e)| (s, e, 0)));
        out.into_iter()
            .filter(|(s, e, _)| e - s >= self.min_rally_s)
            .map(|(s, e, n)| (s - 0.5, e + 1.0, n))
            .collect()
    }
}

/// Distance covered and top speed within [a, b].
fn movement_between(timeline: &[TimelinePoint], a: f64, b: f64) -> (f64, f64) {
    let at = |t: f64| {
        timeline
            .iter()
            .take_while(|p| p.t <= t)
            .last()
            .map_or(0.0, |p| p.distance_m)
    };
    let top = timeline
        .iter()
        .filter(|p| p.t >= a && p.t <= b)
        .map(|p| p.speed_mps)
        .fold(0.0, f64::max);
    ((at(b) - at(a)).max(0.0), top)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::court::CourtPoint;

    const SR: u32 = 22_050;

    /// Quiet hall noise with racket-like clicks (short decaying bursts) at `hits`.
    fn hall(seconds: f64, hits: &[f64]) -> Vec<f32> {
        let n = (seconds * f64::from(SR)) as usize;
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let mut x: Vec<f32> = (0..n).map(|_| 0.01 * rnd()).collect();
        for &h in hits {
            let s = (h * f64::from(SR)) as usize;
            for k in 0..(0.03 * f64::from(SR)) as usize {
                if s + k < n {
                    x[s + k] += 0.5 * rnd() * (-(k as f32) / 150.0).exp();
                }
            }
        }
        x
    }

    fn detect(x: &[f32]) -> Vec<Hit> {
        let mut d = HitDetector::new(SR, HitConfig::default());
        for chunk in x.chunks(4096) {
            d.push(chunk);
        }
        d.finish()
    }

    #[test]
    fn fft_matches_dft() {
        let n = 16;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 5) as f32) - 2.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0f32; n]);
        Fft::new(n).run(&mut re, &mut im);
        for k in 0..n {
            let (mut r, mut i) = (0f64, 0f64);
            for (t, v) in x.iter().enumerate() {
                let a = -std::f64::consts::TAU * (k * t) as f64 / n as f64;
                r += f64::from(*v) * a.cos();
                i += f64::from(*v) * a.sin();
            }
            assert!((f64::from(re[k]) - r).abs() < 1e-3 && (f64::from(im[k]) - i).abs() < 1e-3);
        }
    }

    #[test]
    fn finds_clicks_within_a_frame() {
        let truth = [1.0, 2.2, 3.1, 4.5, 5.3, 6.9, 8.0];
        let hits = detect(&hall(10.0, &truth));
        assert_eq!(hits.len(), truth.len(), "{hits:?}");
        for (h, t) in hits.iter().zip(truth) {
            assert!((h.t - t).abs() < 0.05, "hit at {} expected {t}", h.t);
        }
    }

    #[test]
    fn silence_and_steady_noise_give_no_hits() {
        assert!(detect(&vec![0.0; SR as usize * 5]).is_empty());
        assert!(detect(&hall(8.0, &[])).is_empty());
    }

    fn timeline(moving: &[(f64, f64)], until: f64) -> Vec<TimelinePoint> {
        let mut d = 0.0;
        (0..(until * 10.0) as usize)
            .map(|i| {
                let t = i as f64 / 10.0;
                let v = if moving.iter().any(|(a, b)| t >= *a && t <= *b) {
                    2.0
                } else {
                    0.0
                };
                d += v * 0.1;
                TimelinePoint {
                    t,
                    pos: Some(CourtPoint::new(3.0, 3.0)),
                    distance_m: d,
                    speed_mps: v,
                }
            })
            .collect()
    }

    fn hits(ts: &[f64]) -> Vec<Hit> {
        ts.iter().map(|&t| Hit { t, strength: 20.0 }).collect()
    }

    #[test]
    fn hit_runs_become_rallies_and_stray_sounds_do_not() {
        // Two rallies; between them a lone hit from the next court, and a run of hits from
        // the next court while our player stands still.
        let ts = [
            2.0, 3.1, 4.0, 5.2, 6.1, 13.0, 20.0, 21.0, 22.0, 23.0, 30.0, 31.2, 32.0, 33.1,
        ];
        let tl = timeline(&[(1.5, 6.5), (29.5, 33.5)], 40.0);
        let r = RallyConfig::default().split(&hits(&ts), &tl, 40.0);
        assert_eq!(r.len(), 2, "{r:?}");
        assert!((r[0].start - 1.0).abs() < 1e-9 && (r[0].end - 7.6).abs() < 1e-9);
        assert_eq!((r[0].hits, r[1].hits), (5, 4));
        assert!((r[0].distance_m - 10.0).abs() < 0.5, "{}", r[0].distance_m);
        assert!((r[1].max_speed_mps - 2.0).abs() < 1e-9);
    }

    #[test]
    fn no_sound_falls_back_to_movement() {
        let tl = timeline(&[(2.0, 4.0), (5.0, 9.0), (15.0, 16.0), (20.0, 27.0)], 30.0);
        let r = RallyConfig::default().split(&[], &tl, 30.0);
        let spans: Vec<(f64, f64)> = r.iter().map(|r| (r.start, r.end)).collect();
        assert_eq!(spans.len(), 2, "{spans:?}");
        assert!((spans[0].0 - 1.5).abs() < 1e-6 && (spans[0].1 - 10.0).abs() < 1e-6);
        assert_eq!(r[0].hits, 0);
    }

    #[test]
    fn rallies_never_overlap_or_leave_the_clip() {
        let ts = [0.2, 1.0, 2.0, 5.5, 6.0, 7.0, 9.0, 9.5, 10.0, 11.0];
        let tl = timeline(&[(0.0, 12.0)], 12.0);
        let r = RallyConfig::default().split(&hits(&ts), &tl, 11.5);
        assert!(r[0].start >= 0.0 && r.last().unwrap().end <= 11.5);
        for w in r.windows(2) {
            assert!(w[1].start >= w[0].end);
        }
    }
}
