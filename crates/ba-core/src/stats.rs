//! `SessionStats` — mirrors docs/schema/session_stats.json (v1.0).

use crate::metrics::{Heatmap, MovementConfig, Sample};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionStats {
    pub schema_version: String,
    pub model_version: String,
    pub core_version: String,
    pub mode: String,
    pub device_tier: String,
    pub duration_s: f64,
    pub players: Vec<PlayerStats>,
    pub rallies: Vec<Rally>,
    pub hits: Vec<Hit>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerStats {
    pub track_id: u32,
    pub distance_m: f64,
    pub tracked_ratio: f64,
    pub heatmap: Heatmap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rally {
    pub start_s: f64,
    pub end_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    pub low: f64,
    pub high: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    pub t_s: f64,
    pub player_track_id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_mps: Option<Estimate>,
}

/// JSON has no NaN or infinity: serde writes them as `null`, which the app can't read back.
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

impl SessionStats {
    /// Stats for one tracked player (the user).
    pub fn for_player(
        samples: &[Sample],
        duration_s: f64,
        model_version: &str,
        mode: &str,
        device_tier: &str,
        cfg: &MovementConfig,
    ) -> Self {
        let tracked = if samples.is_empty() {
            0.0
        } else {
            samples.iter().filter(|s| s.pos.is_some()).count() as f64 / samples.len() as f64
        };
        let mut heatmap = cfg.heatmap(samples);
        heatmap.cell_m = finite_or(heatmap.cell_m, MovementConfig::default().cell_m);
        for v in &mut heatmap.values {
            *v = finite_or(*v, 0.0);
        }
        Self {
            schema_version: "1.0".into(),
            model_version: model_version.into(),
            core_version: crate::CORE_VERSION.into(),
            mode: mode.into(),
            device_tier: device_tier.into(),
            duration_s: finite_or(duration_s, 0.0),
            players: vec![PlayerStats {
                track_id: 1,
                distance_m: finite_or(cfg.distance(samples), 0.0),
                tracked_ratio: finite_or(tracked, 0.0),
                heatmap,
            }],
            rallies: vec![],
            hits: vec![],
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("SessionStats always serialises")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::court::CourtPoint;

    #[test]
    fn json_never_has_null() {
        let at = |t: f64, x: f64| Sample {
            t,
            pos: Some(CourtPoint::new(x, 2.0)),
            m_per_px: Some(f64::NAN),
        };
        let samples = [
            at(0.0, 1.0),
            at(0.1, 1.5),
            at(0.1, 1.5),
            at(0.2, f64::NAN),
            at(f64::NAN, 1.0),
            at(0.3, f64::NEG_INFINITY),
            at(0.4, 2.0),
        ];
        for duration in [10.0, f64::NAN, f64::INFINITY] {
            let cfg = MovementConfig::default();
            let json = SessionStats::for_player(&samples, duration, "m", "device", "unknown", &cfg)
                .to_json();
            assert!(!json.contains("null"), "{json}");
            let back: SessionStats = serde_json::from_str(&json).expect("reads back");
            assert!(back.duration_s.is_finite() && back.players[0].distance_m.is_finite());
        }
    }

    /// Required keys from docs/schema/session_stats.json.
    #[test]
    fn json_has_schema_keys() {
        let s = SessionStats::for_player(
            &[Sample {
                t: 0.0,
                pos: Some(CourtPoint::new(1.0, 1.0)),
                m_per_px: None,
            }],
            1.0,
            "m",
            "device",
            "unknown",
            &MovementConfig::default(),
        );
        let v: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
        for k in [
            "schema_version",
            "model_version",
            "core_version",
            "mode",
            "device_tier",
            "duration_s",
            "players",
            "rallies",
            "hits",
        ] {
            assert!(v.get(k).is_some(), "missing {k}");
        }
        for k in ["track_id", "distance_m", "tracked_ratio", "heatmap"] {
            assert!(v["players"][0].get(k).is_some(), "missing players[].{k}");
        }
        assert_eq!(v["core_version"], crate::CORE_VERSION);
    }
}
