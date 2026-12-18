//! Shared analysis core. Internal units are SI (metres, seconds).
//!
//! Court frame: origin at the near-left corner of the doubles court, x across the court
//! (0..=6.1), y along it towards the far baseline (0..=13.4). Image frame: pixels of the
//! oriented (display) video frame, top-left origin.

pub mod court;
pub mod lines;
pub mod metrics;
pub mod players;
pub mod rally;
pub mod shuttle;
pub mod stats;
pub mod tracker;

pub use court::{Court, CourtPoint, Homography, Px, RansacConfig};
pub use metrics::{Heatmap, MovementConfig, Sample, TimelinePoint};
pub use players::{pair_shape, PairShape, Roster, RosterConfig, Side, SlotObs};
pub use rally::{Hit, HitConfig, HitDetector, Rally, RallyConfig};
pub use shuttle::{
    airspace_roi, chord_speed, dedupe, fit_flight, fit_shot, fit_shots, link, shots, Blob, Camera,
    ContactPrior, EndPrior, Flight, FlightConfig, LinkConfig, PlayerPath, Shot, ShotConfig,
    ShotFit, ShotFitConfig, ShuttleWatcher, SpotConfig, Spotter, Track,
};
pub use stats::SessionStats;
pub use tracker::{Detection, Rect, TrackState, Tracker, TrackerConfig};

pub const CORE_VERSION: &str = concat!("ba-core-", env!("CARGO_PKG_VERSION"));
