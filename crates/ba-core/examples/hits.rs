//! Prints the hits and audio-only rallies of a raw mono f32le 22.05 kHz file:
//! `ffmpeg -i clip.mov -map 0:a:0 -ac 1 -ar 22050 -f f32le clip.f32`
//! `cargo run --release -p ba-core --example hits -- clip.f32`
use ba_core::{HitConfig, HitDetector, RallyConfig};

fn main() {
    let path = std::env::args().nth(1).expect("usage: hits <file.f32>");
    let bytes = std::fs::read(path).expect("read");
    let x: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let mut d = HitDetector::new(22_050, HitConfig::default());
    let start = std::time::Instant::now();
    for c in x.chunks(8192) {
        d.push(c);
    }
    let hits = d.finish();
    eprintln!(
        "{} hits in {:.1}s audio, {:?}",
        hits.len(),
        d.analysed_s(),
        start.elapsed()
    );
    for h in &hits {
        println!("hit {:.3} {:.1}", h.t, h.strength);
    }
    let dur = x.len() as f64 / 22_050.0;
    for r in RallyConfig::default().split(&hits, &[], dur) {
        println!("rally {:.1} {:.1} {}", r.start, r.end, r.hits);
    }
}
