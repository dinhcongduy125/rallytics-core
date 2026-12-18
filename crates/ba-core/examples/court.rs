//! Finds the court in still frames and draws what was found, to check the detector on real
//! footage: `cargo run --release -p ba-core --example court -- WIDTH HEIGHT frame.rgb... `
//! Each `frame.rgb` is raw RGB (`ffmpeg -i clip.mov -frames:v 1 -f rawvideo -pix_fmt rgb24`).
//! Prints one JSON line per frame and writes `frame.rgb.ppm` with the court lines drawn on it.
use ba_core::lines::{court_segments, detect_court, detect_court_wide, LineMap};
use ba_core::{CourtPoint, Homography};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let w: usize = args[1].parse().expect("width");
    let h: usize = args[2].parse().expect("height");
    for path in &args[3..] {
        let rgb_in = std::fs::read(path).expect("frame");
        let started = std::time::Instant::now();
        let Some((map, floor)) = LineMap::from_rgb_floor(&rgb_in, w, h) else {
            println!("{{\"frame\":\"{path}\",\"matched\":null,\"floor\":false}}");
            continue;
        };
        let found = if std::env::var_os("WIDE").is_some() {
            LineMap::wide(&rgb_in, 3, w, h).and_then(|m| detect_court_wide(&m))
        } else {
            detect_court(&map)
        };
        let ms = started.elapsed().as_millis();
        let mut rgb: Vec<u8> = rgb_in
            .chunks(3)
            .zip(&floor)
            .flat_map(|(c, &f)| {
                let l = ((u16::from(c[0]) + u16::from(c[1]) + u16::from(c[2])) / 6) as u8;
                if f {
                    [l / 2, l, l / 2]
                } else {
                    [l / 2, l / 2, l / 2]
                }
            })
            .collect();
        // Painted-line pixels in blue, so misses are easy to tell from paint that wasn't seen.
        for y in 0..h {
            for x in 0..w {
                if map.distance(ba_core::Px::new(x as f64, y as f64)) == Some(0.0) {
                    rgb[(y * w + x) * 3 + 2] = 255;
                }
            }
        }
        match &found {
            Some(d) => {
                let hm = Homography::fit(&d.image, &d.court).expect("fit");
                for (a, b) in court_segments() {
                    for k in 0..=3000 {
                        let f = f64::from(k) / 3000.0;
                        let c = CourtPoint::new(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f);
                        if let Some(p) = hm.unproject(c) {
                            let (x, y) = (p.x.round() as i64, p.y.round() as i64);
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    let (xx, yy) = (x + dx, y + dy);
                                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h
                                    {
                                        let i = (yy as usize * w + xx as usize) * 3;
                                        rgb[i] = 255;
                                        rgb[i + 1] = if c.y < 6.7 { 255 } else { 0 };
                                        rgb[i + 2] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                let pts: Vec<String> = d
                    .image
                    .iter()
                    .zip(&d.court)
                    .map(|(p, c)| format!("[{:.1},{:.1},{},{}]", p.x, p.y, c.x, c.y))
                    .collect();
                // Where a few fixed court points land, to follow a camera that moves.
                let refs: Vec<String> = [(3.05, 6.7), (3.05, 4.72), (0.0, 0.0), (6.1, 0.0)]
                    .iter()
                    .map(|&(x, y)| {
                        hm.unproject(CourtPoint::new(x, y))
                            .map_or("null".into(), |p| format!("[{:.1},{:.1}]", p.x, p.y))
                    })
                    .collect();
                println!(
                    "{{\"frame\":\"{path}\",\"matched\":{:.3},\"ms\":{ms},\"refs\":[{}],\"points\":[{}]}}",
                    d.matched,
                    refs.join(","),
                    pts.join(",")
                );
            }
            None => println!("{{\"frame\":\"{path}\",\"matched\":null,\"ms\":{ms}}}"),
        }
        if std::env::var_os("NO_PPM").is_some() {
            continue;
        }
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend_from_slice(&rgb);
        std::fs::write(format!("{path}.ppm"), out).expect("write");
    }
}
