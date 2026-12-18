# rallytics-core

The analysis core of [Rallytics](https://rallytics-app.web.app), an iPhone app that turns a phone video of a badminton match into a score, rallies, shot speeds and movement statistics. Everything here runs on the device; there is no server.

This repository holds the Rust core only: the geometry and tracking maths that sit between the detectors (person boxes, shuttle candidates, court lines from the picture) and the app. The detectors, the scoring rules that decide who won a point, and the app itself are not part of it.

## What is inside

| Module | What it does |
|---|---|
| `court` | Court model in metres, homography between picture and court (RANSAC), projection both ways |
| `lines` | Finds the court's lines in a greyscale frame and settles a rough court onto them |
| `tracker`, `players` | Follows the players from per-frame detections, keeps who is who and which side they are on |
| `metrics`, `stats` | Distance covered, speed, heat map, session totals |
| `rally` | Hits and rallies from the shuttle track and the players |
| `shuttle` | Shuttle candidates to flights: linking, ballistic fit with drag, shot speed, where a shot comes down |
| `ba-ffi` | UniFFI bindings for Swift and Kotlin |

Units inside the core are SI. Court frame: origin at the near-left corner of the doubles court, x across (0 to 6.1 m), y towards the far baseline (0 to 13.4 m). Picture frame: pixels of the upright video frame, origin top-left.

## Build and test

```bash
cargo test -p ba-core
```

Some tests replay data from a real clip and skip themselves unless their environment variables point at such data (`REPLAY_DETECTIONS`, `LINES_GRAY`, `SH_LUMA`, …). The footage is not published: the players in it have not agreed to that. The synthetic tests (`shuttle_speed_synth`) need nothing.

```bash
scripts/build-ios-core.sh      # BaFFI.xcframework + Swift bindings
scripts/build-android-core.sh  # Android libraries + Kotlin bindings
```

## How sure the numbers are

Shot speed is an estimate from one camera: it is fitted from the shuttle's path in the picture and the court's geometry, and it is least reliable for shots flying straight towards or away from the camera. Treat the speeds as estimates, not radar readings.

## Licence

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/): you may read, run and change this code for any noncommercial purpose. For commercial use, ask first.

This is a snapshot published from a private repository; history starts here.
