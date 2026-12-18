# rallytics-core

**From one phone video of a badminton match to rallies, player movement and shot speeds, entirely on the device.**

This is the Rust analysis core of [Rallytics](https://rallytics-app.web.app), an iPhone app. It turns per-frame detections (people, shuttle candidates, court lines) into things a player can use: where they moved, when each rally started and ended, how fast a shot left the racket, where it came down.

## The problem

Club players film their matches on a phone propped behind the court. That is one camera, low and off-centre, 30 frames a second, with other courts and spectators in the picture, and a shuttle that is a few blurred pixels moving at up to 300 km/h. Published sports-tracking systems assume several calibrated cameras or broadcast footage. This core works with what a player actually has, and runs on the phone so the video never leaves it.

## What it does

| Module | What it solves |
|---|---|
| `court` | Court model in metres; homography between picture and court with RANSAC; projection both ways |
| `lines` | Finds the court's lines in a greyscale frame and settles a rough court onto them |
| `tracker`, `players` | Follows players from per-frame boxes through occlusion; keeps who is who and which side they are on; ignores people on other courts |
| `metrics`, `stats` | Distance covered, speed, heat map, session totals |
| `rally` | Hits and rallies from the shuttle track and the players |
| `shuttle` | Links shuttle candidates into flights; fits a ballistic path with drag from a single camera; shot speed at contact; where a shot lands (`shuttle/landing`) |
| `ba-ffi` | UniFFI bindings for Swift and Kotlin |

About 10,000 lines of Rust, `unsafe` forbidden in the core crate, `serde` as the only runtime dependency, 82 tests.

## Results

Measured inside the app on nine hand-labelled club matches (rally starts, ends, servers and winners labelled frame by frame; two matches held out). These are results of the whole pipeline: this core together with the app's detectors (a person detector, a pose model and a TrackNet-style shuttle net), which are not in this repository.

| What | Result | Notes |
|---|---|---|
| Rallies found (F1) | **88 %** on the training matches, **89 %** held out | on an iPhone 16 |
| Rally start/end | median error about **0.6 s** | was about 1.2 s before rallies were cut on real shots only |
| Speed of analysis | an 8-minute match in **1 min 34 s** (5.2× real time) on a cool iPhone 16 | about 2 min when the phone is warm; first rally shown after 18.5 s |
| Who served | 79 % / 78 % (training / held out) | |
| Who won the rally | 73 % / 75 % | not good enough to keep score unaided: the app shows a score only when sure, and lets the player correct it |

### Shot speed, honestly

Speed from one camera is the hardest number here. Depth along the line of sight is nearly unobservable, so a free fit of the path is unreliable: in simulation with a real match's camera, a 220 km/h smash came out anywhere between 56 and 265 km/h (10th to 90th percentile). Anchoring the fit at the hitter's position narrows that to **217 km/h, range 194 to 247**. That anchored fit is what this core does. Treat the speeds as estimates, not radar readings; they have not been checked against a radar gun.

## Build and test

```bash
cargo test -p ba-core
```

Some tests replay data from a real clip and skip themselves unless their environment variables point at such data (`REPLAY_DETECTIONS`, `LINES_GRAY`, `SH_LUMA`, …). The footage is not published: the players in it have not agreed to that. The synthetic tests (`shuttle_speed_synth`) need nothing.

```bash
scripts/build-ios-core.sh      # BaFFI.xcframework + Swift bindings
scripts/build-android-core.sh  # Android libraries + Kotlin bindings
```

## Conventions

Units inside the core are SI. Court frame: origin at the near-left corner of the doubles court, x across (0 to 6.1 m), y towards the far baseline (0 to 13.4 m). Picture frame: pixels of the upright video frame, origin top-left.

## Not included

The detectors and their models, the rules that decide who won a point, the app, and all match footage.

## Licence

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/): read, run and change this code for any noncommercial purpose. For commercial use, ask first.

A snapshot published from a private repository, updated by hand from time to time.
