import BaCore
import Foundation
import Testing

/// T1.4 Done-when: Swift calls `project()` and gets the Rust result.
@Test func projectCallsRust() throws {
    let corners = [Point2(x: 180, y: 690), Point2(x: 1100, y: 690), Point2(x: 860, y: 180), Point2(x: 420, y: 180)]
    let cal = try CourtCalibration.fromCorners(corners: corners)
    let nearLeft = try #require(cal.project(p: corners[0]))
    #expect(abs(nearLeft.x) < 1e-6 && abs(nearLeft.y) < 1e-6)
    let farRight = try #require(cal.project(p: corners[2]))
    #expect(abs(farRight.x - 6.1) < 1e-6 && abs(farRight.y - 13.4) < 1e-6)
    #expect(coreVersion().hasPrefix("ba-core-"))
}

@Test func badCornersThrow() {
    #expect(throws: CoreError.self) {
        try CourtCalibration.fromCorners(corners: [Point2(x: 0, y: 0), Point2(x: 1, y: 1), Point2(x: 2, y: 2), Point2(x: 3, y: 3)])
    }
}

@Test func trackerAndStatsRoundTrip() throws {
    let corners = [Point2(x: 180, y: 690), Point2(x: 1100, y: 690), Point2(x: 860, y: 180), Point2(x: 420, y: 180)]
    let cal = try CourtCalibration.fromCorners(corners: corners)
    let start = try #require(cal.unproject(c: CourtPos(x: 2, y: 3)))
    let tracker = PlayerTracker(calibration: cal, frameWidth: 1280, seedFoot: start)
    let acc = SessionAccumulator()
    for i in 0..<30 {
        let t = Double(i) * 0.1
        let foot = try #require(cal.unproject(c: CourtPos(x: 2 + 0.1 * Double(i), y: 3)))
        let det = PersonDetection(bbox: BoxRect(x: foot.x - 30, y: foot.y - 160, w: 60, h: 160), foot: foot, score: 0.9, hist: [])
        let player = tracker.update(t: t, detections: [det])
        acc.add(t: t, pos: player?.pos, mPerPx: cal.metresPerPx(p: foot))
    }
    let json = acc.finishJson(durationS: 3, modelVersion: "test", mode: "device", deviceTier: "unknown")
    let obj = try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
    let player = try #require((obj["players"] as? [[String: Any]])?.first)
    let distance = try #require(player["distance_m"] as? Double)
    #expect(abs(distance - 2.9) < 0.15, "distance \(distance)")
    let timeline = acc.timeline()
    #expect(timeline.count == 30)
    #expect(abs((timeline.last?.distanceM ?? 0) - distance) < 1e-9)
}

/// Partial court: near baseline out of frame, calibrate from visible intersections.
@Test func keypointCalibrationWithoutNearBaseline() throws {
    let corners = [Point2(x: 180, y: 690), Point2(x: 1100, y: 690), Point2(x: 860, y: 180), Point2(x: 420, y: 180)]
    let truth = try CourtCalibration.fromCorners(corners: corners)
    let visible = courtIntersections().filter { $0.y > 4 && ($0.x == 0 || $0.x == 6.1 || $0.y > 13) }
    var image = try visible.map { try #require(truth.unproject(c: $0)) }
    image[1] = Point2(x: image[1].x + 80, y: image[1].y)   // one point placed on the wrong spot
    let cal = try CourtCalibration.fromKeypoints(image: image, court: visible)
    #expect(cal.inlierMask().filter { !$0 }.count == 1 && cal.inlierMask()[1] == false)
    let probe = try #require(truth.unproject(c: CourtPos(x: 2, y: 1)))
    let p = try #require(cal.project(p: probe))
    #expect(abs(p.x - 2) < 0.02 && abs(p.y - 1) < 0.02)
    #expect(cal.unproject(c: CourtPos(x: 3, y: -40)) == nil)   // behind the camera
}
