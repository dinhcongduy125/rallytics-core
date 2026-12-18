// T1.4 Done-when (Kotlin side): call project() through the generated bindings and get the
// Rust result. Runs on the host JVM against the macOS build of ba-ffi (scripts/build-android-core.sh).
import uniffi.ba_ffi.CourtCalibration
import uniffi.ba_ffi.CoreException
import uniffi.ba_ffi.CourtPos
import uniffi.ba_ffi.Point2
import uniffi.ba_ffi.coreVersion
import kotlin.math.abs

fun check(cond: Boolean, msg: String) {
    if (!cond) throw AssertionError(msg)
}

fun main() {
    val corners = listOf(Point2(180.0, 690.0), Point2(1100.0, 690.0), Point2(860.0, 180.0), Point2(420.0, 180.0))
    val cal = CourtCalibration.fromCorners(corners)
    val farRight = cal.project(corners[2]) ?: throw AssertionError("project returned null")
    check(abs(farRight.x - 6.1) < 1e-6 && abs(farRight.y - 13.4) < 1e-6, "far-right corner -> $farRight")
    val back = cal.unproject(CourtPos(3.05, 6.7)) ?: throw AssertionError("unproject returned null")
    check(abs((cal.project(back)?.x ?: 0.0) - 3.05) < 1e-6, "round trip")
    check(coreVersion().startsWith("ba-core-"), "core version ${coreVersion()}")
    try {
        CourtCalibration.fromCorners(listOf(Point2(0.0, 0.0), Point2(1.0, 1.0), Point2(2.0, 2.0), Point2(3.0, 3.0)))
        throw AssertionError("degenerate corners accepted")
    } catch (e: CoreException) {
        // expected
    }
    println("Kotlin -> Rust OK: project(far-right) = (${farRight.x}, ${farRight.y}), ${coreVersion()}")
}
