package dev.behindthescenery.sablejolt;

import org.joml.Quaterniondc;
import org.joml.Vector3dc;

import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.fail;

/** Keeps the first mismatch and the peak error of each physical quantity. */
final class ParityChecks {
    private final Map<String, String> first = new LinkedHashMap<>();
    private final Map<String, Double> peak = new LinkedHashMap<>();
    private int samples;

    void scalar(int step, String metric, double rapier, double jolt, double tolerance) {
        check(step, metric, rapier, jolt, Math.abs(rapier - jolt), tolerance);
    }

    void vector(int step, String metric, Vector3dc rapier, Vector3dc jolt, double tolerance) {
        check(step, metric, rapier, jolt, rapier.distance(jolt), tolerance);
    }

    void orientation(int step, Quaterniondc rapier, Quaterniondc jolt, double toleranceDegrees) {
        // q and -q describe the same orientation.
        double norms = Math.sqrt(rapier.lengthSquared()) * Math.sqrt(jolt.lengthSquared());
        double cosine = Double.isFinite(norms) && norms > 0 ? Math.abs(rapier.dot(jolt)) / norms : Double.NaN;
        double angle = Math.toDegrees(2 * Math.acos(Math.min(1, cosine)));
        check(step, "rotation (deg)", rapier, jolt, angle, toleranceDegrees);
    }

    private void check(int step, String metric, Object rapier, Object jolt, double error, double tolerance) {
        if (!Double.isFinite(tolerance) || tolerance < 0) {
            throw new IllegalArgumentException("Invalid tolerance for " + metric);
        }
        samples++;
        if (Double.isFinite(error) && error <= tolerance) {
            return;
        }
        if (!first.containsKey(metric) || !Double.isFinite(error)) {
            String detail = String.format(Locale.ROOT,
                    "%s at substep %d | Sable/Rapier=%s | Jolt=%s | error=%.6g | tolerance=%.6g",
                    metric, step, format(rapier), format(jolt), error, tolerance);
            if (!Double.isFinite(error)) {
                fail("Invalid physics state. " + detail);
            }
            first.put(metric, detail);
        }
        peak.merge(metric, error, Math::max);
    }

    private static String format(Object value) {
        return switch (value) {
            case Vector3dc v -> String.format(Locale.ROOT, "(%.7f, %.7f, %.7f)", v.x(), v.y(), v.z());
            case Quaterniondc q -> String.format(Locale.ROOT, "(%.7f, %.7f, %.7f, %.7f)", q.x(), q.y(), q.z(), q.w());
            default -> value.toString();
        };
    }

    void verify() {
        if (samples == 0) {
            fail("No physics samples compared");
        }
        if (!first.isEmpty()) {
            StringBuilder report = new StringBuilder("Physics mismatch");
            first.forEach((metric, detail) -> report.append("\n").append(detail)
                    .append(String.format(Locale.ROOT, " | peak=%.6g", peak.get(metric))));
            fail(report.toString());
        }
    }
}
