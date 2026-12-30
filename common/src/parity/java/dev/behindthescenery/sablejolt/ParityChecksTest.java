package dev.behindthescenery.sablejolt;

import org.joml.Quaterniond;
import org.joml.Vector3d;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ParityChecksTest {
    @Test
    void acceptsToleranceBoundaryAndEquivalentRotations() {
        var checks = new ParityChecks();
        checks.scalar(1, "height", 1, 1.125, 0.125);
        checks.orientation(1, new Quaterniond(), new Quaterniond(0, 0, 0, -1), 0);
        checks.verify();
    }

    @Test
    void reportsFirstMismatchAndPeakEvenAfterRecovery() {
        var checks = new ParityChecks();
        checks.scalar(1, "height", 1, 1, 0.01);
        checks.scalar(2, "height", 1, 1.5, 0.01);
        checks.scalar(3, "height", 1, 3, 0.01);
        checks.scalar(4, "height", 1, 1, 0.01);
        String message = assertThrows(AssertionError.class, checks::verify).getMessage();
        assertTrue(message.contains("height at substep 2"));
        assertTrue(message.contains("Sable/Rapier=1.0 | Jolt=1.5"));
        assertTrue(message.contains("peak=2.0"));
    }

    @Test
    void rejectsEmptyAndInvalidSamples() {
        var checks = new ParityChecks();
        assertThrows(AssertionError.class, checks::verify);
        assertThrows(AssertionError.class, () -> checks.scalar(1, "height", Double.NaN, 0, 0.1));
        assertThrows(AssertionError.class, () -> checks.vector(1, "speed", new Vector3d(),
                new Vector3d(Double.POSITIVE_INFINITY), 0.1));
        assertThrows(AssertionError.class, () -> checks.orientation(1, new Quaterniond(), new Quaterniond(0, 0, 0, 0), 1));
    }
}
