package dev.behindthescenery.sablejolt.constraint;

import com.github.stephengold.joltjni.SixDofConstraint;
import com.github.stephengold.joltjni.enumerate.EAxis;
import com.github.stephengold.joltjni.enumerate.EMotorState;
import com.github.stephengold.joltjni.enumerate.ESpringMode;
import org.jetbrains.annotations.ApiStatus;

/**
 * Sable motor targets are expressed in the joint frame, in metres and radians.
 */
@ApiStatus.Internal
public final class SixDofMotors {
    private static final EAxis[] AXES = EAxis.values();
    private final Motor[] motors = new Motor[6];

    public void set(SixDofConstraint constraint, int index, double target, double stiffness,
                    double damping, boolean limited, double limit) {
        if (!Float.isFinite((float) target) || !Float.isFinite((float) stiffness) || !Float.isFinite((float) damping)
                || (limited && Double.isNaN(limit))) {
            return;
        }
        // Sable only writes max_force when it is supplied. Keep the effective
        // cap per axis, including when a frame change replaces the native joint.
        final Motor previous = motors[index];
        final float cap = limited ? (float) Math.min(Float.MAX_VALUE, Math.abs(limit))
                : previous == null ? Float.MAX_VALUE : previous.cap;
        motors[index] = new Motor(target, Math.max(0, stiffness), Math.max(0, damping), cap);
        apply(constraint, index);
    }

    public void restore(SixDofConstraint constraint) {
        for (int i = 0; i < motors.length; i++) {
            if (motors[i] != null) apply(constraint, i);
        }
    }

    private double target(int i) {
        return motors[i] == null ? 0 : motors[i].target;
    }

    private double angularComponent(SixDofConstraint constraint, int i) {
        final Motor motor = motors[i];
        if (motor == null || motor.stiffness == 0 || motor.cap == 0 || constraint.isFixedAxis(AXES[i])) return 0;
        // Rapier measures each axis as 2 * asin(q[i]) in the joint frame.
        return Math.sin(0.5 * Math.IEEEremainder(motor.target, 2 * Math.PI));
    }

    private void updateOrientation(SixDofConstraint constraint) {
        final double x = angularComponent(constraint, 3);
        final double y = angularComponent(constraint, 4);
        final double z = angularComponent(constraint, 5);
        final double squared = x * x + y * y + z * z;
        // Some simultaneous requests cannot fit in a unit quaternion.
        // Preserve their direction and saturate at a half turn.
        final double scale = squared > 1 ? 1 / Math.sqrt(squared) : 1;
        constraint.setTargetOrientationCs((float) (x * scale), (float) (y * scale), (float) (z * scale),
                (float) Math.sqrt(Math.max(0, 1 - squared)));
    }

    private void apply(SixDofConstraint constraint, int index) {
        final Motor motor = motors[index];
        final EAxis axis = AXES[index];
        final var settings = constraint.getMotorSettings(axis);
        if (index < 3) {
            settings.setForceLimit(motor.cap);
            constraint.setTargetPositionCs((float) target(0), (float) target(1), (float) target(2));
        } else {
            settings.setTorqueLimit(motor.cap);
            updateOrientation(constraint);
        }

        // Rapier uses acceleration motors. Jolt's Position mode alone switches off
        // a spring with zero stiffness, even when the caller requests damping.
        settings.getSpringSettings().setMode(ESpringMode.MassNormalizedStiffnessAndDamping)
                .setStiffness((float) motor.stiffness).setDamping((float) motor.damping);
        constraint.setMotorState(axis, (motor.stiffness > 0 || motor.damping > 0) && !constraint.isFixedAxis(axis)
                ? EMotorState.PositionAndVelocity : EMotorState.Off);
    }

    private record Motor(double target, double stiffness, double damping, float cap) {
    }
}
