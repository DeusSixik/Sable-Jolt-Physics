package dev.behindthescenery.sablejolt.constraint;

import com.github.stephengold.joltjni.SixDofConstraint;
import com.github.stephengold.joltjni.enumerate.EAxis;
import com.github.stephengold.joltjni.enumerate.EMotorState;
import com.github.stephengold.joltjni.enumerate.ESpringMode;
import org.jetbrains.annotations.ApiStatus;
import org.joml.Quaterniond;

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
        motors[index] = new Motor(target, Math.max(0, stiffness), Math.max(0, damping), limited, limit);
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

    private void apply(SixDofConstraint constraint, int index) {
        final Motor motor = motors[index];
        final EAxis axis = AXES[index];
        final var settings = constraint.getMotorSettings(axis);
        final float cap = motor.limited ? (float) Math.min(Float.MAX_VALUE, Math.abs(motor.limit)) : Float.MAX_VALUE;
        if (index < 3) {
            settings.setForceLimit(cap);
            constraint.setTargetPositionCs((float) target(0), (float) target(1), (float) target(2));
        } else {
            settings.setTorqueLimit(cap);
            final Quaterniond q = new Quaterniond().rotationXYZ(target(3), target(4), target(5));
            constraint.setTargetOrientationCs((float) q.x, (float) q.y, (float) q.z, (float) q.w);
        }

        // Rapier uses acceleration motors. Jolt's Position mode alone switches off
        // a spring with zero stiffness, even when the caller requests damping.
        settings.getSpringSettings().setMode(ESpringMode.MassNormalizedStiffnessAndDamping)
                .setStiffness((float) motor.stiffness).setDamping((float) motor.damping);
        constraint.setMotorState(axis, motor.stiffness > 0 || motor.damping > 0
                ? EMotorState.PositionAndVelocity : EMotorState.Off);
    }

    private record Motor(double target, double stiffness, double damping, boolean limited, double limit) {
    }
}
