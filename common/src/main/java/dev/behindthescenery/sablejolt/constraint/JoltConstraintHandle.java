package dev.behindthescenery.sablejolt.constraint;

import com.github.stephengold.joltjni.*;
import dev.behindthescenery.sablejolt.JoltPhysicsScene;
import dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis;
import org.jetbrains.annotations.ApiStatus;
import org.jetbrains.annotations.Nullable;
import org.joml.Quaterniond;
import org.joml.Vector3d;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Base class of all Jolt constraint handles.
 */
@ApiStatus.Internal
public abstract class JoltConstraintHandle {
    protected final JoltPhysicsScene scene;
    protected int lockedMask;
    protected Quaterniond localFrame1;
    protected long handle = -1;

    protected JoltConstraintHandle(final JoltPhysicsScene scene) {
        this.scene = scene;
    }

    protected void attach(final long handle) {
        this.handle = handle;
    }

    public void setContactsEnabled(final boolean enabled) {
        final JoltPhysicsScene.JointRecord record = this.record();
        if (record != null) {
            this.scene.setJointContacts(record, enabled);
        }
    }

    public void getJointImpulses(final Vector3d linear, final Vector3d angular) {
        linear.zero();
        angular.zero();
        final var record = record();
        if (lockedMask == 0 || record == null || !(record.constraint instanceof TwoBodyConstraint joint)) return;

        // jolt-jni 6.1.1 lacks GetTotalLambda*. SaveState writes one enabled byte,
        // then the constraint parts in native float order. Reject other layouts.
        final int size = switch (joint) {
            case SixDofConstraint ignored -> 149;
            case FixedConstraint ignored -> 25;
            case HingeConstraint ignored -> 41;
            default -> 0;
        };
        final byte[] data;
        try (var state = new StateRecorderImpl()) {
            joint.saveState(state);
            data = state.getData();
        }
        if (size == 0 || data.length != size || data[0] == 0) return;
        final var values = ByteBuffer.wrap(data).order(ByteOrder.nativeOrder()).position(1).asFloatBuffer();
        final var q = joint.getBody1().getRotation();
        final var frame = new Quaterniond(q.getX(), q.getY(), q.getZ(), q.getW()).mul(localFrame1).normalize();

        // Point and full rotation constraints store world impulses. Individual
        // translation and swing/twist parts store components along joint axes.
        frame.transformInverse(linear.set(values.get(3), values.get(4), values.get(5)));
        if (joint instanceof SixDofConstraint) {
            linear.add(values.get(0), values.get(1), values.get(2));
            frame.transformInverse(angular.set(values.get(9), values.get(10), values.get(11)));
            angular.add(values.get(8), values.get(6), values.get(7));
        } else if (joint instanceof HingeConstraint hinge) {
            // HingeRotationConstraintPart projects onto two cross products.
            final var axis = hinge.getConstraintToBody2Matrix().getAxisX();
            final var rotation = hinge.getBody2().getRotation();
            final var a2 = Mat44.sRotation(rotation).multiply3x3(axis);
            final var b2 = a2.getNormalizedPerpendicular();
            final var c2 = a2.cross(b2);
            angular.set(b2.getX(), b2.getY(), b2.getZ()).mul(values.get(1))
                    .fma(values.get(2), new Vector3d(c2.getX(), c2.getY(), c2.getZ()));
            frame.transformInverse(angular).cross(1, 0, 0);
        } else {
            frame.transformInverse(angular.set(values.get(0), values.get(1), values.get(2)));
        }
        // Rapier reports only locked axes, excluding limit and motor impulses.
        for (int i = 0; i < 3; i++) {
            if ((lockedMask & (1 << i)) == 0) linear.setComponent(i, 0);
        }
        // Rapier orthogonalizes linear rows against the angular ones. For
        // a world support the latter report the net moment at the moving
        // body's COM, including the reaction applied at an offset anchor.
        if ((lockedMask & 0b111000) != 0 && linear.lengthSquared() > 0
                && (record.joltIdA == scene.groundBodyId() || record.joltIdB == scene.groundBodyId())) {
            final boolean second = record.joltIdA == scene.groundBodyId();
            final var pivot = (second ? joint.getConstraintToBody2Matrix() : joint.getConstraintToBody1Matrix()).getTranslation();
            final var body = second ? joint.getBody2() : joint.getBody1();
            final var r = Mat44.sRotation(body.getRotation()).multiply3x3(pivot);
            angular.add(frame.transformInverse(new Vector3d(r.getX(), r.getY(), r.getZ())).cross(linear));
        }
        final double scale = scene.jointImpulseScale();
        linear.mul(scale);
        // Rapier uses the derivative of the imaginary part of the relative
        // quaternion, half the angular velocity for aligned frames.
        for (int i = 0; i < 3; i++) {
            angular.setComponent(i, (lockedMask & (8 << i)) == 0 ? 0 : angular.get(i) * 2 * scale);
        }
    }

    public void setMotor(final ConstraintJointAxis axis, final double target, final double stiffness, final double damping, final boolean hasForceLimit, final double maxForce) {
        this.setMotorImpl(axis.ordinal(), target, stiffness, damping, hasForceLimit, maxForce);
    }

    protected abstract void setMotorImpl(int axisOrdinal, double target, double stiffness, double damping, boolean hasForceLimit, double maxForce);

    public void remove() {
        if (this.handle != -1) {
            this.scene.removeJoint(this.handle);
            this.handle = -1;
        }
    }

    public boolean isValid() {
        if (this.handle == -1) {
            return false;
        }
        final JoltPhysicsScene.JointRecord record = this.scene.joint(this.handle);
        return record != null && record.constraint != null;
    }

    protected void assertValid() {
        if (!this.isValid()) {
            throw new RuntimeException("Attempted to mutate an invalid constraint");
        }
    }

    @Nullable
    protected JoltPhysicsScene.JointRecord record() {
        return this.handle == -1 ? null : this.scene.joint(this.handle);
    }
}
