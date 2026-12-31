package dev.behindthescenery.sablejolt.constraint.generic;

import com.github.stephengold.joltjni.SixDofConstraint;
import com.github.stephengold.joltjni.SixDofConstraintSettings;
import com.github.stephengold.joltjni.Vec3;
import com.github.stephengold.joltjni.enumerate.EConstraintSpace;
import com.github.stephengold.joltjni.enumerate.ESwingType;
import dev.behindthescenery.sablejolt.JoltPhysicsScene;
import dev.behindthescenery.sablejolt.constraint.JoltConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.SixDofMotors;
import dev.behindthescenery.sablejolt.constraint.fixed.JoltFixedConstraintHandle;
import dev.ryanhcode.sable.api.physics.PhysicsPipelineBody;
import dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintHandle;
import org.jetbrains.annotations.ApiStatus;
import org.jetbrains.annotations.NotNull;
import org.jetbrains.annotations.Nullable;
import org.joml.Quaterniond;
import org.joml.Quaterniondc;
import org.joml.Vector3dc;

@ApiStatus.Internal
public class JoltGenericConstraintHandle extends JoltConstraintHandle implements GenericConstraintHandle {
    private final SixDofMotors motors = new SixDofMotors();
    private final SixDofConstraintSettings settings = new SixDofConstraintSettings();
    private final Quaterniond nextFrame1 = new Quaterniond();

    private JoltGenericConstraintHandle(JoltPhysicsScene scene) {
        super(scene);
    }

    public static JoltGenericConstraintHandle create(final JoltPhysicsScene scene, @Nullable final PhysicsPipelineBody bodyA,
                                                     @Nullable final PhysicsPipelineBody bodyB, final GenericConstraintConfiguration config) {
        final var a = bodyA == null ? null : scene.body(bodyA.getRuntimeId());
        final var b = bodyB == null ? null : scene.body(bodyB.getRuntimeId());
        final var handle = new JoltGenericConstraintHandle(scene);
        if ((a == null && b == null) || !scene.canConstrain(bodyA, a) || !scene.canConstrain(bodyB, b)) {
            return handle;
        }

        final var record = new JoltPhysicsScene.JointRecord();
        record.joltIdA = a == null ? scene.groundBodyId() : a.joltId;
        record.joltIdB = b == null ? scene.groundBodyId() : b.joltId;
        record.genericSettings = handle.settings;
        handle.settings.setSpace(EConstraintSpace.LocalToBodyCom);
        handle.settings.setConstraintPriority(1);
        handle.settings.setSwingType(ESwingType.Pyramid);
        handle.frame(true, a, config.pos1(), config.orientation1());
        handle.frame(false, b, config.pos2(), config.orientation2());
        handle.localFrame1 = new Quaterniond(handle.nextFrame1);
        for (var axis : config.lockedAxes()) {
            handle.lockedMask |= 1 << axis.ordinal();
            handle.settings.makeFixedAxis(axis.ordinal());
        }
        record.constraint = scene.createConstraint(handle.settings, record.joltIdA, record.joltIdB);
        handle.updateIterations(record);
        handle.attach(scene.registerJoint(record));
        return handle;
    }

    private void frame(boolean first, @Nullable JoltPhysicsScene.SableBody body, Vector3dc pos, Quaterniondc q) {
        var anchor = scene.toLocalAnchor(body, pos.x(), pos.y(), pos.z());
        var x = JoltFixedConstraintHandle.rotate((float) q.x(), (float) q.y(), (float) q.z(), (float) q.w(), Vec3.sAxisX());
        var y = JoltFixedConstraintHandle.rotate((float) q.x(), (float) q.y(), (float) q.z(), (float) q.w(), Vec3.sAxisY());
        if (first) {
            nextFrame1.set(q);
            settings.setPosition1(anchor);
            settings.setAxisX1(x);
            settings.setAxisY1(y);
        } else {
            settings.setPosition2(anchor);
            settings.setAxisX2(x);
            settings.setAxisY2(y);
        }
    }

    @Override
    public void setFrame1(Vector3dc position, Quaterniondc orientation) {
        updateFrame(true, position, orientation);
    }

    @Override
    public void setFrame2(Vector3dc position, Quaterniondc orientation) {
        updateFrame(false, position, orientation);
    }

    private void updateFrame(boolean first, Vector3dc position, Quaterniondc orientation) {
        assertValid();
        final var record = record();
        frame(first, scene.bodyByJoltId(first ? record.joltIdA : record.joltIdB), position, orientation);
        // RailGlue updates both frames and may read the last reaction before
        // the next solve. Retain the old joint and its axes until then.
        scene.queueFrameChange(this);
    }

    public void applyFrames() {
        final var record = record();
        if (record == null) return;
        // Keep the same settings, including explicit [0, 0] limits and COM shifts.
        final var replacement = (SixDofConstraint) scene.createConstraint(settings, record.joltIdA, record.joltIdB);
        scene.removeConstraint(record.constraint);
        record.constraint = replacement;
        updateIterations(record);
        localFrame1.set(nextFrame1);
        motors.restore(replacement);
    }

    @Override
    public void setLimit(ConstraintJointAxis axis, double min, double max) {
        assertValid();
        final int i = axis.ordinal();
        if ((lockedMask & (1 << i)) == 0) {
            settings.setLimitedAxis(i, (float) min, (float) max);
            updateLimits(i, (float) min, (float) max);
        }
    }

    @Override
    public void lockAxes(ConstraintJointAxis @NotNull ... axes) {
        assertValid();
        for (var axis : axes) {
            int i = axis.ordinal();
            lockedMask |= 1 << i;
            settings.makeFixedAxis(i);
            updateLimits(i, 0, 0);
        }
        updateIterations(record());
    }

    private void updateIterations(JoltPhysicsScene.JointRecord record) {
        // Off-centre supports couple angular and linear constraints. Splitting
        // the iteration count across steps under-solves that coupled system.
        if ((lockedMask & 7) != 0 && (lockedMask & 56) != 0) {
            scene.useFullSolverIterations(record);
        }
    }

    private void updateLimits(int i, float min, float max) {
        final var constraint = (SixDofConstraint) record().constraint;
        final boolean linear = i < 3;
        final Vec3 lower = linear ? constraint.getTranslationLimitsMin() : constraint.getRotationLimitsMin();
        final Vec3 upper = linear ? constraint.getTranslationLimitsMax() : constraint.getRotationLimitsMax();
        switch (i % 3) {
            case 0 -> {
                lower.setX(min);
                upper.setX(max);
            }
            case 1 -> {
                lower.setY(min);
                upper.setY(max);
            }
            case 2 -> {
                lower.setZ(min);
                upper.setZ(max);
            }
        }
        if (linear) constraint.setTranslationLimits(lower, upper);
        else constraint.setRotationLimits(lower, upper);
        motors.restore(constraint);
    }

    @Override
    protected void setMotorImpl(int axis, double target, double stiffness, double damping, boolean limited, double maxForce) {
        final var record = record();
        if (record != null && record.constraint instanceof SixDofConstraint constraint) {
            motors.set(constraint, axis, target, stiffness, damping, limited, maxForce);
        }
    }
}
