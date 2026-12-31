package dev.behindthescenery.sablejolt.constraint.free;

import com.github.stephengold.joltjni.SixDofConstraint;
import com.github.stephengold.joltjni.SixDofConstraintSettings;
import com.github.stephengold.joltjni.Vec3;
import com.github.stephengold.joltjni.enumerate.EConstraintSpace;
import dev.behindthescenery.sablejolt.JoltDebugLogging;
import dev.behindthescenery.sablejolt.JoltPhysicsScene;
import dev.behindthescenery.sablejolt.constraint.JoltConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.SixDofMotors;
import dev.behindthescenery.sablejolt.constraint.fixed.JoltFixedConstraintHandle;
import dev.ryanhcode.sable.Sable;
import dev.ryanhcode.sable.api.physics.PhysicsPipelineBody;
import dev.ryanhcode.sable.api.physics.constraint.FreeConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.FreeConstraintHandle;
import org.jetbrains.annotations.ApiStatus;
import org.jetbrains.annotations.Nullable;
import org.joml.Vector3d;

@ApiStatus.Internal
public class JoltFreeConstraintHandle extends JoltConstraintHandle implements FreeConstraintHandle {
    private final SixDofMotors motors = new SixDofMotors();
    @Nullable
    private Vector3d targetOrigin;

    private JoltFreeConstraintHandle(final JoltPhysicsScene scene, final long handle) {
        super(scene);
        this.attach(handle);
    }

    public static JoltFreeConstraintHandle create(final JoltPhysicsScene scene, @Nullable final PhysicsPipelineBody bodyA,
                                                  @Nullable final PhysicsPipelineBody bodyB, final FreeConstraintConfiguration config, final boolean staff) {
        final var a = bodyA == null ? null : scene.body(bodyA.getRuntimeId());
        final var b = bodyB == null ? null : scene.body(bodyB.getRuntimeId());
        if ((a == null && b == null) || !scene.canConstrain(bodyA, a) || !scene.canConstrain(bodyB, b)) {
            return new JoltFreeConstraintHandle(scene, -1);
        }

        final var settings = new SixDofConstraintSettings();
        settings.setSpace(EConstraintSpace.LocalToBodyCom);
        final var p1 = config.pos1();
        final var p2 = config.pos2();
        final var handle = new JoltFreeConstraintHandle(scene, -1);
        if (staff && a == null && b != null) {
            // The staff specifies absolute targets in the rotated world frame.
            // Jolt stores local anchors and targets in floats, even in ReleaseDp.
            // Move both by the same representable offset before narrowing them.
            final var pos = b.body.getCenterOfMassPosition();
            final var origin = new Vector3d((float) pos.xx(), (float) pos.yy(), (float) pos.zz());
            settings.setPosition1(scene.toLocalAnchor(null, origin.x, origin.y, origin.z));
            handle.targetOrigin = config.orientation().transformInverse(origin.sub(p1));
        } else {
            settings.setPosition1(scene.toLocalAnchor(a, p1.x(), p1.y(), p1.z()));
        }
        settings.setPosition2(scene.toLocalAnchor(b, p2.x(), p2.y(), p2.z()));
        final var q = config.orientation();
        settings.setAxisX1(JoltFixedConstraintHandle.rotate((float) q.x(), (float) q.y(), (float) q.z(), (float) q.w(), Vec3.sAxisX()));
        settings.setAxisY1(JoltFixedConstraintHandle.rotate((float) q.x(), (float) q.y(), (float) q.z(), (float) q.w(), Vec3.sAxisY()));
        for (int i = 0; i < 6; i++) settings.makeFreeAxis(i);

        final var record = new JoltPhysicsScene.JointRecord();
        record.joltIdA = a == null ? scene.groundBodyId() : a.joltId;
        record.joltIdB = b == null ? scene.groundBodyId() : b.joltId;
        record.constraint = scene.createConstraint(settings, record.joltIdA, record.joltIdB);
        if (staff && JoltDebugLogging.STAFF) {
            Sable.LOGGER.info("[SableJolt:staff] body={} anchor={} orientation={} targetOrigin={}",
                    b != null ? b.runtimeId : -1, p2, q, handle.targetOrigin);
        }
        handle.attach(scene.registerJoint(record));
        return handle;
    }

    @Override
    protected void setMotorImpl(int axis, double target, double stiffness, double damping, boolean limited, double maxForce) {
        final var record = this.record();
        if (record != null && record.constraint instanceof SixDofConstraint constraint) {
            final double offset = axis < 3 && targetOrigin != null ? targetOrigin.get(axis) : 0;
            motors.set(constraint, axis, target - offset, stiffness, damping, limited, maxForce);
        }
    }
}
