package dev.behindthescenery.sablejolt;

import dev.behindthescenery.sablejolt.box.JoltBoxHandle;
import dev.behindthescenery.sablejolt.constraint.fixed.JoltFixedConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.free.JoltFreeConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.generic.JoltGenericConstraintHandle;
import dev.behindthescenery.sablejolt.rope.JoltRopeHandle;
import dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis;
import dev.ryanhcode.sable.api.physics.constraint.FixedConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.FreeConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintHandle;
import dev.ryanhcode.sable.api.physics.constraint.PhysicsConstraintHandle;
import dev.ryanhcode.sable.api.physics.mass.MassData;
import dev.ryanhcode.sable.api.physics.object.box.BoxPhysicsObject;
import dev.ryanhcode.sable.api.physics.object.rope.RopeHandle;
import dev.ryanhcode.sable.companion.math.Pose3d;
import dev.ryanhcode.sable.physics.impl.rapier.Rapier3D;
import dev.ryanhcode.sable.physics.impl.rapier.RapierReference;
import dev.ryanhcode.sable.physics.impl.rapier.box.RapierBoxHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.free.RapierFreeConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.generic.RapierGenericConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.rope.RapierRopeHandle;
import org.joml.Matrix3d;
import org.joml.Quaterniond;
import org.joml.Vector3d;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;
import java.util.Set;

import static dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis.*;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PhysicsParityTest {
    private static final double DT = 0.025;
    private final ParityChecks checks = new ParityChecks();
    private RapierReference rapier;
    private JoltPhysicsScene jolt;
    private int step;

    @BeforeAll
    static void loadNatives() {
        JoltNative.ensureInitialized();
    }

    private void start(double gravityY) {
        rapier = new RapierReference(gravityY, 0.09, 18, 2);
        jolt = new JoltPhysicsScene(0, gravityY, 0, 0.09);
        jolt.configSolverIterations(18, 2);
        assertTrue(jolt.isRapierCompatible(), "Expected rapier_compatible_physics=true in the test directory");
    }

    @AfterEach
    void dispose() {
        try {
            if (jolt != null) jolt.dispose();
        } finally {
            if (rapier != null) rapier.close();
        }
    }

    private void advance() {
        if (step % 2 == 0) {
            rapier.beginTick();
            jolt.prePhysicsTick();
        }
        rapier.step(DT);
        jolt.step(DT);
        step++;
    }

    private final class Box extends BoxPhysicsObject {
        final RapierBoxHandle reference;
        final Pose3d expected = new Pose3d();

        Box(double x, double y, double mass, Quaterniond orientation) {
            super(new Pose3d(), new Vector3d(0.5), mass);
            expected.position().set(x, y, 0);
            expected.orientation().set(orientation);
            reference = RapierBoxHandle.create(rapier.handle, expected, getHalfExtents(), mass);
            handle = JoltBoxHandle.create(jolt, expected, getHalfExtents(), mass);
            read();
        }

        @Override
        public boolean isRemoved() {
            return handle == null;
        }

        void read() {
            reference.readPose(expected);
            updatePose();
        }

        void impulse(Vector3d linear, Vector3d angular) {
            rapier.impulse(reference.getRuntimeId(), linear, angular);
            jolt.applyForceAndTorque(getRuntimeId(), linear.x, linear.y, linear.z,
                    angular.x, angular.y, angular.z, true);
        }

        void comparePose(double distance, double degrees) {
            read();
            checks.vector(step, "position (blocks)", expected.position(), getPose().position(), distance);
            checks.orientation(step, expected.orientation(), getPose().orientation(), degrees);
        }
    }

    private Vector3d velocity(int id) {
        var cache = new JoltPhysicsScene.PoseCache();
        jolt.getLinearVelocity(id, cache);
        return new Vector3d(cache.p1, cache.p2, cache.p3);
    }

    private Vector3d angularVelocity(int id) {
        var cache = new JoltPhysicsScene.PoseCache();
        jolt.getAngularVelocity(id, cache);
        return new Vector3d(cache.p1, cache.p2, cache.p3);
    }

    @ParameterizedTest(name = "hanging rope at x={0}")
    @ValueSource(ints = {0, 1000})
    void hangingRope(int x) {
        start(-11);
        var points = List.of(new Vector3d(x, 64, 0), new Vector3d(x, 63, 0));
        var reference = RapierRopeHandle.create(rapier.handle, 0.1, points);
        var candidate = JoltRopeHandle.create(jolt, 0.1, points);
        for (RopeHandle rope : List.of(reference, candidate)) {
            rope.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
        }
        var expected = List.of(new Vector3d(), new Vector3d());
        var actual = List.of(new Vector3d(), new Vector3d());
        for (int i = 0; i < 80; i++) {
            advance();
            reference.readPose(expected);
            candidate.readPose(actual);
            checks.scalar(step, "segment length (blocks)", expected.getFirst().distance(expected.getLast()),
                    actual.getFirst().distance(actual.getLast()), 0.01);
            checks.vector(step, "anchor (blocks)", expected.getFirst(), actual.getFirst(), 0.01);
            checks.vector(step, "free end (blocks)", expected.getLast(), actual.getLast(), 0.01);
        }
        checks.verify();
    }

    private List<GenericConstraintHandle> joint(Box a, Box b, Vector3d anchor, Set<ConstraintJointAxis> locked) {
        int mask = 0;
        for (var axis : locked) mask |= 1 << axis.ordinal();
        long id = Rapier3D.addGenericConstraint(rapier.handle, a == null ? -1 : a.reference.getRuntimeId(),
                b.reference.getRuntimeId(), anchor.x, anchor.y, anchor.z, 0, 0, 0, 1,
                0, 0, 0, 0, 0, 0, 1, mask);
        var config = new GenericConstraintConfiguration(anchor, new Vector3d(),
                new Quaterniond(), new Quaterniond(), locked);
        var candidate = JoltGenericConstraintHandle.create(jolt, a, b, config);
        assertTrue(candidate.isValid(), "Jolt failed to create the generic joint");
        return List.of(new RapierGenericConstraintHandle(rapier.handle, id), candidate);
    }

    @ParameterizedTest(name = "bogie after setFrame{0}")
    @ValueSource(ints = {1, 2})
    void bogieRetainsLocks(int side) {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        var pair = joint(null, box, anchor, Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z));
        for (var handle : pair) {
            for (var axis : ANGULAR) handle.setLimit(axis, 0, 0);
        }
        advance();
        box.comparePose(0.01, 1);
        for (var handle : pair) {
            if (side == 1) handle.setFrame1(anchor, new Quaterniond());
            else handle.setFrame2(new Vector3d(), new Quaterniond());
        }
        box.impulse(new Vector3d(), new Vector3d(0, 1, 0));
        for (int i = 0; i < 40; i++) {
            advance();
            box.comparePose(0.01, 1);
        }
        checks.verify();
    }

    @Test
    void disabledContactsBetweenCarAndWheels() {
        start(0);
        var car = new Box(10, 64, 10, new Quaterniond());
        var wheel = new Box(10.5, 64, 10, new Quaterniond());
        for (var handle : joint(car, wheel, new Vector3d(), Set.of())) {
            handle.setContactsEnabled(false);
        }
        for (int i = 0; i < 15; i++) {
            advance();
            car.read();
            wheel.read();
            checks.scalar(step, "separation (blocks)", car.expected.position().distance(wheel.expected.position()),
                    car.getPose().position().distance(wheel.getPose().position()), 0.01);
        }
        checks.verify();
    }

    @Test
    void jointReportsSupportingImpulse() {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var pair = joint(null, box, new Vector3d(10, 64, 0), Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z));
        for (int i = 0; i < 4; i++) {
            advance();
            var expected = new Vector3d();
            var actual = new Vector3d();
            pair.getFirst().getJointImpulses(expected, new Vector3d());
            pair.getLast().getJointImpulses(actual, new Vector3d());
            checks.vector(step, "linear joint impulse (N s)", expected, actual, 0.01);
        }
        checks.verify();
    }

    @Test
    void genericMotorBeforeFrameChange() {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        for (var handle : joint(null, box, new Vector3d(9, 64, 0), Set.of())) {
            handle.setMotor(LINEAR_X, 0, 100, 10, false, 0);
        }
        for (int i = 0; i < 20; i++) {
            advance();
            box.comparePose(0.05, 1);
        }
        checks.verify();
    }

    @Test
    void staffLockResistsImpulse() {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        long id = Rapier3D.addFixedConstraint(rapier.handle, -1, box.reference.getRuntimeId(),
                10, 64, 0, 0, 0, 0, 0, 0, 0, 1);
        var config = new FixedConstraintConfiguration(new Vector3d(10, 64, 0), new Vector3d(), new Quaterniond());
        var lock = JoltFixedConstraintHandle.create(jolt, null, box, config);
        advance();
        box.impulse(new Vector3d(10, 10, 5), new Vector3d(1, 8, 2));
        for (int i = 0; i < 40; i++) {
            advance();
            assertTrue(Rapier3D.isConstraintValid(rapier.handle, id), "Sable lost the lock");
            assertTrue(lock.isValid(), "Jolt lost the lock");
            box.comparePose(0.01, 1);
        }
        checks.verify();
    }

    private List<PhysicsConstraintHandle> freeJoint(Box a, Box b, Quaterniond orientation) {
        // Both anchors are at the centres. Rapier takes local box offsets, while
        // the Jolt free handle projects a world point back into the second box.
        long id = Rapier3D.addFreeConstraint(rapier.handle, a == null ? -1 : a.reference.getRuntimeId(),
                b.reference.getRuntimeId(), 0, 0, 0, 0, 0, 0,
                orientation.x, orientation.y, orientation.z, orientation.w);
        var config = new FreeConstraintConfiguration(a == null ? new Vector3d() : a.getPose().position(),
                b.getPose().position(), orientation);
        var candidate = JoltFreeConstraintHandle.create(jolt, a, b, config, a == null);
        assertTrue(candidate.isValid(), "Jolt failed to create the free joint");
        return List.of(new RapierFreeConstraintHandle(rapier.handle, id), candidate);
    }

    @Test
    void hoseDampingAtRest() {
        start(-11);
        var a = new Box(10, 64, 10, new Quaterniond());
        var b = new Box(13, 64, 10, new Quaterniond());
        for (var handle : freeJoint(a, b, new Quaterniond())) {
            for (var axis : ANGULAR) handle.setMotor(axis, 0, 0, 1.3, false, 0);
            for (var axis : LINEAR) handle.setMotor(axis, 0, 0, 0.25, false, 0);
        }
        for (int i = 0; i < 10; i++) {
            advance();
            var expected = rapier.velocity(b.reference.getRuntimeId()).sub(rapier.velocity(a.reference.getRuntimeId()));
            var actual = velocity(b.getRuntimeId()).sub(velocity(a.getRuntimeId()));
            checks.vector(step, "relative velocity (blocks/s)", expected, actual, 0.01);
        }
        checks.verify();
    }

    @Test
    void staffDragAndRotate() {
        start(0);
        var box = new Box(10, 64, 40, new Quaterniond());
        var orientation = new Quaterniond().rotationY(Math.PI / 4);
        var target = orientation.transformInverse(new Vector3d(11, 64, 0));
        for (int i = 0; i < 20; i++) {
            var pair = freeJoint(null, box, orientation);
            for (var handle : pair) {
                for (var axis : ANGULAR) handle.setMotor(axis, 0, 10000, 850, false, 0);
                for (var axis : LINEAR) handle.setMotor(axis, target.get(axis.ordinal()), 2650, 125, false, 0);
            }
            advance();
            box.comparePose(0.05, 2);
            checks.vector(step, "angular velocity (rad/s)", rapier.angularVelocity(box.reference.getRuntimeId()),
                    angularVelocity(box.getRuntimeId()), 0.25);
            pair.forEach(PhysicsConstraintHandle::remove);
        }
        checks.verify();
    }

    private record ChassisMass(Matrix3d getInertiaTensor) implements MassData {
        @Override public double getMass() { return 40; }
        @Override public double getInverseMass() { return 1 / getMass(); }
        @Override public Matrix3d getInverseInertiaTensor() { return getInertiaTensor.invert(new Matrix3d()); }
        @Override public Vector3d getCenterOfMass() { return new Vector3d(0.5); }
    }

    private static int[] singleBlockSection(int collider) {
        int[] section = new int[ChunkSectionData.BLOCKS];
        section[0] = ((collider + 1) << 16) | 3; // VoxelNeighborhoodState.CORNER
        return section;
    }

    private int chassis(Quaterniond rotation, Matrix3d inertia) {
        int id = jolt.nextRuntimeId();
        var mass = new ChassisMass(inertia);
        var center = mass.getCenterOfMass();
        var position = new Vector3d(10, 1.2, 0);
        var voxel = Rapier3D.createVoxelColliderEntry(1, 1, 0, false, null);
        voxel.addBox(new Vector3d(), new Vector3d(1));
        rapier.addSubLevel(id, position, rotation, mass, singleBlockSection(voxel.handle()));
        var block = jolt.colliderRegistry.create(1, 1, 0, false, null, null);
        block.addBox(new Vector3d(), new Vector3d(1));
        jolt.createSubLevel(id, position, rotation);
        jolt.setCenterOfMass(id, center.x, center.y, center.z);
        jolt.setMassProperties(id, mass.getMass(), inertia);
        jolt.setLocalBounds(id, 0, 0, 0, 1, 1, 1);
        jolt.addChunk(0, 0, 0, singleBlockSection(block.colliderHandle), false, id);
        advance(); // Both engines have now applied the initial shape and mass.
        return id;
    }

    @Test
    void fourWheelSuspension() {
        start(-11);
        int id = chassis(new Quaterniond(), new Matrix3d().scaling(80, 120, 80));
        var expected = new double[7];
        var actual = new JoltPhysicsScene.PoseCache();
        Rapier3D.getPose(rapier.handle, id, expected);
        jolt.getPose(id, actual);
        // Sample all mounts before applying their impulses, like Offroad's batch.
        for (int i = 0; i < 200; i++) {
            double reference = wheelImpulse(expected[1], rapier.velocity(id).y);
            double candidate = wheelImpulse(actual.p2, velocity(id).y);
            for (int x : new int[]{-1, 1}) {
                for (double z : new double[]{-1.5, 1.5}) {
                    rapier.impulse(id, new Vector3d(0, reference, 0), new Vector3d(-z * reference, 0, x * reference));
                    jolt.applyForceAndTorque(id, 0, candidate, 0, -z * candidate, 0, x * candidate, true);
                }
            }
            advance();
            Rapier3D.getPose(rapier.handle, id, expected);
            jolt.getPose(id, actual);
            checks.scalar(step, "ride height (blocks)", expected[1], actual.p2, 0.05);
            checks.vector(step, "velocity (blocks/s)", rapier.velocity(id), velocity(id), 0.25);
            checks.vector(step, "angular velocity (rad/s)", rapier.angularVelocity(id), angularVelocity(id), 0.01);
        }
        checks.verify();
    }

    // Flat ground, unit tyre radius, suspension strength 10, no drive or steering.
    private static double wheelImpulse(double height, double velocityY) {
        if (height > 1.9) return 0;
        double compression = 0.65 - Math.clamp(height + 0.65 / 6 - 1, 0, 0.65);
        return (4000 * compression - 100 * velocityY) * DT;
    }

    @Test
    void offCenterImpulseOnRotatedBody() {
        start(0);
        int id = chassis(new Quaterniond().rotationXYZ(0.2, 0.6, 0.3),
                new Matrix3d(80, 5, -3, 5, 120, 10, -3, 10, 72));
        rapier.impulse(id, new Vector3d(0, 10, 0), new Vector3d(-15, 0, 10));
        jolt.applyForceAndTorque(id, 0, 10, 0, -15, 0, 10, true);
        checks.vector(step, "linear velocity (blocks/s)", rapier.velocity(id), velocity(id), 1e-5);
        checks.vector(step, "angular velocity (rad/s)", rapier.angularVelocity(id), angularVelocity(id), 1e-5);
        checks.verify();
    }
}
