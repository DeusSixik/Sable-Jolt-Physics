package dev.behindthescenery.sablejolt;

import dev.behindthescenery.sablejolt.box.JoltBoxHandle;
import dev.behindthescenery.sablejolt.constraint.fixed.JoltFixedConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.free.JoltFreeConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.generic.JoltGenericConstraintHandle;
import dev.behindthescenery.sablejolt.constraint.rotary.JoltRotaryConstraintHandle;
import dev.behindthescenery.sablejolt.rope.JoltRopeHandle;
import dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis;
import dev.ryanhcode.sable.api.physics.constraint.FixedConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.FreeConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintHandle;
import dev.ryanhcode.sable.api.physics.constraint.PhysicsConstraintHandle;
import dev.ryanhcode.sable.api.physics.constraint.RotaryConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.mass.MassData;
import dev.ryanhcode.sable.api.physics.object.box.BoxPhysicsObject;
import dev.ryanhcode.sable.api.physics.object.rope.RopeHandle;
import dev.ryanhcode.sable.companion.math.Pose3d;
import dev.ryanhcode.sable.physics.impl.rapier.Rapier3D;
import dev.ryanhcode.sable.physics.impl.rapier.RapierReference;
import dev.ryanhcode.sable.physics.impl.rapier.box.RapierBoxHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.fixed.RapierFixedConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.free.RapierFreeConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.generic.RapierGenericConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.constraint.rotary.RapierRotaryConstraintHandle;
import dev.ryanhcode.sable.physics.impl.rapier.rope.RapierRopeHandle;
import org.joml.Matrix3d;
import org.joml.Quaterniond;
import org.joml.Vector3d;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis.*;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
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

    @ParameterizedTest
    @ValueSource(doubles = {0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.95})
    void suddenWinch(double length) {
        start(-11);
        var points = List.of(new Vector3d(0, 64, 0), new Vector3d(0, 63, 0), new Vector3d(0, 62, 0));
        var reference = RapierRopeHandle.create(rapier.handle, 0.1, points);
        var candidate = JoltRopeHandle.create(jolt, 0.1, points);
        for (var rope : List.of(reference, candidate)) {
            rope.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
        }
        for (int i = 0; i < 12; i++) advance();
        for (var rope : List.of(reference, candidate)) {
            rope.setFirstSegmentLength(length);
            rope.wakeUp();
        }
        var expected = List.of(new Vector3d(), new Vector3d(), new Vector3d());
        var actual = List.of(new Vector3d(), new Vector3d(), new Vector3d());
        for (int i = 1; i <= 80; i++) {
            advance();
            reference.readPose(expected);
            candidate.readPose(actual);
            checks.vector(step, "anchor (blocks)", expected.getFirst(), actual.getFirst(), 0.01);
            // Allow one point diameter during the initial whip. Compare positions,
            // since a folded rope can have the right span on the wrong side.
            checks.vector(step, "free end (blocks)", expected.getLast(), actual.getLast(), i < 40 ? 0.2 : 0.05);
            if (i >= 40) checks.vector(step, "middle (blocks)", expected.get(1), actual.get(1), 0.05);
        }
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void ropeEndpointInsideMount(boolean end) {
        start(0);
        int mount = chassis(new Quaterniond(), new Matrix3d().scaling(40.0 / 6));
        double[] points = end ? new double[]{10, 2.2, 0, 10, 1.2, 0} : new double[]{10, 1.2, 0, 10, 2.2, 0};
        long reference = Rapier3D.createRope(rapier.handle, 0.125, 1, points, 2);
        long candidate = jolt.createRope(0.125, 1, points, 2);
        Rapier3D.setRopeAttachment(rapier.handle, reference, mount, 0.5, 0.5, 0.5, end);
        jolt.setRopeAttachment(candidate, mount, 0.5, 0.5, 0.5, end);
        var expected = new double[7];
        var actual = new JoltPhysicsScene.PoseCache();
        for (int i = 0; i < 20; i++) {
            advance();
            Rapier3D.getPose(rapier.handle, mount, expected);
            jolt.getPose(mount, actual);
            int offset = end ? 3 : 0;
            double[] a = Rapier3D.queryRope(rapier.handle, reference);
            double[] b = jolt.queryRope(candidate);
            // Rapier uses a soft zero-length rope for the attachment. Jolt's
            // point constraint should stay at least as close to the anchor.
            double referenceSlip = new Vector3d(expected).distance(a[offset], a[offset + 1], a[offset + 2]);
            double slip = new Vector3d(actual.p1, actual.p2, actual.p3).distance(b[offset], b[offset + 1], b[offset + 2]);
            checks.scalar(step, "excess endpoint slip (blocks)", 0, Math.max(0, slip - referenceSlip), 0.02);
            checks.scalar(step, "point constraint slip (blocks)", 0, slip, 0.02);
        }
        assertTrue(jolt.body(mount).filteredPairs == 1);
        jolt.setRopeAttachment(candidate, mount, 0.5, 0.5, 0.5, end);
        assertTrue(jolt.body(mount).filteredPairs == 1);
        jolt.setRopeAttachment(candidate, -1, 10, 1.2, 0, end);
        assertTrue(jolt.body(mount).filteredPairs == 0);
        jolt.setRopeAttachment(candidate, mount, 0.5, 0.5, 0.5, end);
        if (end) {
            jolt.removeRopePointAtStart(candidate);
            jolt.removeRopePointAtStart(candidate);
            assertTrue(jolt.body(mount).filteredPairs == 0);
            jolt.step(DT);
        }
        jolt.removeRope(candidate);
        assertTrue(jolt.body(mount).filteredPairs == 0);
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void longRope(boolean attached) {
        start(-11);
        var points = new ArrayList<Vector3d>();
        var expected = new ArrayList<Vector3d>();
        var actual = new ArrayList<Vector3d>();
        for (int i = 0; i <= 8; i++) {
            points.add(new Vector3d(1000, 64 - i, 0));
            expected.add(new Vector3d());
            actual.add(new Vector3d());
        }
        var reference = RapierRopeHandle.create(rapier.handle, 0.1, points);
        var candidate = JoltRopeHandle.create(jolt, 0.1, points);
        if (attached) {
            reference.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
            candidate.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
        }
        for (int i = 0; i < 80; i++) {
            if (attached && i >= 10 && i < 40) {
                double length = 1 - (i - 9) * 0.02;
                reference.setFirstSegmentLength(length);
                candidate.setFirstSegmentLength(length);
                reference.wakeUp();
                candidate.wakeUp();
            }
            advance();
            reference.readPose(expected);
            candidate.readPose(actual);
            for (int k = 0; k < points.size(); k++) {
                checks.vector(step, "rope point " + k + " (blocks)", expected.get(k), actual.get(k), 0.1);
            }
        }
        checks.verify();
    }

    @Test
    void hoseSagBetweenTwoWorldAnchors() {
        start(-11);
        var points = new ArrayList<Vector3d>();
        var expected = new ArrayList<Vector3d>();
        var actual = new ArrayList<Vector3d>();
        for (int i = 0; i <= 8; i++) {
            points.add(new Vector3d(100 + i * 0.875, 64, 0));
            expected.add(new Vector3d());
            actual.add(new Vector3d());
        }
        var reference = RapierRopeHandle.create(rapier.handle, 0.1, points);
        var candidate = JoltRopeHandle.create(jolt, 0.1, points);
        for (var rope : List.of(reference, candidate)) {
            rope.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
            rope.setAttachment(RopeHandle.AttachmentPoint.END, points.getLast(), null);
            rope.setFirstSegmentLength(1);
        }
        for (int i = 0; i < 160; i++) {
            advance();
            reference.readPose(expected);
            candidate.readPose(actual);
            checks.vector(step, "hose start (blocks)", expected.getFirst(), actual.getFirst(), 0.01);
            checks.vector(step, "hose end (blocks)", expected.getLast(), actual.getLast(), 0.01);
            checks.vector(step, "hose midpoint (blocks)", expected.get(4), actual.get(4), 0.1);
        }
        checks.verify();
    }

    @Test
    void winchReattachesAfterChangingPointCount() {
        start(-11);
        var points = List.of(new Vector3d(100, 64, 0), new Vector3d(100, 63, 0), new Vector3d(100, 62, 0));
        var reference = RapierRopeHandle.create(rapier.handle, 0.1, points);
        var candidate = JoltRopeHandle.create(jolt, 0.1, points);
        for (var rope : List.of(reference, candidate)) {
            rope.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
        }
        advance();
        for (int cycle = 0; cycle < 10; cycle++) {
            boolean extend = cycle % 2 == 0;
            var anchor = extend ? new Vector3d(100, 65, 0) : points.getFirst();
            for (var rope : List.of(reference, candidate)) {
                if (extend) rope.addPoint(anchor);
                else rope.removeFirstPoint();
                rope.setAttachment(RopeHandle.AttachmentPoint.START, anchor, null);
                rope.wakeUp();
            }
            advance();
            var expected = new ArrayList<Vector3d>();
            var actual = new ArrayList<Vector3d>();
            for (int i = 0; i < (extend ? 4 : 3); i++) {
                expected.add(new Vector3d());
                actual.add(new Vector3d());
            }
            reference.readPose(expected);
            candidate.readPose(actual);
            checks.vector(step, "winch anchor (blocks)", expected.getFirst(), actual.getFirst(), 0.01);
            checks.vector(step, "winch end (blocks)", expected.getLast(), actual.getLast(), 0.05);
        }
        reference.remove();
        candidate.remove();
        advance();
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
    void retargetBogieUnderMovingCar() {
        start(0);
        var car = new Box(10, 64, 40, new Quaterniond());
        var wheel = new Box(10, 63.5, 10, new Quaterniond());
        var pivot = new Vector3d(0, -0.5, 0);
        var pair = joint(car, wheel, pivot, Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z));
        for (var handle : pair) {
            handle.setContactsEnabled(false);
            for (var axis : ANGULAR) handle.setLimit(axis, 0, 0);
        }
        advance();
        car.impulse(new Vector3d(50, 0, 0), new Vector3d(0, 2, 0));
        for (int i = 0; i < 80; i++) {
            for (var handle : pair) handle.setFrame1(pivot, new Quaterniond());
            advance();
            car.read();
            wheel.read();
            var expected = car.expected.orientation().transform(pivot, new Vector3d()).add(car.expected.position());
            var actual = car.getPose().orientation().transform(pivot, new Vector3d()).add(car.getPose().position());
            checks.vector(step, "bogie pivot slip (blocks)", expected.sub(wheel.expected.position()),
                    actual.sub(wheel.getPose().position()), 0.01);
            checks.orientation(step, wheel.expected.orientation(), wheel.getPose().orientation(), 2);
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
    void toggleCachedContacts() {
        start(0);
        var car = new Box(10, 64, 10, new Quaterniond());
        var wheel = new Box(10.5, 64, 10, new Quaterniond());
        var pair = joint(car, wheel, new Vector3d(), Set.of());
        advance();
        car.read();
        wheel.read();
        double separation = car.getPose().position().distance(wheel.getPose().position());
        assertTrue(separation > 0.5 && separation < 0.95);
        for (var handle : pair) handle.setContactsEnabled(false);
        for (int i = 0; i < 3; i++) {
            advance();
            car.read();
            wheel.read();
            checks.scalar(step, "cached contact disabled (blocks)", separation,
                    car.getPose().position().distance(wheel.getPose().position()), 0.01);
        }
        for (var handle : pair) handle.setContactsEnabled(true);
        for (int i = 0; i < 15; i++) advance();
        car.read();
        wheel.read();
        assertTrue(car.getPose().position().distance(wheel.getPose().position()) > 0.95);
        checks.verify();
    }

    @Test
    void contactFilterRestoresLastPair() {
        start(0);
        var car = new Box(10, 64, 10, new Quaterniond());
        var wheel = new Box(10.5, 64, 10, new Quaterniond());
        var first = joint(car, wheel, new Vector3d(), Set.of());
        var second = joint(wheel, car, new Vector3d(), Set.of());
        for (var handle : first) handle.setContactsEnabled(false);
        for (var handle : second) handle.setContactsEnabled(false);
        advance();
        first.forEach(PhysicsConstraintHandle::remove);
        for (int i = 0; i < 4; i++) {
            advance();
            car.read();
            wheel.read();
            checks.scalar(step, "separation with one filter (blocks)", 0.5,
                    car.getPose().position().distance(wheel.getPose().position()), 0.01);
        }
        second.forEach(PhysicsConstraintHandle::remove);
        for (int i = 0; i < 30; i++) advance();
        car.read();
        wheel.read();
        assertTrue(car.expected.position().distance(wheel.expected.position()) > 0.95);
        assertTrue(car.getPose().position().distance(wheel.getPose().position()) > 0.95);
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

    @ParameterizedTest
    @ValueSource(strings = {"fixed", "rotary", "generic", "rail", "limit"})
    void impulseInJointFrame(String kind) {
        start(-11);
        var q = new Quaterniond().rotationZ(Math.PI / 2);
        var box = new Box(10, 64, 10, kind.equals("fixed") ? q : new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        List<? extends PhysicsConstraintHandle> pair;
        if (kind.equals("fixed")) {
            long id = Rapier3D.addFixedConstraint(rapier.handle, -1, box.reference.getRuntimeId(),
                    10, 64, 0, 0, 0, 0, q.x, q.y, q.z, q.w);
            var config = new FixedConstraintConfiguration(anchor, new Vector3d(), q);
            pair = List.of(new RapierFixedConstraintHandle(rapier.handle, id),
                    JoltFixedConstraintHandle.create(jolt, null, box, config));
        } else if (kind.equals("rotary")) {
            long id = Rapier3D.addRotaryConstraint(rapier.handle, -1, box.reference.getRuntimeId(),
                    10, 64, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
            var axis = new Vector3d(1, 0, 0);
            var config = new RotaryConstraintConfiguration(anchor, new Vector3d(), axis, axis);
            pair = List.of(new RapierRotaryConstraintHandle(rapier.handle, id),
                    JoltRotaryConstraintHandle.create(jolt, null, box, config));
        } else {
            var joints = joint(null, box, anchor, switch (kind) {
                case "rail" -> Set.of(LINEAR_X, LINEAR_Z);
                case "limit" -> Set.of(LINEAR_Z);
                default -> Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z);
            });
            for (var handle : joints) {
                handle.setFrame1(anchor, q);
                handle.setFrame2(new Vector3d(), q);
                if (kind.equals("limit")) handle.setLimit(LINEAR_X, 0, 0);
            }
            pair = joints;
        }
        for (int i = 0; i < 4; i++) {
            advance();
            var expected = new Vector3d();
            var actual = new Vector3d();
            pair.getFirst().getJointImpulses(expected, new Vector3d());
            pair.getLast().getJointImpulses(actual, new Vector3d());
            assertTrue(kind.equals("limit") || expected.length() > 0.1);
            checks.vector(step, "joint frame impulse (N s)", expected, actual, 0.01);
        }
        checks.verify();
    }

    @Test
    void offsetSupportReaction() {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var pair = joint(null, box, new Vector3d(11, 64, 0), Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z, ANGULAR_Z));
        for (var h : pair) h.setFrame2(new Vector3d(1, 0, 0), new Quaterniond());
        for (int i = 0; i < 10; i++) {
            advance();
            var linear = new Vector3d();
            var torque = new Vector3d();
            var expected = new Vector3d();
            var expectedTorque = new Vector3d();
            pair.getFirst().getJointImpulses(expected, expectedTorque);
            pair.getLast().getJointImpulses(linear, torque);
            checks.vector(step, "support impulse (N s)", expected, linear, 0.01);
            checks.vector(step, "support angular impulse (N m s)", expectedTorque, torque, 0.01);
        }
        checks.verify();
    }

    @Test
    void railFrameUpdateKeepsLastReaction() {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        var pair = joint(null, box, anchor, Set.of(LINEAR_Y, LINEAR_Z, ANGULAR_X));
        for (int i = 0; i < 10; i++) {
            advance();
            var next = new Quaterniond().rotationY(i * 0.01);
            for (var handle : pair) {
                handle.setFrame1(anchor, next);
                handle.setFrame2(new Vector3d(), next);
            }
            var expected = new Vector3d();
            var actual = new Vector3d();
            pair.getFirst().getJointImpulses(expected, new Vector3d());
            pair.getLast().getJointImpulses(actual, new Vector3d());
            checks.vector(step, "previous rail reaction (N s)", expected, actual, 0.01);
        }
        pair.forEach(PhysicsConstraintHandle::remove);
        advance();
        checks.verify();
    }

    @Test
    void bogieReleasesLimitAfterFrameChange() {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        var pair = joint(null, box, anchor, Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z, ANGULAR_X));
        for (var handle : pair) {
            handle.setLimit(ANGULAR_Y, 0, 0);
            handle.setFrame1(anchor, new Quaterniond());
            handle.setFrame2(new Vector3d(), new Quaterniond());
            handle.setLimit(ANGULAR_Y, -1, 1);
            handle.setLimit(ANGULAR_X, -1, 1);
        }
        advance();
        box.impulse(new Vector3d(), new Vector3d(1, 1, 0));
        for (int i = 0; i < 15; i++) {
            advance();
            box.comparePose(0.01, 1);
        }
        assertTrue(Math.abs(box.expected.orientation().y()) > 0.05);
        checks.verify();
    }

    @Test
    void genericMotorBeforeFrameChange() {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        var pair = joint(null, box, new Vector3d(9, 64, 0), Set.of());
        for (var handle : pair) {
            handle.setMotor(LINEAR_X, 0, 100, 10, false, 0);
        }
        for (int i = 0; i < 20; i++) {
            if (i == 4) {
                for (var handle : pair) handle.setFrame1(new Vector3d(9, 64, 0), new Quaterniond());
            }
            advance();
            box.comparePose(0.05, 1);
        }
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void releaseSleepingSupport(boolean fixed) {
        start(-11);
        var box = new Box(10, 64, 10, new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        List<? extends PhysicsConstraintHandle> pair;
        if (fixed) {
            long id = Rapier3D.addFixedConstraint(rapier.handle, -1, box.reference.getRuntimeId(),
                    10, 64, 0, 0, 0, 0, 0, 0, 0, 1);
            var config = new FixedConstraintConfiguration(anchor, new Vector3d(), new Quaterniond());
            pair = List.of(new RapierFixedConstraintHandle(rapier.handle, id),
                    JoltFixedConstraintHandle.create(jolt, null, box, config));
        } else {
            pair = joint(null, box, anchor, Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z));
        }
        for (int i = 0; i < 400; i++) advance();
        assertFalse(jolt.body(box.getRuntimeId()).body.isActive());
        pair.forEach(PhysicsConstraintHandle::remove);
        for (int i = 0; i < 16; i++) {
            advance();
            box.comparePose(0.05, 1);
        }
        assertTrue(box.expected.position().y() < 63.2);
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(strings = {"none", "present", "add", "remove"})
    void sleepTimeIndependentOfRemoteRope(String mode) {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        List<RopeHandle> ropes = List.of();
        for (int i = 0; i < 84; i++) {
            if (!mode.equals("none") && i == (mode.equals("add") ? 40 : 0)) {
                var points = List.of(new Vector3d(1000, 64, 0), new Vector3d(1000, 63, 0));
                ropes = List.of(RapierRopeHandle.create(rapier.handle, 0.1, points),
                        JoltRopeHandle.create(jolt, 0.1, points));
                for (var rope : ropes) rope.setAttachment(RopeHandle.AttachmentPoint.START, points.getFirst(), null);
            }
            if (mode.equals("remove") && i == 40) ropes.forEach(RopeHandle::remove);
            advance();
            if (!jolt.body(box.getRuntimeId()).body.isActive()) break;
        }
        assertFalse(jolt.body(box.getRuntimeId()).body.isActive(), "Still awake after " + step * DT + " s");
        assertEquals(2.0, step * DT, DT + 1e-6);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void motorRetainsCapAcrossRetarget(boolean angular) {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        var anchor = new Vector3d(10, 64, 0);
        var pair = joint(null, box, anchor, Set.of());
        var axis = angular ? ANGULAR_X : LINEAR_X;
        for (var handle : pair) handle.setMotor(axis, 0.5, 100, 10, true, 1);
        advance();
        for (var handle : pair) handle.setMotor(axis, 1, 100, 10, false, 0);
        for (int i = 0; i < 10; i++) {
            if (i == 4) {
                for (var handle : pair) handle.setFrame1(anchor, new Quaterniond());
            }
            advance();
            box.comparePose(0.005, 0.5);
        }
        // A new explicit cap must still replace the old one.
        for (var handle : pair) handle.setMotor(axis, 1, 100, 10, true, 10);
        for (int i = 0; i < 10; i++) {
            advance();
            box.comparePose(0.005, 0.5);
        }
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(strings = {"xy", "xyz", "lockedX", "lockAfterMotor", "dampedX", "offX", "mixedSigns"})
    void angularMotorComponents(String mode) {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        var pair = joint(null, box, new Vector3d(10, 64, 0),
                mode.equals("lockedX") ? Set.of(ANGULAR_X) : Set.of());
        for (var handle : pair) {
            double stiffness = mode.equals("dampedX") || mode.equals("offX") ? 0 : 100;
            handle.setMotor(ANGULAR_X, mode.equals("mixedSigns") ? -0.35 : 0.8, stiffness,
                    mode.equals("offX") ? 0 : 16, false, 0);
            handle.setMotor(ANGULAR_Y, 0.8, 100, 16, false, 0);
            if (mode.equals("xyz")) handle.setMotor(ANGULAR_Z, 0.8, 100, 16, false, 0);
            if (mode.equals("lockAfterMotor")) handle.lockAxes(ANGULAR_X);
        }
        for (int i = 0; i < 60; i++) {
            advance();
            box.comparePose(0.01, 2);
        }
        checks.verify();
    }

    @Test
    void incompatibleAngularTargetsStayNormalized() {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        var candidate = joint(null, box, new Vector3d(10, 64, 0), Set.of()).getLast();
        // Three simultaneous quarter turns require a quaternion with |xyz| > 1.
        // Only check Jolt's fallback here, since no pose can meet all three.
        for (var axis : ANGULAR) candidate.setMotor(axis, Math.PI / 2, 100, 16, false, 0);
        for (int i = 0; i < 60; i++) {
            advance();
            box.read();
            assertEquals(1, box.getPose().orientation().lengthSquared(), 1e-5);
        }
        var q = box.getPose().orientation();
        assertEquals(0, q.w(), 0.01);
        assertEquals(q.x(), q.y(), 0.01);
        assertEquals(q.y(), q.z(), 0.01);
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
        // For boxes both engines take offsets relative to the centre of mass.
        long id = Rapier3D.addFreeConstraint(rapier.handle, a == null ? -1 : a.reference.getRuntimeId(),
                b == null ? -1 : b.reference.getRuntimeId(), 0, 0, 0, 0, 0, 0,
                orientation.x, orientation.y, orientation.z, orientation.w);
        var config = new FreeConstraintConfiguration(new Vector3d(), new Vector3d(), orientation);
        var candidate = JoltFreeConstraintHandle.create(jolt, a, b, config, a == null);
        assertTrue(candidate.isValid(), "Jolt failed to create the free joint");
        return List.of(new RapierFreeConstraintHandle(rapier.handle, id), candidate);
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void hoseDamperAgainstWorld(boolean groundFirst) {
        start(0);
        var box = new Box(10, 64, 10, new Quaterniond());
        var pair = freeJoint(groundFirst ? null : box, groundFirst ? box : null, new Quaterniond());
        for (var handle : pair) {
            for (var axis : ANGULAR) handle.setMotor(axis, 0, 0, 1.3, false, 0);
            for (var axis : LINEAR) handle.setMotor(axis, 0, 0, 0.25, false, 0);
        }
        box.impulse(new Vector3d(10, 0, 0), new Vector3d(1, 0, 0));
        for (int i = 0; i < 40; i++) {
            advance();
            checks.vector(step, "linear damping (blocks/s)", rapier.velocity(box.reference.getRuntimeId()),
                    velocity(box.getRuntimeId()), 0.01);
            checks.vector(step, "angular damping (rad/s)", rapier.angularVelocity(box.reference.getRuntimeId()),
                    angularVelocity(box.getRuntimeId()), 0.01);
        }
        checks.verify();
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

    @ParameterizedTest
    @ValueSource(ints = {10, 10000, 1000000})
    void staffDragAndRotate(int x) {
        start(0);
        // Rapier integrates standalone boxes in float. At a million blocks
        // a single solver increment is smaller than one ULP. Translate the
        // reference scene so that a one-block drag is still measurable.
        int referenceX = x == 1_000_000 ? 10 : x;
        var box = new Box(referenceX, 64, 40, new Quaterniond());
        if (referenceX != x) jolt.teleportObject(box.getRuntimeId(), x, 64, 0, 0, 0, 0, 1);
        var orientation = new Quaterniond().rotationY(Math.PI / 4);
        var candidateTarget = orientation.transformInverse(new Vector3d(x + 1, 64, 0));
        var referenceTarget = orientation.transformInverse(new Vector3d(referenceX + 1, 64, 0));
        for (int i = 0; i < 20; i++) {
            var pair = freeJoint(null, box, orientation);
            for (var handle : pair) {
                var target = handle == pair.getFirst() ? referenceTarget : candidateTarget;
                for (var axis : ANGULAR) handle.setMotor(axis, 0, 10000, 850, false, 0);
                for (var axis : LINEAR) handle.setMotor(axis, target.get(axis.ordinal()), 2650, 125, false, 0);
            }
            advance();
            box.read();
            checks.vector(step, "position (blocks)", new Vector3d(box.expected.position()).add(x - referenceX, 0, 0),
                    box.getPose().position(), 0.05);
            checks.orientation(step, box.expected.orientation(), box.getPose().orientation(), 2);
            checks.vector(step, "angular velocity (rad/s)", rapier.angularVelocity(box.reference.getRuntimeId()),
                    angularVelocity(box.getRuntimeId()), 0.25);
            pair.forEach(PhysicsConstraintHandle::remove);
        }
        checks.verify();
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void staffOnBearing(boolean allowedAxis) {
        start(0);
        var box = new Box(10, 64, 40, new Quaterniond());
        long id = Rapier3D.addRotaryConstraint(rapier.handle, -1, box.reference.getRuntimeId(),
                10, 64, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0);
        var axis = new Vector3d(0, 1, 0);
        var config = new RotaryConstraintConfiguration(new Vector3d(10, 64, 0), new Vector3d(), axis, axis);
        var hinge = JoltRotaryConstraintHandle.create(jolt, null, box, config);
        assertTrue(hinge.isValid() && Rapier3D.isConstraintValid(rapier.handle, id));
        var target = allowedAxis ? new Quaterniond().rotationY(Math.PI / 4) : new Quaterniond().rotationX(Math.PI / 4);
        for (int i = 0; i < 20; i++) {
            var pair = freeJoint(null, box, target);
            for (var handle : pair) {
                for (var motor : ANGULAR) handle.setMotor(motor, 0, 10000, 850, false, 0);
            }
            advance();
            box.comparePose(0.01, 2);
            pair.forEach(PhysicsConstraintHandle::remove);
        }
        assertEquals(allowedAxis, Math.abs(box.expected.orientation().y()) > 0.3);
        checks.verify();
    }

    @Test
    void staffWakesSleepingBox() {
        start(0);
        var box = new Box(10, 64, 40, new Quaterniond());
        for (int i = 0; i < 160; i++) advance();
        assertFalse(jolt.body(box.getRuntimeId()).body.isActive());
        for (var handle : freeJoint(null, box, new Quaterniond())) {
            handle.setMotor(LINEAR_X, 11, 2650, 125, false, 0);
        }
        for (int i = 0; i < 10; i++) {
            advance();
            box.comparePose(0.05, 1);
        }
        assertTrue(box.expected.position().x() > 10.9);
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
