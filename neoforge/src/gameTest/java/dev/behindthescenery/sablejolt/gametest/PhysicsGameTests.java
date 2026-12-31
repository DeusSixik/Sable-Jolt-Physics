package dev.behindthescenery.sablejolt.gametest;

import dev.ryanhcode.sable.api.physics.constraint.FixedConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.FreeConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.constraint.GenericConstraintConfiguration;
import dev.ryanhcode.sable.api.physics.object.rope.RopeHandle;
import dev.ryanhcode.sable.api.physics.object.rope.RopePhysicsObject;
import dev.ryanhcode.sable.api.sublevel.SubLevelContainer;
import dev.ryanhcode.sable.neoforge.gametest.SableTestHelper;
import dev.ryanhcode.sable.sublevel.system.SubLevelPhysicsSystem;
import net.minecraft.gametest.framework.GameTest;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;
import net.neoforged.fml.common.Mod;
import net.neoforged.neoforge.gametest.GameTestHolder;
import net.neoforged.neoforge.gametest.PrefixGameTestTemplate;
import org.joml.Quaterniond;
import org.joml.Vector3d;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Set;

import static dev.ryanhcode.sable.api.physics.constraint.ConstraintJointAxis.*;

@Mod("sable_jolt_tests")
@GameTestHolder("sable_jolt_tests")
@PrefixGameTestTemplate(false)
public final class PhysicsGameTests {
    static void measure(String name, double blocks) {
        try {
            Files.writeString(Path.of("measurements.properties"), name + "=" + blocks + "\n",
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static SubLevelPhysicsSystem physics(GameTestHelper helper) {
        var system = SubLevelContainer.getContainer(helper.getLevel()).physicsSystem();
        String expected = switch (System.getProperty("sablejolt.testBackend")) {
            case "jolt" -> "dev.behindthescenery.sablejolt.JoltPhysicsPipeline";
            case "rapier" -> "dev.ryanhcode.sable.physics.impl.rapier.RapierPhysicsPipeline";
            default -> throw new IllegalStateException("Missing test backend");
        };
        String actual = system.getPipeline().getClass().getName();
        helper.assertTrue(expected.equals(actual), "Expected " + expected + ", got " + actual);
        return system;
    }

    @GameTest(template = "room")
    public static void hangingRope(GameTestHelper helper) {
        winch(helper, 20, "winch");
    }

    @GameTest(template = "room")
    public static void suddenWinch(GameTestHelper helper) {
        winch(helper, 1, "suddenWinch");
    }

    private static void winch(GameTestHelper helper, int ticks, String measurement) {
        var physics = physics(helper);
        var anchor = SableTestHelper.absolutePosition(helper, new Vector3d(2, 10, 2));
        var rope = new RopePhysicsObject(List.of(new Vector3d(anchor), new Vector3d(anchor).add(0, -1, 0),
                new Vector3d(anchor).add(0, -2, 0)), 0.1);
        physics.addObject(rope);
        rope.setAttachment(RopeHandle.AttachmentPoint.START, anchor, null);
        var sequence = helper.startSequence().thenIdle(5);
        for (int tick = 1; tick <= ticks; tick++) {
            double length = 1 - 0.5 * tick / ticks;
            sequence.thenExecuteAfter(1, () -> {
                rope.setFirstSegmentLength(length);
                rope.wakeUp();
            });
        }
        sequence
                .thenExecuteAfter(20, () -> {
                    try {
                        helper.assertTrue(rope.isActive(), "Rope was unloaded");
                        rope.updatePose();
                        var points = rope.getPoints();
                        helper.assertTrue(points.getFirst().distance(anchor) < 0.02, "Anchor moved " + points);
                        double length = points.getLast().distance(anchor);
                        // The free end can pass above the anchor on a sudden pull.
                        measure(measurement, anchor.y - points.getLast().y);
                        // A sudden change can leave the rope slack or folded back.
                        helper.assertTrue(length <= 1.55 && (ticks == 1 || length >= 1.45),
                                "Winch length " + length + " points " + points);
                        for (var point : points) helper.assertTrue(point.isFinite(), "Invalid rope point " + point);
                    } finally {
                        physics.removeObject(rope);
                    }
                }).thenSucceed();
    }

    @GameTest(template = "room")
    public static void hoseDamperAgainstWorld(GameTestHelper helper) {
        var system = physics(helper);
        var container = SubLevelContainer.getContainer(helper.getLevel());
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 10, 2));
        var block = SableTestHelper.spawnSingleBlockSubLevel(container, origin, Blocks.STONE.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var anchor = new Vector3d(block.logicalPose().position());
            var joint = system.getPipeline().addConstraint(block, null, new FreeConstraintConfiguration(
                    block.getMassTracker().getCenterOfMass(), anchor, new Quaterniond()));
            helper.assertTrue(joint != null && joint.isValid(), "Cannot attach damper to world");
            for (var axis : ANGULAR) joint.setMotor(axis, 0, 0, 1.3, false, 0);
            for (var axis : LINEAR) joint.setMotor(axis, 0, 0, 0.25, false, 0);
            helper.startSequence().thenExecuteAfter(8, () -> {
                helper.assertTrue(joint.isValid() && !block.isRemoved(), "Damper lost its body");
                double fall = anchor.y - block.logicalPose().position().y;
                measure("dampedFall", fall);
                helper.assertTrue(fall > 0.2 && fall < 5, "Damper caused unexpected fall " + fall);
                joint.remove();
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void staffLift(GameTestHelper helper) {
        var system = physics(helper);
        var container = SubLevelContainer.getContainer(helper.getLevel());
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 8, 2));
        var block = SableTestHelper.spawnSingleBlockSubLevel(container, origin, Blocks.STONE.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            double start = block.logicalPose().position().y;
            var grip = system.getPipeline().addConstraint(null, block, new FreeConstraintConfiguration(
                    new Vector3d(), block.getMassTracker().getCenterOfMass(), new Quaterniond()));
            helper.assertTrue(grip != null && grip.isValid(), "Cannot grab block");
            grip.setMotor(LINEAR_Y, start + 1, 2650, 125, false, 0);
            helper.startSequence().thenExecuteAfter(10, () -> {
                helper.assertTrue(!block.isRemoved() && grip.isValid(), "Lost grip");
                double lift = block.logicalPose().position().y - start;
                measure("staffLift", lift);
                helper.assertTrue(Math.abs(lift - 1) < 0.05, "Staff lift " + lift);
                grip.remove();
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void suspensionOverStone(GameTestHelper helper) {
        var system = physics(helper);
        var container = SubLevelContainer.getContainer(helper.getLevel());
        var floor = new BlockPos(2, 2, 2);
        helper.setBlock(floor, Blocks.STONE);
        double surface = helper.absolutePos(floor).getY() + 1;
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 5, 2));
        var chassis = SableTestHelper.spawnSingleBlockSubLevel(container, origin, Blocks.IRON_BLOCK.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var body = system.getPhysicsHandle(chassis);
            double mass = chassis.getMassTracker().getMass();
            helper.startSequence().thenExecuteFor(40, () -> {
                helper.assertTrue(!chassis.isRemoved(), "Lost chassis");
                double height = chassis.logicalPose().position().y - surface;
                helper.assertTrue(height > 0.5 && height < 3, "Chassis escaped suspension " + height);
                double speed = body.getLinearVelocity(new Vector3d()).y;
                // Four symmetric spring mounts, sampled together once per game tick.
                double impulse = mass * Math.max(0, 80 * (1.5 - height) - 12 * speed) / (4 * 20);
                for (int x : new int[]{-1, 1}) {
                    for (int z : new int[]{-1, 1}) {
                        body.applyLinearAndAngularImpulse(new Vector3d(0, impulse, 0),
                                new Vector3d(-z * impulse, 0, x * impulse));
                    }
                }
            }).thenExecute(() -> {
                double height = chassis.logicalPose().position().y - surface;
                measure("rideHeight", height);
                helper.assertTrue(height > 1 && height < 1.5, "Unexpected suspension height " + height);
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void staffLockAndRelease(GameTestHelper helper) {
        var system = physics(helper);
        var container = SubLevelContainer.getContainer(helper.getLevel());
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 10, 2));
        var block = SableTestHelper.spawnSingleBlockSubLevel(container, origin, Blocks.STONE.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var anchor = new Vector3d(block.logicalPose().position());
            var lock = system.getPipeline().addConstraint(null, block, new FixedConstraintConfiguration(
                    anchor, block.getMassTracker().getCenterOfMass(), new Quaterniond()));
            helper.assertTrue(lock != null && lock.isValid(), "Cannot lock block");
            system.getPhysicsHandle(block).applyLinearImpulse(new Vector3d(0, block.getMassTracker().getMass(), 0));
            helper.startSequence().thenExecuteAfter(10, () -> {
                helper.assertTrue(lock.isValid() && !block.isRemoved(), "Lock disappeared");
                double drift = block.logicalPose().position().distance(anchor);
                measure("lockDrift", drift);
                helper.assertTrue(drift < 0.05, "Locked block drifted " + drift);
                lock.remove();
            }).thenExecuteAfter(8, () -> {
                double fall = anchor.y - block.logicalPose().position().y;
                measure("releasedFall", fall);
                helper.assertTrue(!block.isRemoved() && fall > 0.2,
                        "Block did not fall after release");
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void bogieRetainsPivot(GameTestHelper helper) {
        var system = physics(helper);
        var container = SubLevelContainer.getContainer(helper.getLevel());
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 10, 2));
        var car = SableTestHelper.spawnSingleBlockSubLevel(container, origin, Blocks.STONE.defaultBlockState());
        var wheel = SableTestHelper.spawnSingleBlockSubLevel(container,
                new Vector3d(origin).add(0, -2, 0), Blocks.GLASS.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var anchor = new Vector3d(car.logicalPose().position());
            var pivot = new Vector3d(car.getMassTracker().getCenterOfMass()).add(0, -2, 0);
            var support = system.getPipeline().addConstraint(null, car, new FixedConstraintConfiguration(
                    anchor, car.getMassTracker().getCenterOfMass(), new Quaterniond()));
            var joint = system.getPipeline().addConstraint(car, wheel, new GenericConstraintConfiguration(
                    pivot, wheel.getMassTracker().getCenterOfMass(), new Quaterniond(), new Quaterniond(),
                    Set.of(LINEAR_X, LINEAR_Y, LINEAR_Z)));
            helper.assertTrue(support != null && joint != null, "Cannot create bogie joints");
            joint.setContactsEnabled(false);
            for (var axis : ANGULAR) joint.setLimit(axis, 0, 0);
            var target = new Vector3d(anchor).add(0, -2, 0);
            double[] maximum = {0};
            helper.startSequence().thenIdle(8).thenExecuteFor(20, () -> {
                helper.assertTrue(joint.isValid() && support.isValid(), "Lost bogie joint");
                joint.setFrame1(pivot, new Quaterniond());
                joint.setFrame2(wheel.getMassTracker().getCenterOfMass(), new Quaterniond());
                double slip = wheel.logicalPose().position().distance(target);
                maximum[0] = Math.max(maximum[0], slip);
                helper.assertTrue(slip < 0.05, "Bogie pivot drifted " + slip + " blocks");
            }).thenExecute(() -> {
                measure("bogieSlip", maximum[0]);
                joint.remove();
                support.remove();
            }).thenSucceed();
        });
    }
}
