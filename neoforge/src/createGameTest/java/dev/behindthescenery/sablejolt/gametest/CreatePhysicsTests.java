package dev.behindthescenery.sablejolt.gametest;

import com.lycoris.loconautics.content.hose.HoseType;
import com.lycoris.loconautics.content.hose.rope.HoseRope;
import com.lycoris.loconautics.content.hose.rope.HoseRopeManager;
import com.lycoris.loconautics.trainphysics.glue.RailGlue;
import com.lycoris.loconautics.trainphysics.state.SableTrainRegistry;
import com.lycoris.loconautics.trainphysics.wheels.GhostWheelBodies;
import com.mojang.authlib.GameProfile;
import com.simibubi.create.content.trains.bogey.AbstractBogeyBlock;
import com.simibubi.create.content.trains.graph.TrackGraphHelper;
import com.simibubi.create.content.trains.track.TrackBlock;
import com.simibubi.create.content.trains.track.TrackShape;
import com.simibubi.create.foundation.blockEntity.SmartBlockEntity;
import dev.ryanhcode.offroad.content.blocks.wheel_mount.WheelMountBlockEntity;
import dev.ryanhcode.sable.Sable;
import dev.ryanhcode.sable.api.sublevel.SubLevelContainer;
import dev.ryanhcode.sable.neoforge.gametest.SableTestHelper;
import dev.ryanhcode.sable.sublevel.ServerSubLevel;
import dev.simulated_team.simulated.content.blocks.rope.RopeStrandHolderBehavior;
import dev.simulated_team.simulated.content.physics_staff.PhysicsStaffServerHandler;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.gametest.framework.GameTest;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.phys.Vec3;
import net.neoforged.fml.ModList;
import net.neoforged.neoforge.common.util.FakePlayer;
import net.neoforged.neoforge.gametest.GameTestHolder;
import net.neoforged.neoforge.gametest.PrefixGameTestTemplate;
import org.joml.Quaterniond;
import org.joml.Vector3d;

import java.util.ArrayList;
import java.util.UUID;

import static dev.behindthescenery.sablejolt.gametest.PhysicsGameTests.measure;
import static dev.behindthescenery.sablejolt.gametest.PhysicsGameTests.physics;

@GameTestHolder("sable_jolt_tests")
@PrefixGameTestTemplate(false)
public final class CreatePhysicsTests {
    private static BlockState block(String name) {
        return BuiltInRegistries.BLOCK.getOptional(ResourceLocation.parse(name)).orElseThrow().defaultBlockState();
    }

    @GameTest(template = "room", timeoutTicks = 240)
    public static void simulatedStaff(GameTestHelper helper) {
        var system = physics(helper);
        helper.assertTrue(ModList.get().isLoaded("aeronautics"), "Aeronautics bundle not loaded");
        var level = helper.getLevel();
        var staff = PhysicsStaffServerHandler.get(level);
        var body = SableTestHelper.spawnSingleBlockSubLevel(SubLevelContainer.getContainer(level),
                SableTestHelper.absolutePosition(helper, new Vector3d(2, 10, 2)), Blocks.STONE.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var anchor = new Vector3d(body.logicalPose().position());
            staff.toggleLock(body.getUniqueId());
            helper.assertTrue(staff.isLocked(body), "Simulated failed to lock body");
            system.getPhysicsHandle(body).applyLinearImpulse(new Vector3d(0, body.getMassTracker().getMass(), 0));
            // Let both engines put the locked body to sleep before releasing it.
            helper.startSequence().thenExecuteAfter(200, () -> {
                double drift = body.logicalPose().position().distance(anchor);
                measure("simLock", drift);
                helper.assertTrue(staff.isLocked(body) && drift < 0.05, "Simulated lost lock, drift " + drift);
                staff.toggleLock(body.getUniqueId());
                helper.assertTrue(!staff.isLocked(body), "Simulated failed to unlock body");
            }).thenExecuteAfter(8, () -> {
                double fall = anchor.y - body.logicalPose().position().y;
                measure("simReleasedFall", fall);
                helper.assertTrue(!body.isRemoved() && fall > 0.2, "Fall after unlocking " + fall);
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void simulatedDrag(GameTestHelper helper) {
        physics(helper);
        var level = helper.getLevel();
        var staff = PhysicsStaffServerHandler.get(level);
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2, 8, 2));
        var body = SableTestHelper.spawnSingleBlockSubLevel(SubLevelContainer.getContainer(level),
                origin, Blocks.STONE.defaultBlockState());
        var player = new FakePlayer(level, new GameProfile(UUID.randomUUID(), "StaffTest"));
        var item = BuiltInRegistries.ITEM.getOptional(ResourceLocation.parse("simulated:creative_physics_staff")).orElseThrow();
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(item));
        player.setNoGravity(true);
        player.moveTo(origin.x, origin.y - player.getEyeHeight(), origin.z - 2);
        level.addNewPlayer(player);
        helper.runAfterDelay(3, () -> {
            var grip = new Vector3d(body.getMassTracker().getCenterOfMass()).add(0.4, 0, 0);
            var goal = new Vector3d(origin).add(1, 0.5, 0);
            var offset = new Vector3d(goal).sub(player.getX(), player.getEyeY(), player.getZ());
            var rotation = new Quaterniond().rotationY(Math.PI / 4);
            double[] previous = {body.logicalPose().transformPosition(grip, new Vector3d()).distance(goal)};
            double[] backtrack = {0};
            staff.drag(player.getUUID(), body.getUniqueId(), offset, grip, rotation);
            helper.startSequence().thenExecuteFor(20, () -> {
                var position = body.logicalPose().transformPosition(grip, new Vector3d());
                double distance = position.distance(goal);
                helper.assertTrue(!body.isRemoved() && distance < 2, "Lost grip " + position);
                backtrack[0] += Math.max(0, distance - previous[0]);
                previous[0] = distance;
            }).thenExecute(() -> {
                double error = body.logicalPose().transformPosition(grip, new Vector3d()).distance(goal);
                double angle = new Quaterniond(body.logicalPose().orientation()).difference(rotation).angle();
                staff.stopDragging(player.getUUID());
                level.removePlayerImmediately(player, Entity.RemovalReason.DISCARDED);
                measure("dragError", error);
                measure("dragBacktrack", backtrack[0]);
                helper.assertTrue(backtrack[0] < 0.05, "Grip moved away from the target by " + backtrack[0]);
                helper.assertTrue(error < 0.05 && Math.min(angle, 2 * Math.PI - angle) < Math.toRadians(2),
                        "Drag error " + error + ", rotation error " + angle);
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void simulatedConnectors(GameTestHelper helper) {
        physics(helper);
        var top = new BlockPos(2, 10, 2);
        var bottom = new BlockPos(2, 4, 2);
        var state = block("simulated:rope_connector");
        helper.setBlock(top.above(), Blocks.STONE);
        helper.setBlock(bottom.below(), Blocks.STONE);
        helper.setBlock(top, state.setValue(BlockStateProperties.FACING, Direction.DOWN));
        helper.setBlock(bottom, state.setValue(BlockStateProperties.FACING, Direction.UP));
        helper.runAfterDelay(3, () -> {
            var first = helper.<SmartBlockEntity>getBlockEntity(top).getBehaviour(RopeStrandHolderBehavior.TYPE);
            var last = helper.<SmartBlockEntity>getBlockEntity(bottom).getBehaviour(RopeStrandHolderBehavior.TYPE);
            helper.assertTrue(first.createRope(last, false), "Connector rejected rope");
            var strand = first.getOwnedStrand();
            helper.startSequence().thenIdle(5).thenExecuteFor(25, () -> {
                helper.assertTrue(strand.isActive() && last.isAttached(), "Rope disconnected");
                strand.updatePose();
                for (var point : strand.getPoints()) helper.assertTrue(point.isFinite(), "Non-finite rope position");
            }).thenExecute(() -> {
                double span = strand.getPoints().getFirst().distance(strand.getPoints().getLast());
                measure("simRope", span);
                helper.assertTrue(Math.abs(span - first.getAttachmentPoint().distanceTo(last.getAttachmentPoint())) < 0.05,
                        "Connector span " + span);
                first.destroyRope(null, first.getAttachmentPoint(), false);
            }).thenSucceed();
        });
    }

    @GameTest(template = "room")
    public static void loconauticsHose(GameTestHelper helper) {
        var system = physics(helper);
        var level = helper.getLevel();
        var body = SableTestHelper.spawnSingleBlockSubLevel(SubLevelContainer.getContainer(level),
                SableTestHelper.absolutePosition(helper, new Vector3d(2.5, 6, 2.5)), Blocks.GLASS.defaultBlockState());
        helper.runAfterDelay(3, () -> {
            var start = new Vector3d(body.logicalPose().position());
            var endPos = helper.absolutePos(new BlockPos(2, 10, 2));
            var center = endPos.getCenter();
            var end = new Vector3d(center.x, center.y, center.z);
            var rope = HoseRope.build(UUID.randomUUID(), HoseType.DEFAULT, body.getUniqueId(),
                    body.getPlot().getCenterBlock(), start, null, endPos, end, start.distance(end));
            var manager = HoseRopeManager.get(level);
            manager.add(rope);
            system.addObject(rope);
            helper.startSequence().thenIdle(5).thenExecuteFor(30, () -> {
                helper.assertTrue(rope.isActive() && rope.hasJoint() && !body.isRemoved(), "Hose lost its joint");
                rope.updatePose();
                var points = rope.getPoints();
                double startSlip = points.getFirst().distance(body.logicalPose().position());
                double endSlip = points.getLast().distance(end);
                // Rapier's soft joint can move inside the block on first contact.
                helper.assertTrue(startSlip < 0.125 && endSlip < 0.05, "Hose anchor slip " + startSlip + ", " + endSlip);
                helper.assertTrue(!rope.tickSnap(), "Loconautics snapped the hose");
                double stretch = rope.getStretchRatio();
                helper.assertTrue(stretch > 0.7 && stretch < 1.25, "Hose stretch " + stretch);
            }).thenExecute(() -> {
                measure("hose", body.logicalPose().position().distance(end));
                rope.updatePose();
                measure("hoseSlip", Math.max(rope.getPoints().getFirst().distance(body.logicalPose().position()),
                        rope.getPoints().getLast().distance(end)));
                manager.remove(system, rope.getUUID());
            }).thenSucceed();
        });
    }

    @GameTest(template = "room", timeoutTicks = 150)
    public static void loconauticsBogie(GameTestHelper helper) {
        physics(helper);
        var level = helper.getLevel();
        var container = SubLevelContainer.getContainer(level);
        var track = block("create:track").setValue(TrackBlock.SHAPE, TrackShape.ZO);
        var middle = new BlockPos(2, 3, 2);
        helper.setBlock(middle.offset(2, -1, 0), Blocks.STONE);
        for (int z = -2; z <= 2; z++) {
            helper.setBlock(middle.offset(0, -1, z), Blocks.STONE);
            helper.setBlock(middle.offset(0, 0, z), track);
        }
        helper.runAfterDelay(10, () -> {
            var location = TrackGraphHelper.getGraphLocationAt(level, helper.absolutePos(middle),
                    Direction.AxisDirection.POSITIVE, new Vec3(0, 0, 1));
            helper.assertTrue(location != null, "Create did not build a track graph");
            var bogie = block("create:small_bogey").setValue(AbstractBogeyBlock.AXIS, Direction.Axis.Z);
            var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2.5, 4.5, 2.5));
            var car = SableTestHelper.spawnSingleBlockSubLevel(container, origin, bogie);
            // Loconautics discovers the new Sable body and owns the guide,
            // the wheel assembly and the per-substep retargeting.
            helper.runAfterDelay(20, () -> {
                var train = SableTrainRegistry.bySubLevel(car.getUniqueId());
                helper.assertTrue(train != null && !train.isDerailed(), "Loconautics did not seat the bogie");
                var plates = GhostWheelBodies.wheelBodiesOf(car.getUniqueId());
                helper.assertTrue(plates.size() == 1, "Missing wheel plate " + GhostWheelBodies.rigState(train, BlockPos.ZERO));
                var plate = (ServerSubLevel) container.getSubLevel(plates.getFirst());
                var player = helper.makeMockPlayer(GameType.SURVIVAL);
                var wheelCenter = plate.getPlot().getCenterBlock().getCenter();
                var wheelPivot = new Vector3d(wheelCenter.x, wheelCenter.y, wheelCenter.z);
                var carCenter = car.getPlot().getCenterBlock().getCenter();
                var carPivot = new Vector3d(carCenter.x, carCenter.y, carCenter.z);
                double[] peak = {0};
                Runnable checkPivot = () -> {
                    helper.assertTrue(!train.isDerailed() && !plate.isRemoved()
                            && GhostWheelBodies.isRailedPlate(plate.getUniqueId()), "Lost railed wheel plate");
                    var held = plate.logicalPose().transformPosition(wheelPivot, new Vector3d());
                    var expected = car.logicalPose().transformPosition(carPivot, new Vector3d());
                    peak[0] = Math.max(peak[0], held.distance(expected));
                    helper.assertTrue(peak[0] < 0.05, "Wheel pivot slip " + peak[0]);
                };
                var rest = plate.logicalPose().transformPosition(wheelPivot, new Vector3d());
                player.setPos(rest.x + 1, rest.y + 0.25, rest.z);
                Runnable stand = () -> {
                    checkPivot.run();
                    player.move(MoverType.SELF, new Vec3(0, -0.1, 0));
                };
                Runnable checkStanding = () -> {
                    var tracked = Sable.HELPER.getTrackingSubLevel(player);
                    helper.assertTrue(player.onGround() && tracked == plate,
                            "Player not standing on wheel plate, player " + player.position() + ", plate "
                                    + plate.logicalPose().position() + ", on ground " + player.onGround());
                };
                helper.startSequence().thenExecuteFor(12, stand).thenExecute(() -> {
                    checkStanding.run();
                    measure("standingHeight", player.getY() - rest.y);
                }).thenExecuteFor(6, () -> {
                    checkPivot.run();
                    player.move(MoverType.SELF, new Vec3(0.2, -0.12, 0));
                }).thenExecuteFor(5, stand).thenExecute(() -> {
                    helper.assertTrue(Sable.HELPER.getTrackingSubLevel(player) != plate && player.getY() < rest.y - 0.6,
                            "Player did not leave plate " + player.position() + " pivot " + rest);
                    player.move(MoverType.SELF, new Vec3(0, 1, 0));
                    player.move(MoverType.SELF, new Vec3(-1.2, 0, 0));
                }).thenExecuteFor(14, stand).thenExecute(() -> {
                    checkStanding.run();
                    measure("plateDrift", peak[0]);
                    GhostWheelBodies.releaseAll(train);
                    RailGlue.releaseConstraint(car.getUniqueId());
                }).thenSucceed();
            });
        });
    }

    @GameTest(template = "room", timeoutTicks = 150)
    public static void offroadSuspension(GameTestHelper helper) {
        var system = physics(helper);
        var floor = new BlockPos(2, 2, 2);
        for (var pos : BlockPos.betweenClosed(floor.offset(-2, 0, -2), floor.offset(2, 0, 2))) {
            helper.setBlock(pos, Blocks.STONE);
        }
        var mounts = new ArrayList<WheelMountBlockEntity>();
        var mount = block("offroad:wheel_mount");
        var tire = BuiltInRegistries.ITEM.getOptional(ResourceLocation.parse("offroad:tire")).orElseThrow();
        var origin = SableTestHelper.absolutePosition(helper, new Vector3d(2.5, 4.5, 2.5));
        var car = SableTestHelper.spawnSubLevel(SubLevelContainer.getContainer(helper.getLevel()), origin, plot -> {
            for (int z = -1; z <= 1; z++) plot.setBlock(new BlockPos(0, 0, z), Blocks.IRON_BLOCK.defaultBlockState(), 3);
            for (var direction : new Direction[]{Direction.WEST, Direction.EAST}) {
                for (int z : new int[]{-1, 1}) {
                    var pos = new BlockPos(direction.getStepX(), 0, z);
                    plot.setBlock(pos, mount.setValue(BlockStateProperties.HORIZONTAL_FACING, direction), 3);
                    var entity = (WheelMountBlockEntity) plot.getBlockEntity(pos);
                    entity.getInventory().setItem(0, new ItemStack(tire));
                    mounts.add(entity);
                }
            }
        });
        double ground = helper.absolutePos(floor).getY() + 1;
        double[] settled = {0};
        double[] compression = {0};
        Runnable checkWheels = () -> {
            double height = car.logicalPose().position().y - ground;
            helper.assertTrue(!car.isRemoved() && height > 0.4 && height < 3, "Offroad chassis height " + height);
            for (var entity : mounts) {
                helper.assertTrue(!entity.isRemoved() && entity.getHeldItem().is(tire), "Lost wheel or tire");
            }
        };
        helper.startSequence().thenIdle(5).thenExecuteFor(40, checkWheels).thenExecute(() -> {
            settled[0] = car.logicalPose().position().y;
            system.getPhysicsHandle(car).applyLinearImpulse(new Vector3d(0, -2 * car.getMassTracker().getMass(), 0));
        }).thenExecuteFor(40, () -> {
            checkWheels.run();
            compression[0] = Math.max(compression[0], settled[0] - car.logicalPose().position().y);
        }).thenExecute(() -> {
            double height = car.logicalPose().position().y - ground;
            measure("offroadCompression", compression[0]);
            helper.assertTrue(compression[0] > 0.01 && Math.abs(car.logicalPose().position().y - settled[0]) < 0.05,
                    "Wheel suspension did not recover after compression " + compression[0]);
            measure("offroadHeight", height);
            helper.assertTrue(height > 0.8, "Chassis bottomed out " + height);
            for (var entity : mounts) {
                double extension = entity.getLerpedExtension(1);
                helper.assertTrue(extension > 0.65 && extension < 2, "Mount did not find floor " + extension);
            }
        }).thenSucceed();
    }
}
