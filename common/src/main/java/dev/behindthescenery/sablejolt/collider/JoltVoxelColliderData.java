package dev.behindthescenery.sablejolt.collider;

import com.github.stephengold.joltjni.readonly.ConstShape;
import dev.behindthescenery.sablejolt.JoltPhysicsScene;
import dev.ryanhcode.sable.api.physics.callback.BlockSubLevelCollisionCallback;
import dev.ryanhcode.sable.api.physics.collider.VoxelColliderData;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.minecraft.world.level.block.state.BlockState;
import org.jetbrains.annotations.ApiStatus;
import org.jetbrains.annotations.Nullable;
import org.joml.Vector3d;
import org.joml.Vector3dc;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * The physics data of a single block state, kept entirely on the Java side.
 * Collision box shapes are built lazily and shared between all bodies.
 */
@ApiStatus.Internal
public final class JoltVoxelColliderData implements VoxelColliderData {

    /**
     * The boxes of this collider, formatted [minX, minY, minZ, maxX, maxY, maxZ] within 0-1 block space.
     */
    public final ObjectArrayList<VoxelBox> boxes = new ObjectArrayList<>(4);
    public final boolean isFluid;
    public final float frictionMultiplier;
    public final float volume;
    public final float restitution;
    @Nullable
    public final BlockSubLevelCollisionCallback contactEvents;

    /**
     * The block state this data was built for; used to (re)build boxes lazily.
     */
    @Nullable
    public final BlockState sourceState;

    /**
     * Zero-based registry handle assigned at {@link Registry#create} time.
     * Stored on the entry so per-voxel uploads read a plain field instead of
     * a synchronized linear {@code indexOf} scan (4096x per chunk section).
     */
    public final int colliderHandle;

    /**
     * Lazily built shared shapes, one per box index, reused by every body.
     * Elements are published with volatile semantics: section rebuilds read
     * them from worker threads without taking the lock.
     */
    private volatile AtomicReferenceArray<ConstShape> shapes;

    JoltVoxelColliderData(final double frictionMultiplier, final double volume, final double restitution,
                          final boolean isFluid, @Nullable final BlockSubLevelCollisionCallback contactEvents,
                          @Nullable final BlockState sourceState, final int colliderHandle) {
        this.frictionMultiplier = (float) frictionMultiplier;
        this.volume = (float) volume;
        this.restitution = (float) restitution;
        this.isFluid = isFluid;
        this.contactEvents = contactEvents;
        this.sourceState = sourceState;
        this.colliderHandle = colliderHandle;
    }

    /**
     * Builds the shared shapes of every known entry. Used after bulk edits.
     */
    public static Vector3d boxCenter(final float[] box, final Vector3d dest) {
        return dest.set((box[0] + box[3]) * 0.5, (box[1] + box[4]) * 0.5, (box[2] + box[5]) * 0.5);
    }

    /**
     * Builds the shared shapes of every known entry. Used after bulk edits.
     */
    public static Vector3d boxCenter(final float minX, final float minY, final float minZ,
                                     final float maxX, final float maxY, final float maxZ,
                                     final Vector3d dest) {
        return dest.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
    }

    public static Vector3d boxHalfExtent(final float[] box, final Vector3d dest) {
        return dest.set((box[3] - box[0]) * 0.5, (box[4] - box[1]) * 0.5, (box[5] - box[2]) * 0.5);
    }

    public static Vector3d boxHalfExtent(final float minX, final float minY, final float minZ,
                                         final float maxX, final float maxY, final float maxZ,
                                         final Vector3d dest) {
        return dest.set((maxX - minX) * 0.5, (maxY - minY) * 0.5, (maxZ - minZ) * 0.5);
    }

    public boolean needsSpecialContacts() {
        return this.contactEvents != null || this.frictionMultiplier != 1.0f || this.restitution != 0.0f;
    }

    public boolean hasBoxes() {
        return !this.boxes.isEmpty();
    }

    /**
     * Ensures the collision boxes have been computed. The box computation can run
     * before the block actually exists at its plot/world position, producing an
     * empty (but registered) entry; it is retried on demand here.
     */
    public synchronized void ensureBoxes(@Nullable final JoltVoxelColliderBakery owner) {
        if (this.isFluid || !this.boxes.isEmpty() || this.sourceState == null || owner == null) {
            return;
        }
        owner.buildBoxesInto(this, this.sourceState);
    }

    /**
     * Returns (building if necessary) the shared box shape for the given box index.
     */
    public ConstShape shape(final int boxIndex) {
        final AtomicReferenceArray<ConstShape> current = this.shapes;
        if (current != null && boxIndex < current.length()) {
            final ConstShape shape = current.get(boxIndex);
            if (shape != null) {
                return shape;
            }
        }
        synchronized (this) {
            AtomicReferenceArray<ConstShape> arr = this.shapes;
            if (arr == null || arr.length() <= boxIndex) {
                // Boxes can be added after the first lookup (lazy box build).
                final AtomicReferenceArray<ConstShape> grown =
                        new AtomicReferenceArray<>(Math.max(Math.max(this.boxes.size(), boxIndex + 1), 1));
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        grown.set(i, arr.get(i));
                    }
                }
                arr = grown;
                this.shapes = arr;
            }
            ConstShape shape = arr.get(boxIndex);
            if (shape == null) {
                final VoxelBox b = this.boxes.get(boxIndex);
                final float hx = (b.maxX - b.minX) * 0.5f;
                final float hy = (b.maxY - b.minY) * 0.5f;
                final float hz = (b.maxZ - b.minZ) * 0.5f;
                shape = JoltPhysicsScene.newBoxShape(hx, hy, hz, 0.025f);
                arr.set(boxIndex, shape);
            }
            return shape;
        }
    }

    @Override
    public void addBox(final Vector3dc min, final Vector3dc max) {
        this.addBox((float) min.x(), (float) min.y(), (float) min.z(),
                (float) max.x(), (float) max.y(), (float) max.z());
    }

    public void addBox(final double minX, final double minY, final double minZ,
                       final double maxX, final double maxY, final double maxZ) {
        this.addBox((float) minX, (float) minY, (float) minZ, (float) maxX, (float) maxY, (float) maxZ);
    }

    public synchronized void addBox(final float minX, final float minY, final float minZ,
                                    final float maxX, final float maxY, final float maxZ) {
        // Degenerate boxes (zero extent on an axis) carry no collision.
        if (!(maxX > minX && maxY > minY && maxZ > minZ)) {
            return;
        }
        this.boxes.add(new VoxelBox(
                minX, minY, minZ, maxX, maxY, maxZ
        ));
        this.shapes = null;
    }

    @Override
    public synchronized void clearBoxes() {
        this.boxes.clear();
        this.shapes = null;
    }

    /**
     * Global registry of voxel collider entries, mirroring the native {@code VoxelColliderMap}.
     */
    @ApiStatus.Internal
    public static final class Registry {
        private final List<JoltVoxelColliderData> entries = new ArrayList<>();

        /**
         * Lock-free read snapshot: {@link #get} is called per block in rebuilds,
         * per child in buoyancy and per contact in the listener (hot paths, often
         * from worker threads), while {@link #create}/{@link #clear} run rarely on
         * the server thread. Publishing an immutable array snapshot keeps reads
         * allocation-free and synchronization-free with safe publication.
         */
        private volatile JoltVoxelColliderData[] snapshot = new JoltVoxelColliderData[0];

        public synchronized JoltVoxelColliderData create(final double frictionMultiplier, final double volume,
                                                         final double restitution, final boolean isFluid,
                                                         @Nullable final BlockSubLevelCollisionCallback contactEvents,
                                                         @Nullable final BlockState sourceState) {
            final JoltVoxelColliderData data = new JoltVoxelColliderData(frictionMultiplier, volume, restitution, isFluid, contactEvents, sourceState, this.entries.size());
            this.entries.add(data);
            this.snapshot = this.entries.toArray(new JoltVoxelColliderData[0]);
            return data;
        }

        public JoltVoxelColliderData get(final int handle) {
            final JoltVoxelColliderData[] arr = this.snapshot;
            if (handle < 0 || handle >= arr.length) {
                return null;
            }
            return arr[handle];
        }

        public synchronized int indexOf(final JoltVoxelColliderData data) {
            return this.entries.indexOf(data);
        }

        public synchronized void clear() {
            this.entries.clear();
            this.snapshot = new JoltVoxelColliderData[0];
        }
    }

    public static class VoxelBox {
        public float minX, minY, minZ, maxX, maxY, maxZ;

        public VoxelBox(float minX, float minY, float minZ, float maxX, float maxY, float maxZ) {
            this.minX = minX;
            this.minY = minY;
            this.minZ = minZ;
            this.maxX = maxX;
            this.maxY = maxY;
            this.maxZ = maxZ;
        }

        public final boolean fullCube() {
            return minX == 0 && minY == 0 && minZ == 0 && maxX == 1 && maxY == 1 && maxZ == 1;
        }
    }
}
