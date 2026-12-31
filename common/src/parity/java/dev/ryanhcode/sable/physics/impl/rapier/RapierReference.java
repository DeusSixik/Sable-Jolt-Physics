package dev.ryanhcode.sable.physics.impl.rapier;

import dev.ryanhcode.sable.api.physics.mass.MassData;
import org.joml.Quaterniond;
import org.joml.Vector3d;

/** Access to Sable's package-private JNI methods without a Minecraft server. */
public final class RapierReference implements AutoCloseable {
    public final long handle;

    public RapierReference(final double gravityY, final double drag, final int iterations, final int pgs) {
        this.handle = Rapier3D.initialize(0, gravityY, 0, drag);
        Rapier3D.configFrequencyAndDamping(40, 5);
        Rapier3D.configSolverIterations(iterations, pgs, 2);
        Rapier3D.configMinIslandSize(128);
    }

    public void beginTick() {
        Rapier3D.tick(this.handle, 0.05);
    }

    public void step(final double dt) {
        Rapier3D.step(this.handle, dt);
    }

    public void addSubLevel(int id, Vector3d position, Quaterniond rotation, MassData mass, int[] section) {
        Rapier3D.createSubLevel(handle, id, new double[]{position.x, position.y, position.z,
                rotation.x, rotation.y, rotation.z, rotation.w});
        var center = mass.getCenterOfMass();
        Rapier3D.setCenterOfMass(handle, id, center.x(), center.y(), center.z());
        Rapier3D.setMassPropertiesFrom(handle, id, mass);
        Rapier3D.setLocalBounds(handle, id, 0, 0, 0, 1, 1, 1);
        Rapier3D.addChunk(handle, 0, 0, 0, section, false, id);
    }

    public void impulse(final int id, final Vector3d linear, final Vector3d angular) {
        Rapier3D.applyForceAndTorque(this.handle, id, linear.x, linear.y, linear.z,
                angular.x, angular.y, angular.z, true);
    }

    public Vector3d velocity(final int id) {
        final double[] v = new double[3];
        Rapier3D.getLinearVelocity(this.handle, id, v);
        return new Vector3d(v);
    }

    public Vector3d angularVelocity(final int id) {
        final double[] v = new double[3];
        Rapier3D.getAngularVelocity(this.handle, id, v);
        return new Vector3d(v);
    }

    @Override
    public void close() {
        Rapier3D.dispose(this.handle);
    }
}
