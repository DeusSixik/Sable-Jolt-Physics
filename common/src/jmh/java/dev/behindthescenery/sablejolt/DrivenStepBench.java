package dev.behindthescenery.sablejolt;

import org.joml.Quaterniond;
import org.joml.Vector3d;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

/** Cost of a 25 ms substep with externally driven bodies, including impulse submission. */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(2)
@State(Scope.Benchmark)
public class DrivenStepBench {
    @Param({"1", "64"})
    public int bodies;
    private JoltPhysicsScene scene;
    private int phase;

    @Setup
    public void setup() {
        BenchSupport.boot();
        scene = new JoltPhysicsScene(0, 0, 0, 0.09);
        scene.configSolverIterations(18, 2);
        if (!scene.isRapierCompatible()) throw new IllegalStateException("Enable rapier_compatible_physics");
        for (int i = 0; i < bodies; i++) {
            scene.createBox(i, 40, 0.5, 0.5, 0.5, new Vector3d(i * 3, 64, 0), new Quaterniond());
        }
    }

    @Benchmark
    public void step() {
        // A full cycle returns to the initial velocity and position.
        double impulse = switch (phase++ & 3) {
            case 0, 3 -> 10;
            default -> -10;
        };
        for (int i = 0; i < bodies; i++) {
            scene.applyForceAndTorque(i, 0, impulse, 0, 0, 0, 0, true);
        }
        scene.step(0.025);
    }

    @TearDown
    public void dispose() {
        scene.dispose();
    }
}
