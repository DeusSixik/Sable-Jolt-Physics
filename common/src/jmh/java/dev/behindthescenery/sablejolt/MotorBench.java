package dev.behindthescenery.sablejolt;

import com.github.stephengold.joltjni.SixDofConstraint;
import com.github.stephengold.joltjni.SixDofConstraintSettings;
import com.github.stephengold.joltjni.enumerate.EConstraintSpace;
import dev.behindthescenery.sablejolt.constraint.SixDofMotors;
import org.joml.Quaterniond;
import org.joml.Vector3d;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;

import java.util.concurrent.TimeUnit;

/** Updates all six motor targets with and without a force limit. */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
@State(Scope.Benchmark)
public class MotorBench {
    private JoltPhysicsScene scene;
    private SixDofConstraint constraint;
    private final SixDofMotors motors = new SixDofMotors();

    @Setup(org.openjdk.jmh.annotations.Level.Trial)
    public void setup() {
        this.scene = BenchSupport.newScene();
        this.scene.createBox(10, 10.0, 0.5, 0.5, 0.5,
                new Vector3d(0.0, 64.0, 0.0), new Quaterniond());
        this.scene.createBox(11, 10.0, 0.5, 0.5, 0.5,
                new Vector3d(2.0, 64.0, 0.0), new Quaterniond());
        final JoltPhysicsScene.SableBody sbA = this.scene.body(10);
        final JoltPhysicsScene.SableBody sbB = this.scene.body(11);
        final var settings = new SixDofConstraintSettings();
        settings.setSpace(EConstraintSpace.LocalToBodyCom);
        this.constraint = (SixDofConstraint) this.scene.createConstraint(settings, sbA.joltId, sbB.joltId);
        this.scene.wakeUpObject(10);
        this.scene.wakeUpObject(11);
    }

    @Setup(org.openjdk.jmh.annotations.Level.Invocation)
    public void wake() {
        this.scene.wakeUpObject(10);
        this.scene.wakeUpObject(11);
    }

    @Benchmark
    public void motor() {
        for (int i = 0; i < 6; i++) {
            motors.set(constraint, i, i < 3 ? 0.5 : 0.1, 50, 5, true, 1000);
        }
    }

    @Benchmark
    public void motorFree() {
        for (int i = 0; i < 6; i++) {
            motors.set(constraint, i, i < 3 ? 0.5 : 0.1, 50, 5, false, 0);
        }
    }
}
