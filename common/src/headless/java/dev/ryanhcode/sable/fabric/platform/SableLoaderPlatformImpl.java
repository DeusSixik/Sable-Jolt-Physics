package dev.ryanhcode.sable.fabric.platform;

import dev.ryanhcode.sable.platform.SableLoaderPlatform;

import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * Supplies a game directory for native extraction in JMH and physics parity
 * tests. This shadows the Fabric implementation and must stay off game classpaths.
 */
public class SableLoaderPlatformImpl implements SableLoaderPlatform {
    public SableLoaderPlatformImpl() {
    }

    @Override
    public String getModVersion(final String modId) {
        return "0.0.0-bench";
    }

    @Override
    public Path getGameDirectory() {
        final String override = System.getProperty("bench.gamedir");
        if (override != null) {
            return Paths.get(override);
        }
        return Paths.get(System.getProperty("java.io.tmpdir"), "sable-jmh");
    }
}
