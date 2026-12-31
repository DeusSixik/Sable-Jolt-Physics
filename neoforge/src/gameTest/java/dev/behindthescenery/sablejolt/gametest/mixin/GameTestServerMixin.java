package dev.behindthescenery.sablejolt.gametest.mixin;

import net.minecraft.gametest.framework.GameTestServer;
import net.minecraft.util.RandomSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

@Mixin(GameTestServer.class)
abstract class GameTestServerMixin {
    // Vanilla randomizes the grid up to 15 million blocks away from spawn.
    // Use the same coordinates on both servers to keep sub-block precision.
    @Redirect(method = "startTests", require = 2, at = @At(value = "INVOKE",
            target = "Lnet/minecraft/util/RandomSource;nextIntBetweenInclusive(II)I"))
    private int fixedTestOrigin(RandomSource random, int min, int max) {
        return 128;
    }
}
