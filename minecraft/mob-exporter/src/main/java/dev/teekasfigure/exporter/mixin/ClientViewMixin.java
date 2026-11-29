package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.PlaybackWatchdog;
import dev.teekasfigure.exporter.VideoRecorder;
import dev.teekasfigure.exporter.ViewProfile;
import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({MinecraftClient.class})
public abstract class ClientViewMixin {
    public ClientViewMixin() {
    }

    @Inject(
        method = {"tick"},
        at = {@At("TAIL")}
    )
    private void tf$view(CallbackInfo ci) {
        MinecraftClient client = (MinecraftClient)(Object)this;
        PlaybackWatchdog.clientPulse(client.isPaused());
        ViewProfile.tick(client);
        VideoRecorder.tick(client);
    }

    @Inject(
        method = {"disconnect", "stop"},
        at = {@At("HEAD")}
    )
    private void tf$restore(CallbackInfo ci) {
        VideoRecorder.cancel();
        ViewProfile.restore();
    }
}