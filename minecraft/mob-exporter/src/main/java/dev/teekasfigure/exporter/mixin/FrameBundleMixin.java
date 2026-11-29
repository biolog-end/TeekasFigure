package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.FrameBundle;
import net.minecraft.network.PacketCallbacks;
import net.minecraft.network.packet.Packet;
import net.minecraft.server.network.ServerCommonNetworkHandler;
import org.jetbrains.annotations.Nullable;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ServerCommonNetworkHandler.class)
public abstract class FrameBundleMixin {
    @Inject(method = "send", at = @At("HEAD"), cancellable = true)
    private void tf$bundle(Packet<?> packet, @Nullable PacketCallbacks callbacks, CallbackInfo ci) {
        if (callbacks == null && FrameBundle.collect((ServerCommonNetworkHandler)(Object)this, packet)) {
            ci.cancel();
        }
    }
}
