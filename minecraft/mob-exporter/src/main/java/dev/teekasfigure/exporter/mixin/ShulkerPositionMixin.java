package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.entity.data.TrackedData;
import net.minecraft.entity.mob.ShulkerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({ShulkerEntity.class})
public abstract class ShulkerPositionMixin {
    public ShulkerPositionMixin() {
    }

    @Redirect(
        method = {"setPosition"},
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/entity/mob/ShulkerEntity;hasVehicle()Z"
        )
    )
    private boolean teekasfigure$useExactPosition(ShulkerEntity shulker) {
        return Participant.owned(shulker) || shulker.hasVehicle();
    }

    // The client zeroes a shulker's body yaw on spawn; the name marking a playback
    // mob arrives right after, so its rotation is restored then.
    @Inject(
        method = {"onTrackedDataSet"},
        at = {@At("TAIL")}
    )
    private void teekasfigure$keepRotation(TrackedData<?> data, CallbackInfo ci) {
        ShulkerEntity shulker = (ShulkerEntity)(Object)this;
        if (Participant.owned(shulker)) {
            shulker.bodyYaw = shulker.getYaw();
            shulker.prevBodyYaw = shulker.getYaw();
        }
    }
}
