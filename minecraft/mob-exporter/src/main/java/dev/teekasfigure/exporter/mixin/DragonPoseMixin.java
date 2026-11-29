package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin({EnderDragonEntity.class})
public abstract class DragonPoseMixin {
    public DragonPoseMixin() {
    }

    @Inject(
        method = {"getSegmentProperties"},
        at = {@At("HEAD")},
        cancellable = true
    )
    private void tf$segments(int segment, float delta, CallbackInfoReturnable<double[]> ci) {
        EnderDragonEntity e = (EnderDragonEntity)(Object)this;
        if (Participant.owned(e)) {
            ci.setReturnValue(new double[]{(double)(e.getYaw() - 180.0F), 0.0, 0.0});
        }
    }
}
