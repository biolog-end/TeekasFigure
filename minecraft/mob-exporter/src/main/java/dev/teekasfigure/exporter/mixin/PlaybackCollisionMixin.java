package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.entity.LivingEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin({LivingEntity.class})
public abstract class PlaybackCollisionMixin {
    public PlaybackCollisionMixin() {
    }

    @Inject(
        method = {"isPushable"},
        at = {@At("HEAD")},
        cancellable = true
    )
    private void tf$noPush(CallbackInfoReturnable<Boolean> ci) {
        if (Participant.owned((LivingEntity)(Object)this)) {
            ci.setReturnValue(false);
        }
    }
}
