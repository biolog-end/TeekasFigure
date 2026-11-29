package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.entity.Entity;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.server.network.EntityTrackerEntry;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({EntityTrackerEntry.class})
public abstract class PlaybackTrackingMixin {
    @Shadow
    @Final
    private Entity field_14049;
    @Shadow
    @Final
    @Mutable
    private int field_14037;

    public PlaybackTrackingMixin() {
    }

    @Inject(
        method = {"<init>"},
        at = {@At("RETURN")}
    )
    private void tf$videoRate(CallbackInfo ci) {
        if (this.field_14049 instanceof MobEntity && Participant.owned(this.field_14049)) {
            this.field_14037 = 1;
        }
    }
}
