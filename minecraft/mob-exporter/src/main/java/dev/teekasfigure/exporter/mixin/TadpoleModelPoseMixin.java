package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.CapturePoses;
import net.minecraft.client.model.ModelPart;
import net.minecraft.client.render.entity.model.TadpoleEntityModel;
import net.minecraft.entity.passive.TadpoleEntity;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({TadpoleEntityModel.class})
public abstract class TadpoleModelPoseMixin {
    @Shadow
    @Final
    private ModelPart field_37934;

    public TadpoleModelPoseMixin() {
    }

    @Inject(
        method = {"setAngles(Lnet/minecraft/entity/passive/TadpoleEntity;FFFFF)V"},
        at = {@At("TAIL")}
    )
    private void tf$fin(TadpoleEntity entity, float limb, float distance, float age, float yaw, float pitch, CallbackInfo ci) {
        this.field_37934.roll = CapturePoses.matches(entity, "tadpole_top_v2") ? 0.3F : 0.0F;
    }
}
