package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.CapturePoses;
import net.minecraft.client.model.ModelPart;
import net.minecraft.client.render.entity.model.BatEntityModel;
import net.minecraft.entity.passive.BatEntity;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({BatEntityModel.class})
public abstract class BatModelPoseMixin {
    @Shadow
    @Final
    private ModelPart field_3321;
    @Shadow
    @Final
    private ModelPart field_3323;
    @Shadow
    @Final
    private ModelPart field_3322;
    @Shadow
    @Final
    private ModelPart field_3320;
    @Shadow
    @Final
    private ModelPart field_3319;
    @Shadow
    @Final
    private ModelPart field_3324;

    public BatModelPoseMixin() {
    }

    @Inject(
        method = {"setAngles(Lnet/minecraft/entity/passive/BatEntity;FFFFF)V"},
        at = {@At("TAIL")}
    )
    private void tf$horizontalFlight(BatEntity bat, float limb, float distance, float age, float yaw, float pitch, CallbackInfo ci) {
        if (CapturePoses.matches(bat, "bat_top_v2")) {
            this.field_3321.resetTransform();
            this.field_3323.traverse().forEach(ModelPart::resetTransform);
            this.field_3321.pitch = (float) (Math.PI / 2);
            this.field_3323.pitch = (float) (Math.PI / 2);
            this.field_3322.yaw = this.field_3320.yaw = this.field_3319.yaw = this.field_3324.yaw = 0.0F;
        }
    }
}
