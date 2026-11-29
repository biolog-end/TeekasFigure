package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.CapturePoses;
import net.minecraft.client.model.ModelPart;
import net.minecraft.client.render.entity.model.AxolotlEntityModel;
import net.minecraft.entity.passive.AxolotlEntity;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({AxolotlEntityModel.class})
public abstract class AxolotlModelPoseMixin {
    @Shadow
    @Final
    private ModelPart field_28378;
    @Shadow
    @Final
    private ModelPart field_28373;
    @Shadow
    @Final
    private ModelPart field_28374;
    @Shadow
    @Final
    private ModelPart field_28375;
    @Shadow
    @Final
    private ModelPart field_28376;
    @Shadow
    @Final
    private ModelPart field_28377;
    @Shadow
    @Final
    private ModelPart field_28380;
    @Shadow
    @Final
    private ModelPart field_28381;
    @Shadow
    @Final
    private ModelPart field_28382;

    public AxolotlModelPoseMixin() {
    }

    @Inject(
        method = {"setAngles(Lnet/minecraft/entity/passive/AxolotlEntity;FFFFF)V"},
        at = {@At("HEAD")},
        cancellable = true
    )
    private void tf$spreadLegs(AxolotlEntity entity, float limb, float distance, float age, float yaw, float pitch, CallbackInfo ci) {
        if (CapturePoses.matches(entity, "axolotl_top_v2")) {
            this.field_28378.traverse().forEach(ModelPart::resetTransform);
            angles(this.field_28374, 1.1F, 1.0F, 0.0F);
            angles(this.field_28375, 1.1F, -1.0F, 0.0F);
            angles(this.field_28376, 0.8F, 2.3F, -0.5F);
            angles(this.field_28377, 0.8F, -2.3F, 0.5F);
            angles(this.field_28373, 0.0F, -0.1F, 0.25F);
            angles(this.field_28380, 0.65F, 0.0F, 0.0F);
            angles(this.field_28381, 0.0F, -0.65F, -0.25F);
            angles(this.field_28382, 0.0F, 0.65F, 0.25F);
            ci.cancel();
        }
    }

    private static void angles(ModelPart part, float pitch, float yaw, float roll) {
        part.pitch = pitch;
        part.yaw = yaw;
        part.roll = roll;
    }
}
