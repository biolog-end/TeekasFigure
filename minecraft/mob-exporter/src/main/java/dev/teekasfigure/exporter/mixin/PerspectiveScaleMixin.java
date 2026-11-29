package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.client.render.VertexConsumerProvider;
import net.minecraft.client.render.entity.LivingEntityRenderer;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.entity.LivingEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({LivingEntityRenderer.class})
public abstract class PerspectiveScaleMixin {
    public PerspectiveScaleMixin() {
    }

    @Inject(
        method = {"render(Lnet/minecraft/entity/LivingEntity;FFLnet/minecraft/client/util/math/MatrixStack;Lnet/minecraft/client/render/VertexConsumerProvider;I)V"},
        at = {@At("HEAD")}
    )
    private void tf$push(LivingEntity entity, float yaw, float delta, MatrixStack matrices, VertexConsumerProvider vertices, int light, CallbackInfo ci) {
        Participant.Info info = Participant.metadata(entity);
        if (info.owned()) {
            matrices.push();
            float image = info.imageScale() / info.scale();
            if (info.front()) {
                matrices.scale(image, image, 1.0F);
            } else {
                matrices.scale(image, 1.0F, image);
            }
        }
    }

    @Inject(
        method = {"render(Lnet/minecraft/entity/LivingEntity;FFLnet/minecraft/client/util/math/MatrixStack;Lnet/minecraft/client/render/VertexConsumerProvider;I)V"},
        at = {@At("TAIL")}
    )
    private void tf$pop(LivingEntity entity, float yaw, float delta, MatrixStack matrices, VertexConsumerProvider vertices, int light, CallbackInfo ci) {
        if (Participant.owned(entity)) {
            matrices.pop();
        }
    }
}
