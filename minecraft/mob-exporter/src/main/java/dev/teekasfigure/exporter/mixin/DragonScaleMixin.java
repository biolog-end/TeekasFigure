package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.Participant;
import net.minecraft.client.render.VertexConsumerProvider;
import net.minecraft.client.render.entity.EnderDragonEntityRenderer;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({EnderDragonEntityRenderer.class})
public abstract class DragonScaleMixin {
    public DragonScaleMixin() {
    }

    @Inject(
        method = {"render(Lnet/minecraft/entity/boss/dragon/EnderDragonEntity;FFLnet/minecraft/client/util/math/MatrixStack;Lnet/minecraft/client/render/VertexConsumerProvider;I)V"},
        at = {@At("HEAD")}
    )
    private void tf$push(EnderDragonEntity entity, float yaw, float delta, MatrixStack matrices, VertexConsumerProvider vertices, int light, CallbackInfo ci) {
        if (Participant.owned(entity)) {
            matrices.push();
            float s = Participant.scale(entity);
            float image = Participant.horizontalScale(entity);
            if (Participant.front(entity)) {
                matrices.scale(image, image, s);
            } else {
                matrices.scale(image, s, image);
            }
        }
    }

    @Inject(
        method = {"render(Lnet/minecraft/entity/boss/dragon/EnderDragonEntity;FFLnet/minecraft/client/util/math/MatrixStack;Lnet/minecraft/client/render/VertexConsumerProvider;I)V"},
        at = {@At("TAIL")}
    )
    private void tf$pop(EnderDragonEntity entity, float yaw, float delta, MatrixStack matrices, VertexConsumerProvider vertices, int light, CallbackInfo ci) {
        if (Participant.owned(entity)) {
            matrices.pop();
        }
    }
}
