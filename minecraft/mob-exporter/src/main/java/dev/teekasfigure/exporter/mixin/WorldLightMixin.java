package dev.teekasfigure.exporter.mixin;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.teekasfigure.exporter.OrthoCamera;
import net.minecraft.client.render.WorldRenderer;
import org.joml.Vector3f;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.At.Shift;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({WorldRenderer.class})
public abstract class WorldLightMixin {
    public WorldLightMixin() {
    }

    @Inject(
        method = {"render"},
        at = {@At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/render/DiffuseLighting;enableForLevel()V",
            shift = Shift.AFTER
        ), @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/render/DiffuseLighting;disableForLevel()V",
            shift = Shift.AFTER
        )}
    )
    private void tf$lights(CallbackInfo ci) {
        if (OrthoCamera.active()) {
            // Entity normals are in world space here, so this matches the capture's light from the mob's top at any camera pitch.
            Vector3f up = new Vector3f(0.0F, 1.0F, 0.0F);
            RenderSystem.setShaderLights(up, up);
        }
    }
}
