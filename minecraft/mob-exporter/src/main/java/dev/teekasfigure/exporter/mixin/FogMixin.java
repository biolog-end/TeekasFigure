package dev.teekasfigure.exporter.mixin;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.teekasfigure.exporter.OrthoCamera;
import net.minecraft.client.render.BackgroundRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({BackgroundRenderer.class})
public abstract class FogMixin {
    public FogMixin() {
    }

    @Inject(
        method = {"applyFog"},
        at = {@At("TAIL")}
    )
    private static void tf$fog(CallbackInfo ci) {
        if (OrthoCamera.active()) {
            float far = OrthoCamera.farPlane();
            RenderSystem.setShaderFogStart(far);
            RenderSystem.setShaderFogEnd(far + 16.0F);
        }
    }
}
