package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.FrustumProjection;
import net.minecraft.client.render.Frustum;
import org.joml.Matrix4f;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin({Frustum.class})
public abstract class OrthographicFrustumMixin {
    @Shadow
    @Final
    private Matrix4f field_40824;

    public OrthographicFrustumMixin() {
    }

    @Inject(
        method = {"coverBoxAroundSetPosition"},
        at = {@At("HEAD")},
        cancellable = true
    )
    private void tf$fixedWidth(int boxSize, CallbackInfoReturnable<Frustum> ci) {
        if (FrustumProjection.hasFixedWidth(this.field_40824)) {
            ci.setReturnValue((Frustum)(Object)this);
        }
    }
}
