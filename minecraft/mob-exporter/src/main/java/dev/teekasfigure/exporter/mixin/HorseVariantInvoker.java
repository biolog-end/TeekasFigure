package dev.teekasfigure.exporter.mixin;

import net.minecraft.entity.passive.HorseColor;
import net.minecraft.entity.passive.HorseEntity;
import net.minecraft.entity.passive.HorseMarking;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

/** A horse's markings have no public setter. */
@Mixin({HorseEntity.class})
public interface HorseVariantInvoker {
    @Invoker("setHorseVariant")
    void teekasfigure$setHorseVariant(HorseColor color, HorseMarking marking);
}
