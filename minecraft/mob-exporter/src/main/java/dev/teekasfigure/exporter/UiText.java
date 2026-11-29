package dev.teekasfigure.exporter;

import java.util.Locale;
import net.minecraft.client.MinecraftClient;
import net.minecraft.text.MutableText;
import net.minecraft.text.Text;

public final class UiText {
    public UiText() {
    }

    public static MutableText text(String key, Object... args) {
        MinecraftClient client = MinecraftClient.getInstance();
        String locale = client != null && client.options != null ? client.options.language : Locale.getDefault().getLanguage();
        return Text.translatableWithFallback(key, Localizations.fallback(key, locale), args);
    }
}
