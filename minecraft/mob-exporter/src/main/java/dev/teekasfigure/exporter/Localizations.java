package dev.teekasfigure.exporter;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

public final class Localizations {
    private static final Map<String, String> EN = load("en_us");
    private static final Map<String, String> RU = load("ru_ru");

    public Localizations() {
    }

    private static Map<String, String> load(String locale) {
        String path = "/assets/teekasfigure_mob_exporter/lang/" + locale + ".json";

        try {
            Map var5;
            try (InputStream stream = Localizations.class.getResourceAsStream(path)) {
                if (stream == null) {
                    throw new IOException("Missing bundled translations: " + path);
                }

                JsonObject root = JsonParser.parseReader(new InputStreamReader(stream, StandardCharsets.UTF_8)).getAsJsonObject();
                Map<String, String> result = new HashMap<>();
                root.entrySet().forEach(e -> result.put((String)e.getKey(), ((JsonElement)e.getValue()).getAsString()));
                var5 = Map.copyOf(result);
            }

            return var5;
        } catch (IOException var8) {
            throw new IllegalStateException(var8);
        }
    }

    public static String fallback(String key, String locale) {
        return (locale != null && locale.startsWith("ru") ? RU : EN).getOrDefault(key, EN.getOrDefault(key, "TeekasFigure"));
    }
}
