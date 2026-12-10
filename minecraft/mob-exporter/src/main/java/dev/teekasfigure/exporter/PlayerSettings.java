package dev.teekasfigure.exporter;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;
import net.minecraft.client.MinecraftClient;

/** Player options kept between screens and game restarts. */
public final class PlayerSettings {
    public static final double MIN_SCALE = 0.25;
    public static final double MAX_SCALE = SceneTimeline.MAX_WORLD_SCALE;

    private static boolean loaded;
    private static double sceneScale = 1.0;
    private static boolean perspective;
    private static boolean loop = true;
    private static String lastScene = "";
    /** Irreversible, so it lasts only until the game closes. */
    private static boolean clearOthers;

    private PlayerSettings() {
    }

    private static Path file() {
        return MinecraftClient.getInstance().runDirectory.toPath().resolve("config").resolve("teekasfigure-player.properties");
    }

    private static void load() {
        if (loaded) {
            return;
        }
        loaded = true;
        Path file = file();
        if (!Files.isRegularFile(file)) {
            return;
        }
        Properties p = new Properties();
        try (Reader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            p.load(reader);
            double scale = Double.parseDouble(p.getProperty("scene_scale", "1"));
            sceneScale = Double.isFinite(scale) ? Math.clamp(scale, MIN_SCALE, MAX_SCALE) : 1.0;
            perspective = Boolean.parseBoolean(p.getProperty("perspective", "false"));
            loop = Boolean.parseBoolean(p.getProperty("loop", "true"));
            lastScene = p.getProperty("last_scene", "");
        } catch (IOException | RuntimeException ignored) {
        }
    }

    private static void save() {
        Properties p = new Properties();
        p.setProperty("scene_scale", Double.toString(sceneScale));
        p.setProperty("perspective", Boolean.toString(perspective));
        p.setProperty("loop", Boolean.toString(loop));
        p.setProperty("last_scene", lastScene);
        try {
            Path file = file();
            Files.createDirectories(file.getParent());
            try (Writer writer = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
                p.store(writer, "TeekasFigure scene player");
            }
        } catch (IOException ignored) {
        }
    }

    public static double sceneScale() {
        load();
        return sceneScale;
    }

    public static void setSceneScale(double scale) {
        load();
        sceneScale = Math.clamp(scale, MIN_SCALE, MAX_SCALE);
        save();
    }

    public static boolean perspective() {
        load();
        return perspective;
    }

    public static void setPerspective(boolean value) {
        load();
        perspective = value;
        save();
    }

    public static boolean loop() {
        load();
        return loop;
    }

    public static void setLoop(boolean value) {
        load();
        loop = value;
        save();
    }

    public static String lastScene() {
        load();
        return lastScene;
    }

    public static void setLastScene(Path path) {
        load();
        lastScene = path.toString();
        save();
    }

    public static boolean clearOthers() {
        return clearOthers;
    }

    public static void setClearOthers(boolean value) {
        clearOthers = value;
    }
}
