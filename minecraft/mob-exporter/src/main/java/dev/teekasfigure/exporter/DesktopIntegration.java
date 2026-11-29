package dev.teekasfigure.exporter;

import java.io.IOException;
import java.lang.ProcessBuilder.Redirect;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.tinyfd.TinyFileDialogs;

public final class DesktopIntegration {
    public DesktopIntegration() {
    }

    public static Path chooseScene(String title, Path initial) {
        synchronized (DesktopIntegration.class) {
            MemoryStack stack = MemoryStack.stackPush();

            Path var6;
            try {
                TinyFileDialogs.tinyfd_setGlobalInt("tinyfd_winUtf8", 1);
                PointerBuffer patterns = stack.mallocPointer(1);
                patterns.put(0, stack.UTF8("*.json"));
                String chosen = TinyFileDialogs.tinyfd_openFileDialog(title, initial.toAbsolutePath().toString(), patterns, "scene.json", false);
                var6 = chosen == null ? null : normalizeScene(Path.of(chosen));
            } catch (Throwable var9) {
                if (stack != null) {
                    try {
                        stack.close();
                    } catch (Throwable var8) {
                        var9.addSuppressed(var8);
                    }
                }

                throw var9;
            }

            if (stack != null) {
                stack.close();
            }

            return var6;
        }
    }

    public static Path normalizeScene(Path path) {
        Path result = path.toAbsolutePath().normalize();
        return Files.isDirectory(result) ? result.resolve("scene.json") : result;
    }

    public static List<String> folderCommand(Path folder, String os, String windowsRoot) {
        String path = folder.toAbsolutePath().normalize().toString();
        os = os.toLowerCase(Locale.ROOT);
        if (os.startsWith("windows")) {
            return List.of(windowsRoot == null ? "explorer.exe" : Path.of(windowsRoot, "explorer.exe").toString(), path);
        } else {
            return os.startsWith("mac") ? List.of("open", path) : List.of("xdg-open", path);
        }
    }

    public static void openFolder(Path folder) throws IOException {
        if (!Files.isDirectory(folder)) {
            throw new IOException("Folder does not exist: " + folder);
        } else {
            new ProcessBuilder(folderCommand(folder, System.getProperty("os.name"), System.getenv("SystemRoot")))
                .redirectOutput(Redirect.DISCARD)
                .redirectError(Redirect.DISCARD)
                .start();
        }
    }

    public static Path latestExport(Path root) throws IOException {
        if (!Files.isDirectory(root)) {
            return root;
        } else {
            Path var2;
            try (Stream<Path> paths = Files.list(root)) {
                var2 = paths.filter(x$0 -> Files.isDirectory(x$0)).filter(p -> {
                    String name = p.getFileName().toString();
                    return name.startsWith("mobs_top_") || name.startsWith("mobs_front_");
                }).max(Comparator.comparing(p -> p.getFileName().toString())).orElse(root);
            }

            return var2;
        }
    }
}
