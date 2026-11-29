package dev.teekasfigure.exporter;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.lang.ProcessBuilder.Redirect;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL30;
import org.lwjgl.system.MemoryUtil;

/**
 * Records a scene playing in the world to an MP4 file alongside {@code scene.json},
 * automatically attaching the audio stream when the source video or result MP4 is nearby.
 */
public final class VideoRecorder {
    private static final int FPS = 30;
    private static final long SETTLE_MS = 2000L;
    private static final byte[] END = new byte[0];

    public static volatile String lastResult;
    public static volatile String lastError;
    private static volatile VideoRecorder active;
    private static volatile boolean pacerStarted;

    private final SceneTimeline scene;
    private final Path output;
    private final Path audioSource;
    private final long durationNanos;
    private volatile int phase; // 0 = waiting for first frame, 1 = settling chunks/models, 2 = recording, 3 = finishing
    private long settleStarted;
    private volatile long recordStart;
    private int width;
    private int height;
    private Process ffmpeg;
    private ByteBuffer pixels;
    private ArrayBlockingQueue<byte[]> queue;
    private Thread writer;
    private volatile IOException failure;
    private volatile long written;

    private VideoRecorder(SceneTimeline scene, Path output, Path audioSource) {
        this.scene = scene;
        this.output = output;
        this.audioSource = audioSource;
        this.durationNanos = (long)(Math.max(1L, scene.count) / Math.max(0.1, scene.fps) * 1_000_000_000.0);
    }

    public static boolean isActive() {
        return active != null;
    }

    public static Path outputPath(SceneTimeline scene) {
        String base = sanitizeStem(scene.sourceName);
        if (base.isEmpty()) {
            Path folderName = scene.folder.getFileName();
            base = folderName == null ? "scene" : sanitizeStem(folderName.toString());
        }
        if (base.isEmpty()) {
            base = "scene";
        }
        return scene.folder.resolve(base + "_minecraft.mp4");
    }

    public static String sanitizeStem(String name) {
        if (name == null) {
            return "";
        }
        int slash = Math.max(name.lastIndexOf('/'), name.lastIndexOf('\\'));
        if (slash >= 0) {
            name = name.substring(slash + 1);
        }
        int dot = name.lastIndexOf('.');
        if (dot > 0) {
            name = name.substring(0, dot);
        }
        return name.replaceAll("[<>:\"/\\\\|?*\\p{Cntrl}]", "_").strip();
    }

    public static Path findAudioSource(Path sceneFolder, String sourceName) {
        if (sceneFolder == null) {
            return null;
        }
        String stem = sanitizeStem(sourceName);
        Path parent = sceneFolder.getParent();
        List<Path> candidates = new ArrayList<>();
        if (parent != null) {
            if (!stem.isEmpty()) {
                candidates.add(parent.resolve(stem + "_result.mp4"));
            }
            if (sourceName != null && !sourceName.isBlank()) {
                candidates.add(parent.resolve(sourceName));
                Path grandParent = parent.getParent();
                if (grandParent != null) {
                    candidates.add(grandParent.resolve("input_media").resolve(sourceName));
                    if (!stem.isEmpty()) {
                        candidates.add(grandParent.resolve("output").resolve(stem + "_result.mp4"));
                    }
                }
            }
        }
        if (sourceName != null && !sourceName.isBlank()) {
            candidates.add(sceneFolder.resolve(sourceName));
        }
        for (Path candidate : candidates) {
            if (Files.isRegularFile(candidate)) {
                return candidate;
            }
        }
        return null;
    }

    public static void checkFfmpeg() throws IOException {
        try {
            Process p = new ProcessBuilder("ffmpeg", "-version")
                .redirectOutput(Redirect.DISCARD)
                .redirectError(Redirect.DISCARD)
                .start();
            if (!p.waitFor(5, TimeUnit.SECONDS) || p.exitValue() != 0) {
                p.destroyForcibly();
                throw new IOException("ffmpeg exited with an error");
            }
        } catch (InterruptedException var1) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while checking ffmpeg", var1);
        }
    }

    public static void begin(SceneTimeline scene) throws IOException {
        cancel();
        checkFfmpeg();
        lastResult = null;
        lastError = null;
        Path out = outputPath(scene);
        Path audio = findAudioSource(scene.folder, scene.sourceName);
        active = new VideoRecorder(scene, out, audio);
        ClientHooks.ensurePacer();
    }

    public static void cancel() {
        VideoRecorder r = active;
        if (r != null) {
            active = null;
            r.abort();
        }
    }

    public static void tick(net.minecraft.client.MinecraftClient client) {
        ClientHooks.tick(client);
    }

    private void startEncoder(int fbWidth, int fbHeight) throws IOException {
        this.width = fbWidth;
        this.height = fbHeight;
        Files.createDirectories(this.output.getParent());
        this.ffmpeg = spawnFfmpeg(true);
        try {
            if (this.ffmpeg.waitFor(150, TimeUnit.MILLISECONDS) && this.ffmpeg.exitValue() != 0) {
                this.ffmpeg = spawnFfmpeg(false);
            }
        } catch (InterruptedException var4) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while starting ffmpeg", var4);
        }
        this.pixels = MemoryUtil.memAlloc(this.width * this.height * 3);
        this.queue = new ArrayBlockingQueue<>(16);
        this.writer = new Thread(() -> {
            try (BufferedOutputStream pipe = new BufferedOutputStream(this.ffmpeg.getOutputStream(), 1 << 20)) {
                for (byte[] frame = this.queue.take(); frame != END; frame = this.queue.take()) {
                    pipe.write(frame);
                }
            } catch (IOException var6) {
                this.failure = var6;
            } catch (InterruptedException var7) {
                Thread.currentThread().interrupt();
            }
        }, "TeekasFigure ffmpeg pipe");
        this.writer.setDaemon(true);
        this.writer.start();
    }

    private Process spawnFfmpeg(boolean nvenc) throws IOException {
        List<String> cmd = new ArrayList<>(List.of(
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", this.width + "x" + this.height,
            "-r", String.valueOf(FPS),
            "-i", "-"
        ));
        if (this.audioSource != null) {
            cmd.addAll(List.of("-i", this.audioSource.toAbsolutePath().toString()));
        }
        // Only the canvas: the margin around the stage is empty sky.
        int[] canvas = OrthoCamera.canvasPixels(this.width, this.height);
        String crop = canvas == null ? "" : ",crop=" + canvas[0] + ":" + canvas[1];
        cmd.addAll(List.of("-vf", "vflip" + crop + ",scale=trunc(iw/2)*2:trunc(ih/2)*2"));
        if (nvenc) {
            cmd.addAll(List.of("-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "18", "-b:v", "0"));
        } else {
            cmd.addAll(List.of("-c:v", "libx264", "-preset", "veryfast", "-crf", "18"));
        }
        cmd.addAll(List.of("-pix_fmt", "yuv420p", "-map", "0:v:0"));
        if (this.audioSource != null) {
            cmd.addAll(List.of("-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"));
        }
        cmd.add(this.output.toAbsolutePath().toString());
        Path logFile = this.output.resolveSibling(this.output.getFileName() + ".ffmpeg.log");
        return new ProcessBuilder(cmd)
            .redirectOutput(Redirect.DISCARD)
            .redirectError(logFile.toFile())
            .start();
    }

    private void capturePixels(int fbo, int fbWidth, int fbHeight) {
        if (this.failure == null && this.recordStart != 0L) {
            if (fbWidth == this.width && fbHeight == this.height) {
                long due = (System.nanoTime() - this.recordStart) * (long)FPS / 1_000_000_000L + 1L;
                if (this.written < due) {
                    GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, fbo);
                    GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
                    GL11.glReadPixels(0, 0, this.width, this.height, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, this.pixels);
                    GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, 0);
                    byte[] frame = new byte[this.width * this.height * 3];
                    this.pixels.get(0, frame);
                    for (; this.written < due; this.written++) {
                        if (!this.queue.offer(frame)) {
                            break;
                        }
                    }
                }
            }
        }
    }

    private void finish() throws IOException, InterruptedException {
        if (this.queue != null) {
            this.queue.put(END);
        }
        if (this.writer != null) {
            this.writer.join(15000L);
        }
        if (this.pixels != null) {
            MemoryUtil.memFree(this.pixels);
            this.pixels = null;
        }
        if (this.failure != null) {
            throw this.failure;
        }
        if (this.ffmpeg != null) {
            if (!this.ffmpeg.waitFor(30, TimeUnit.SECONDS) || this.ffmpeg.exitValue() != 0) {
                int code = this.ffmpeg.isAlive() ? -1 : this.ffmpeg.exitValue();
                this.ffmpeg.destroyForcibly();
                throw new IOException("ffmpeg exited with code " + code);
            }
            Path logFile = this.output.resolveSibling(this.output.getFileName() + ".ffmpeg.log");
            try {
                if (Files.exists(logFile) && Files.size(logFile) == 0L) {
                    Files.deleteIfExists(logFile);
                }
            } catch (IOException var3) {
            }
        }
    }

    private void abort() {
        try {
            if (this.ffmpeg != null && this.ffmpeg.isAlive()) {
                this.ffmpeg.destroyForcibly();
            }
            if (this.writer != null) {
                this.writer.interrupt();
                this.writer.join(1000L);
            }
        } catch (InterruptedException var2) {
            Thread.currentThread().interrupt();
        } finally {
            if (this.pixels != null) {
                MemoryUtil.memFree(this.pixels);
                this.pixels = null;
            }
        }
    }

    /** Isolates Minecraft client/server class references so headless unit checks can call {@link VideoRecorder} path helpers. */
    private static final class ClientHooks {
        static synchronized void ensurePacer() {
            if (!pacerStarted) {
                pacerStarted = true;
                Thread pacer = new Thread(() -> {
                    while (true) {
                        try {
                            Thread.sleep(4L);
                            if (active != null) {
                                net.minecraft.client.MinecraftClient client = net.minecraft.client.MinecraftClient.getInstance();
                                if (client != null) {
                                    client.execute(ClientHooks::captureFrame);
                                }
                            }
                        } catch (InterruptedException var1) {
                            return;
                        }
                    }
                }, "TeekasFigure video recorder pacer");
                pacer.setDaemon(true);
                pacer.start();
            }
        }

        static void captureFrame() {
            VideoRecorder r = active;
            if (r != null && r.phase == 2) {
                net.minecraft.client.MinecraftClient client = net.minecraft.client.MinecraftClient.getInstance();
                if (client != null && client.getFramebuffer() != null) {
                    net.minecraft.client.gl.Framebuffer fb = client.getFramebuffer();
                    r.capturePixels(fb.fbo, fb.textureWidth, fb.textureHeight);
                }
            }
        }

        static void tick(net.minecraft.client.MinecraftClient client) {
            VideoRecorder r = active;
            if (r != null) {
                if (client.world == null || client.player == null || client.getServer() == null) {
                    cancel();
                } else {
                    step(r, client);
                }
            }
        }

        private static void step(VideoRecorder r, net.minecraft.client.MinecraftClient client) {
            try {
                if (r.failure != null) {
                    throw r.failure;
                }
                WorldVideoPlayer.Status status = WorldVideoPlayer.status;
                if (status != null && status.error() != null) {
                    throw new IOException(status.error());
                }
                net.minecraft.server.integrated.IntegratedServer server = client.getServer();
                if (r.phase == 0) {
                    if (status != null && !status.loading() && status.mobs() > 0) {
                        if (!status.paused()) {
                            server.execute(() -> WorldVideoPlayer.pause(server));
                        } else {
                            r.phase = 1;
                            r.settleStarted = System.currentTimeMillis();
                        }
                    }
                } else if (r.phase == 1) {
                    if (System.currentTimeMillis() - r.settleStarted >= SETTLE_MS) {
                        net.minecraft.client.gl.Framebuffer fb = client.getFramebuffer();
                        r.startEncoder(fb.textureWidth, fb.textureHeight);
                        r.phase = 2;
                        server.execute(() -> {
                            WorldVideoPlayer.restart(server);
                            r.recordStart = System.nanoTime();
                        });
                    }
                } else if (r.phase == 2 && r.recordStart != 0L) {
                    long elapsed = System.nanoTime() - r.recordStart;
                    if (elapsed > r.durationNanos + 300_000_000L) {
                        r.phase = 3;
                        active = null;
                        r.finish();
                        server.execute(() -> WorldVideoPlayer.stop(server));
                        lastResult = r.output.toAbsolutePath().toString();
                    }
                }
            } catch (Exception var4) {
                active = null;
                r.abort();
                net.minecraft.server.integrated.IntegratedServer server = client.getServer();
                if (server != null) {
                    server.execute(() -> WorldVideoPlayer.stop(server));
                }
                lastError = var4.getMessage() == null ? var4.toString() : var4.getMessage();
            }
        }
    }
}
