package dev.teekasfigure.exporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.client.gui.widget.TextFieldWidget;
import net.minecraft.server.integrated.IntegratedServer;
import net.minecraft.text.MutableText;
import net.minecraft.text.OrderedText;
import net.minecraft.text.Text;

public final class PlayerScreen extends Screen {
    private final Screen parent;
    private TextFieldWidget budget;
    private TextFieldWidget pathField;
    private ButtonWidget chooseButton;
    private ButtonWidget startButton;
    private ButtonWidget recordButton;
    private ButtonWidget pauseButton;
    private ButtonWidget cameraButton;
    private ButtonWidget projectionButton;
    private ButtonWidget stopButton;
    private ButtonWidget optionsButton;
    private Text message = Text.empty();
    private AtomicBoolean cancelled = new AtomicBoolean();
    private final AtomicInteger progress = new AtomicInteger();
    private CompletableFuture<SceneTimeline> loading;
    private CompletableFuture<Path> choosing;
    private boolean recordingRequested;
    private String chosenPath = "";
    private String mobBudget = "256";
    private int left;
    private int top;
    private int panelWidth;
    private static Path lastScene;
    private static boolean nextPerspectiveCompensated;
    boolean clearOthers;
    double sceneScale = 1.0;

    public PlayerScreen(Screen parent) {
        super(UiText.text("teekasfigure.player.title"));
        this.parent = parent;
        if (lastScene != null) {
            this.chosenPath = lastScene.toString();
        }
    }

    protected void init() {
        if (this.pathField != null) {
            this.chosenPath = this.pathField.getText();
        }

        if (this.budget != null) {
            this.mobBudget = this.budget.getText();
        }

        this.panelWidth = Math.min(360, this.width - 24);
        this.left = (this.width - this.panelWidth) / 2;
        this.top = Math.max(18, (this.height - 190) / 2);
        this.pathField = new TextFieldWidget(this.textRenderer, this.left, this.top + 18, this.panelWidth - 96, 20, UiText.text("teekasfigure.player.path"));
        this.pathField.setMaxLength(32768);
        this.pathField.setText(this.chosenPath);
        this.addDrawableChild(this.pathField);
        this.chooseButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.choose"), b -> this.choose())
                .dimensions(this.left + this.panelWidth - 90, this.top + 18, 90, 20)
                .build()
        );
        this.budget = new TextFieldWidget(this.textRenderer, this.left + this.panelWidth - 88, this.top + 46, 88, 20, UiText.text("teekasfigure.player.budget"));
        this.budget.setMaxLength(19);
        this.budget.setText(this.mobBudget);
        this.addDrawableChild(this.budget);
        this.optionsButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.options"), b -> this.client.setScreen(new PlayerOptionsScreen(this)))
                .dimensions(this.left + 92, this.top + 46, this.panelWidth - 190, 20)
                .build()
        );
        int half = (this.panelWidth - 6) / 2;
        this.startButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.start"), b -> this.startScene(false))
                .dimensions(this.left, this.top + 74, half, 20)
                .build()
        );
        this.recordButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.record"), b -> this.startScene(true))
                .dimensions(this.left + half + 6, this.top + 74, this.panelWidth - half - 6, 20)
                .build()
        );
        this.pauseButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.pause"), b -> this.serverAction(0)).dimensions(this.left, this.top + 100, half, 20).build()
        );
        this.cameraButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.player.camera"), b -> this.serverAction(1))
                .dimensions(this.left + half + 6, this.top + 100, this.panelWidth - half - 6, 20)
                .build()
        );
        this.projectionButton = (ButtonWidget)this.addDrawableChild(ButtonWidget.builder(UiText.text("teekasfigure.player.ortho"), b -> {
            if (OrthoCamera.active()) {
                OrthoCamera.enabled = !OrthoCamera.enabled;
            } else {
                nextPerspectiveCompensated = !nextPerspectiveCompensated;
                OrthoCamera.enabled = !nextPerspectiveCompensated;
            }

            this.updateButtons();
        }).dimensions(this.left, this.top + 126, this.panelWidth, 20).build());
        this.stopButton = (ButtonWidget)this.addDrawableChild(ButtonWidget.builder(UiText.text("teekasfigure.player.stop"), b -> {
            if (this.loading != null) {
                this.cancelled.set(true);
            }

            VideoRecorder.cancel();
            this.serverAction(2);
            this.message = UiText.text("teekasfigure.player.stopped");
        }).dimensions(this.left, this.top + 152, half, 20).build());
        this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.back"), b -> this.close())
                .dimensions(this.left + half + 6, this.top + 152, this.panelWidth - half - 6, 20)
                .build()
        );
        this.updateButtons();
    }

    private double[] cameraFraming() {
        return new double[]{
            (double)((Integer)this.client.options.getFov().getValue()).intValue(),
            (double)this.client.getWindow().getFramebufferWidth() / (double)Math.max(1, this.client.getWindow().getFramebufferHeight())
        };
    }

    private void serverAction(int action) {
        IntegratedServer server = this.client.getServer();
        if (server != null) {
            double[] framing = this.cameraFraming();
            server.execute(() -> {
                if (action == 0) {
                    WorldVideoPlayer.pause(server);
                } else if (action == 1) {
                    WorldVideoPlayer.resetCamera(server, framing[0], framing[1]);
                } else {
                    WorldVideoPlayer.stop(server);
                }
            });
        }
    }

    private void choose() {
        if (this.loading == null && this.choosing == null) {
            String title = UiText.text("teekasfigure.player.choose_title").getString();
            Path initial = lastScene == null ? this.client.runDirectory.toPath().resolve("scene.json") : lastScene;
            this.choosing = CompletableFuture.supplyAsync(() -> DesktopIntegration.chooseScene(title, initial));
            this.message = Text.empty();
            this.updateButtons();
        }
    }

    private void startScene(boolean record) {
        if (this.loading == null && this.choosing == null) {
            if (this.client.getServer() != null && this.client.player != null) {
                try {
                    String entered = this.pathField.getText().strip();
                    if (entered.startsWith("\"") && entered.endsWith("\"")) {
                        entered = entered.substring(1, entered.length() - 1);
                    }

                    if (entered.isEmpty()) {
                        this.message = UiText.text("teekasfigure.player.idle");
                        return;
                    }

                    Path path = DesktopIntegration.normalizeScene(Path.of(entered));
                    if (!Files.isRegularFile(path)) {
                        this.message = UiText.text("teekasfigure.player.missing");
                        return;
                    }

                    long limit;
                    try {
                        limit = Long.parseLong(this.budget.getText().strip());
                        if (limit <= 0L) {
                            throw new NumberFormatException();
                        }
                    } catch (NumberFormatException var10) {
                        this.message = UiText.text("teekasfigure.player.invalid_budget");
                        return;
                    }

                    if (record) {
                        try {
                            VideoRecorder.checkFfmpeg();
                        } catch (Exception var9) {
                            this.message = UiText.text("teekasfigure.player.record_no_ffmpeg");
                            return;
                        }
                    }

                    lastScene = path;
                    this.recordingRequested = record;
                    this.cancelled = new AtomicBoolean();
                    this.progress.set(0);
                    double requestedScale = this.sceneScale;
                    boolean compensated = nextPerspectiveCompensated;
                    double[] framing = this.cameraFraming();
                    this.loading = CompletableFuture.supplyAsync(() -> {
                        try {
                            return new SceneTimeline(path, limit, this.cancelled, this.progress, requestedScale, compensated, framing[0], framing[1]);
                        } catch (Exception var10x) {
                            throw new CompletionException(var10x);
                        }
                    });
                } catch (Exception var11) {
                    this.message = UiText.text("teekasfigure.player.failed", reason(var11));
                }

                this.updateButtons();
            } else {
                this.message = UiText.text("teekasfigure.player.singleplayer");
            }
        }
    }

    private static String reason(Throwable error) {
        while (error.getCause() != null) {
            error = error.getCause();
        }

        return error.getMessage() == null ? error.toString() : error.getMessage();
    }

    public void tick() {
        if (VideoRecorder.lastResult != null) {
            this.message = UiText.text("teekasfigure.player.record_done", VideoRecorder.lastResult);
            VideoRecorder.lastResult = null;
        } else if (VideoRecorder.lastError != null) {
            this.message = UiText.text("teekasfigure.player.record_failed", VideoRecorder.lastError);
            VideoRecorder.lastError = null;
        }

        if (this.choosing != null && this.choosing.isDone()) {
            try {
                Path path = this.choosing.join();
                if (path != null) {
                    this.pathField.setText(path.toString());
                    lastScene = path;
                    this.message = UiText.text("teekasfigure.player.selected");
                }
            } catch (Exception var6) {
                this.message = UiText.text("teekasfigure.player.dialog_failed", reason(var6));
            }

            this.choosing = null;
        }

        if (this.loading != null && this.loading.isDone()) {
            try {
                SceneTimeline scene = this.loading.join();
                IntegratedServer server = this.client.getServer();
                if (server != null && this.client.player != null && !this.cancelled.get()) {
                    OrthoCamera.enabled = !scene.perspectiveCompensated;
                    UUID owner = this.client.player.getUuid();
                    boolean cleanup = this.clearOthers;
                    double[] framing = this.cameraFraming();
                    boolean rec = this.recordingRequested;
                    if (rec) {
                        VideoRecorder.begin(scene);
                    } else {
                        VideoRecorder.cancel();
                    }
                    PlaybackWatchdog.arm(this.client.runDirectory.toPath());
                    server.execute(() -> {
                        WorldVideoPlayer.start(server, owner, scene, cleanup, framing[0], framing[1]);
                        if (rec) {
                            WorldVideoPlayer.pause(server);
                        }
                    });
                    this.message = UiText.text(rec ? "teekasfigure.player.recording" : "teekasfigure.player.started");
                    this.loading = null;
                    this.client.setScreen(null);
                } else {
                    scene.close();
                    this.message = UiText.text("teekasfigure.player.stopped");
                }
            } catch (Exception var7) {
                VideoRecorder.cancel();
                this.message = this.cancelled.get() ? UiText.text("teekasfigure.player.stopped") : UiText.text("teekasfigure.player.failed", reason(var7));
            }

            this.loading = null;
        }

        this.updateButtons();
    }

    private void updateButtons() {
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        boolean active = status != null && status.view() != null;
        boolean busy = this.loading != null || this.choosing != null;
        this.chooseButton.active = !busy;
        this.optionsButton.active = !busy;
        this.startButton.active = !busy && this.client.getServer() != null;
        this.recordButton.active = !busy && this.client.getServer() != null && !VideoRecorder.isActive();
        this.pauseButton.active = active && !VideoRecorder.isActive();
        this.cameraButton.active = active;
        this.projectionButton.active = !busy;
        this.stopButton.active = active || this.loading != null || VideoRecorder.isActive();
        this.pauseButton.setMessage(UiText.text(status != null && status.paused() ? "teekasfigure.player.resume" : "teekasfigure.player.pause"));
        this.projectionButton
            .setMessage(
                UiText.text(
                    active
                        ? (OrthoCamera.enabled ? "teekasfigure.player.camera_ortho" : "teekasfigure.player.camera_perspective")
                        : (nextPerspectiveCompensated ? "teekasfigure.player.perspective" : "teekasfigure.player.ortho")
                )
            );
    }

    public void filesDragged(List<Path> paths) {
        if (!paths.isEmpty() && this.loading == null && this.choosing == null) {
            this.pathField.setText(DesktopIntegration.normalizeScene(paths.getFirst()).toString());
            this.message = UiText.text("teekasfigure.player.selected");
        }
    }

    public boolean shouldPause() {
        return false;
    }

    public void render(DrawContext context, int mouseX, int mouseY, float delta) {
        super.render(context, mouseX, mouseY, delta);
        context.drawCenteredTextWithShadow(this.textRenderer, this.title, this.width / 2, this.top - 18, 16777215);
        context.drawTextWithShadow(this.textRenderer, UiText.text("teekasfigure.player.path"), this.left, this.top + 5, 16777215);
        context.drawTextWithShadow(this.textRenderer, UiText.text("teekasfigure.player.budget"), this.left, this.top + 52, 16777215);
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        Text state = this.loading != null
            ? UiText.text("teekasfigure.player.checking", this.progress.get())
            : (
                status == null
                    ? UiText.text("teekasfigure.player.idle")
                    : (
                        status.error() != null
                            ? UiText.text("teekasfigure.player.failed", status.error())
                            : UiText.text(
                                "teekasfigure.player.status",
                                status.frame() + 1L,
                                status.total(),
                                status.mobs(),
                                UiText.text(
                                        VideoRecorder.isActive()
                                            ? "teekasfigure.player.recording_state"
                                            : (status.loading()
                                                ? "teekasfigure.player.loading"
                                                : (status.paused() ? "teekasfigure.player.paused" : "teekasfigure.player.playing"))
                                    )
                                    .getString()
                            )
                    )
            );
        int lineY = this.top + 179;

        for (OrderedText line : this.textRenderer.wrapLines(state, this.panelWidth)) {
            context.drawTextWithShadow(this.textRenderer, line, this.left, lineY, 16777215);
            lineY += 10;
            if (lineY >= this.height - 18) {
                break;
            }
        }

        if (status != null && status.view() != null) {
            MutableText performance = UiText.text("teekasfigure.player.performance", String.format(Locale.ROOT, "%.1f", status.actualFps()), status.skipped());

            for (OrderedText linex : this.textRenderer.wrapLines(performance, this.panelWidth)) {
                if (lineY >= this.height - 8) {
                    break;
                }

                context.drawTextWithShadow(this.textRenderer, linex, this.left, lineY, 11184810);
                lineY += 10;
            }

            for (OrderedText linex : this.textRenderer.wrapLines(UiText.text("teekasfigure.player.keys_short"), this.panelWidth)) {
                if (lineY >= this.height - 8) {
                    break;
                }

                context.drawTextWithShadow(this.textRenderer, linex, this.left, lineY, 13421772);
                lineY += 10;
            }
        }

        for (OrderedText linex : this.textRenderer.wrapLines(this.message, this.panelWidth)) {
            if (lineY >= this.height - 8) {
                break;
            }

            context.drawTextWithShadow(this.textRenderer, linex, this.left, lineY, 16755285);
            lineY += 10;
        }
    }

    public void close() {
        this.client.setScreen(OrthoCamera.active() ? null : this.parent);
    }

    public void removed() {
        if (this.loading != null) {
            this.cancelled.set(true);
            this.loading.thenAccept(scene -> {
                try {
                    scene.close();
                } catch (Exception var2) {
                }
            });
        }
    }
}
