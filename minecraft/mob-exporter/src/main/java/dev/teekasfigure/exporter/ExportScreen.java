package dev.teekasfigure.exporter;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import net.minecraft.SharedConstants;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.client.texture.NativeImage;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.passive.SheepEntity;
import net.minecraft.registry.Registries;
import net.minecraft.text.OrderedText;
import net.minecraft.text.Text;
import net.minecraft.util.DyeColor;
import net.minecraft.util.Identifier;

public final class ExportScreen extends Screen {
    private final Screen parent;
    private Path folder;
    private static Path lastFolder;
    private CompletableFuture<Path> discovering;
    private CompletableFuture<Void> opening;
    private ButtonWidget topButton;
    private ButtonWidget frontButton;
    private ButtonWidget backButton;
    private List<CaptureVariants.Job> jobs;
    private CaptureRenderer renderer;
    private final JsonArray rows = new JsonArray();
    private final JsonArray errors = new JsonArray();
    private int index;
    private boolean running;
    private CaptureRenderer.View captureView = CaptureRenderer.View.TOP;
    private Text status = UiText.text("teekasfigure.export.ready");
    private CompletableFuture<Void> writing;
    private final ExecutorService io = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "TeekasFigure PNG writer");
        t.setDaemon(true);
        return t;
    });

    public ExportScreen(Screen parent) {
        super(UiText.text("teekasfigure.export.title"));
        this.parent = parent;
    }

    protected void init() {
        this.topButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.start_top"), b -> this.start(CaptureRenderer.View.TOP))
                .dimensions(this.width / 2 - 110, this.height / 2 - 31, 220, 20)
                .build()
        );
        this.frontButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.start_front"), b -> this.start(CaptureRenderer.View.FRONT))
                .dimensions(this.width / 2 - 110, this.height / 2 - 5, 220, 20)
                .build()
        );
        this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.folder"), b -> this.openFolder())
                .dimensions(this.width / 2 - 110, this.height / 2 + 21, 220, 20)
                .build()
        );
        this.addDrawableChild(ButtonWidget.builder(UiText.text("teekasfigure.export.copy"), b -> {
            this.client.keyboard.setClipboard((this.folder == null ? this.exportsRoot() : this.folder).toAbsolutePath().toString());
            this.status = UiText.text("teekasfigure.export.copied");
        }).dimensions(this.width / 2 - 110, this.height / 2 + 47, 220, 20).build());
        this.backButton = (ButtonWidget)this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.back"), b -> this.close())
                .dimensions(this.width / 2 - 110, this.height - 28, 220, 20)
                .build()
        );
        if (this.folder == null && lastFolder != null && lastFolder.startsWith(this.exportsRoot()) && Files.isDirectory(lastFolder)) {
            this.folder = lastFolder;
        }

        if (this.folder == null && this.discovering == null) {
            Path root = this.exportsRoot();
            this.discovering = CompletableFuture.supplyAsync(() -> {
                try {
                    return DesktopIntegration.latestExport(root);
                } catch (Exception var2) {
                    throw new RuntimeException(var2);
                }
            }, this.io);
        }
    }

    private Path exportsRoot() {
        return this.client.runDirectory.toPath().toAbsolutePath().resolve("teekasfigure_exports");
    }

    private void openFolder() {
        if (this.opening == null) {
            Path selected = this.folder == null ? this.exportsRoot() : this.folder;
            this.opening = CompletableFuture.runAsync(() -> {
                try {
                    Files.createDirectories(selected);
                    DesktopIntegration.openFolder(selected);
                } catch (Exception var2) {
                    throw new RuntimeException(var2);
                }
            }, this.io);
        }
    }

    public void tick() {
        if (this.discovering != null && this.discovering.isDone()) {
            try {
                Path found = this.discovering.join();
                if (this.folder == null) {
                    this.folder = found;
                    if (!found.equals(this.exportsRoot())) {
                        lastFolder = found;
                        this.status = UiText.text("teekasfigure.export.last", found.getFileName().toString());
                    }
                }
            } catch (Exception var3) {
                this.status = UiText.text("teekasfigure.export.folder_failed", var3.getCause() == null ? var3.toString() : var3.getCause().getMessage());
            }

            this.discovering = null;
        }

        if (this.opening != null && this.opening.isDone()) {
            try {
                this.opening.join();
            } catch (Exception var2) {
                this.status = UiText.text("teekasfigure.export.folder_failed", var2.getCause() == null ? var2.toString() : var2.getCause().getMessage());
            }

            this.opening = null;
        }

        this.topButton.active = !this.running && this.writing == null;
        this.frontButton.active = !this.running && this.writing == null;
        this.backButton.setMessage(UiText.text(!this.running && this.writing == null ? "teekasfigure.export.back" : "teekasfigure.export.cancel"));
    }

    public void startExport() {
        this.start(CaptureRenderer.View.TOP);
    }

    private void start(CaptureRenderer.View view) {
        if (!this.running && this.writing == null) {
            if (this.client.world == null) {
                this.status = UiText.text("teekasfigure.export.world");
            } else {
                try {
                    this.captureView = view;
                    this.folder = this.exportsRoot()
                        .resolve(
                            (view == CaptureRenderer.View.TOP ? "mobs_top_" : "mobs_front_")
                                + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss_SSS"))
                        );
                    Files.createDirectories(this.folder.resolve("raw_shapes"));
                    Files.createDirectories(this.folder.resolve("variant_layers"));
                    lastFolder = this.folder;
                    this.checkDisk();
                    this.rows.asList().clear();
                    this.errors.asList().clear();
                    this.index = 0;
                    this.jobs = new ArrayList<>();
                    Registries.ENTITY_TYPE
                        .stream()
                        .filter(type -> Registries.ENTITY_TYPE.getId(type).getNamespace().equals("minecraft"))
                        .sorted(Comparator.comparing(type -> Registries.ENTITY_TYPE.getId(type).toString()))
                        .forEach(type -> CaptureVariants.add(type, this.jobs));
                    this.renderer = new CaptureRenderer(this.client, 512);
                    this.running = true;
                    this.saveManifest(false);
                } catch (Exception var3) {
                    this.fail(var3);
                }
            }
        }
    }

    private void step() {
        if (this.running) {
            label65:
            if (this.writing == null) {
                if (this.index >= this.jobs.size()) {
                    this.running = false;
                    this.renderer.close();
                    this.renderer = null;
                    this.writing = CompletableFuture.runAsync(() -> this.saveManifest(true), this.io);
                    this.writing
                        .whenComplete(
                            (unused, error) -> this.client
                                    .execute(
                                        () -> {
                                            this.writing = null;
                                            this.status = error == null
                                                ? UiText.text("teekasfigure.export.done", this.rows.size(), this.errors.size())
                                                : UiText.text("teekasfigure.export.failed", error.toString());
                                        }
                                    )
                        );
                } else {
                    CaptureVariants.Job job = this.jobs.get(this.index++);
                    EntityType<?> type = job.type();
                    Identifier id = Registries.ENTITY_TYPE.getId(type);

                    try {
                        if (!(type.create(this.client.world) instanceof MobEntity mob)) {
                            return;
                        }

                        mob.setAiDisabled(true);
                        mob.setNoGravity(true);
                        mob.setSilent(true);
                        mob.setYaw(180.0F);
                        mob.prevYaw = 180.0F;
                        mob.bodyYaw = 180.0F;
                        mob.prevBodyYaw = 180.0F;
                        mob.setHeadYaw(180.0F);
                        mob.prevHeadYaw = 180.0F;
                        mob.setPos(0.0, 0.0, 0.0);
                        mob.age = 0;
                        if (mob instanceof SheepEntity sheep) {
                            sheep.setColor(DyeColor.WHITE);
                        }

                        job.apply().accept(mob);

                        String pose = CapturePoses.forCapture(mob, this.captureView);
                        CapturePoses.apply(mob, pose);
                        mob.setCustomName(Text.literal("[TeekasFigure:capture:" + pose + ":1]"));
                        CaptureRenderer.Capture capture = this.renderer.capture(mob, this.captureView);
                        String file = id.getNamespace() + "__" + id.getPath().replace('/', '_') + job.suffix() + ".png";
                        JsonObject row = new JsonObject();
                        row.addProperty("source_name", file);
                        row.addProperty("entity_type", id.toString());
                        if (job.variant() != null) {
                            row.add("variant", job.variant());
                        }
                        if (!pose.isEmpty()) {
                            row.addProperty("pose", pose);
                        }

                        row.addProperty("capture_view", this.captureView == CaptureRenderer.View.TOP ? "top" : "front");
                        JsonArray size = new JsonArray();
                        size.add(capture.span());
                        size.add(capture.span());
                        row.add("reference_size_blocks", size);
                        row.addProperty("yaw_offset_degrees", 180);
                        row.addProperty("depth_blocks", capture.depth());
                        row.addProperty("min_depth_blocks", capture.minDepth());
                        JsonArray pivot = new JsonArray();
                        if (this.captureView == CaptureRenderer.View.TOP) {
                            pivot.add(capture.centerHorizontal());
                            pivot.add(0);
                            pivot.add(capture.centerVertical());
                        } else {
                            pivot.add(capture.centerHorizontal());
                            pivot.add(capture.centerVertical());
                            pivot.add(capture.centerDepth());
                        }

                        row.add("pivot_blocks", pivot);
                        JsonArray center = new JsonArray();
                        center.add(capture.centerHorizontal());
                        center.add(this.captureView == CaptureRenderer.View.TOP ? 0.0 : capture.centerVertical());
                        center.add(this.captureView == CaptureRenderer.View.TOP ? capture.centerVertical() : capture.centerDepth());
                        row.add("capture_center_blocks", center);
                        this.status = Text.literal(id + job.suffix() + " \u00b7 " + this.index + " / " + this.jobs.size());
                        this.writing = CompletableFuture.runAsync(() -> {
                            try {
                                NativeImage image = capture.image();

                                try {
                                    this.checkDisk();
                                    image.writeTo(this.folder.resolve(job.layer() ? "variant_layers" : "raw_shapes").resolve(file));
                                    if (!job.layer()) {
                                        this.rows.add(row);
                                    }
                                    this.saveManifest(false);
                                } catch (Throwable var8x) {
                                    if (image != null) {
                                        try {
                                            image.close();
                                        } catch (Throwable var7x) {
                                            var8x.addSuppressed(var7x);
                                        }
                                    }

                                    throw var8x;
                                }

                                if (image != null) {
                                    image.close();
                                }
                            } catch (Exception var9x) {
                                throw new RuntimeException(var9x);
                            }
                        }, this.io);
                    } catch (Exception var12) {
                        JsonObject failed = new JsonObject();
                        failed.addProperty("entity_type", id.toString());
                        failed.addProperty("error", var12.toString());
                        this.errors.add(failed);
                        this.status = UiText.text("teekasfigure.export.skipped", id.toString());
                    }
                }
            } else if (this.writing.isDone()) {
                try {
                    this.writing.join();
                    this.writing = null;
                    break label65;
                } catch (Exception var13) {
                    this.writing = null;
                    this.fail(var13);
                }
            }
        }
    }

    private void checkDisk() throws IOException {
        if (Files.getFileStore(this.folder).getUsableSpace() < 268435456L) {
            throw new IOException("Less than 256 MiB free disk space");
        }
    }

    private void saveManifest(boolean complete) {
        try {
            JsonObject root = new JsonObject();
            root.addProperty("schema_version", 1);
            root.addProperty("minecraft_version", SharedConstants.getGameVersion().getName());
            root.addProperty("view", this.captureView == CaptureRenderer.View.TOP ? "top" : "front");
            root.addProperty("facing", "north");
            root.addProperty("resolution", 512);
            root.addProperty("complete", complete);
            root.add("entries", this.rows);
            root.add("errors", this.errors);
            Path temp = this.folder.resolve("mob_mapping.json.pending");
            Files.writeString(temp, new GsonBuilder().setPrettyPrinting().create().toJson(root));
            Files.move(temp, this.folder.resolve("mob_mapping.json"), StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception var4) {
            throw new RuntimeException(var4);
        }
    }

    private void fail(Exception error) {
        this.running = false;
        if (this.renderer != null) {
            this.renderer.close();
            this.renderer = null;
        }

        this.status = UiText.text("teekasfigure.export.failed", error.getMessage());
    }

    public void render(DrawContext context, int mouseX, int mouseY, float delta) {
        super.render(context, mouseX, mouseY, delta);
        context.drawCenteredTextWithShadow(this.textRenderer, this.title, this.width / 2, 20, 16777215);
        int infoY = 43;

        for (OrderedText line : this.textRenderer.wrapLines(UiText.text("teekasfigure.export.info"), this.width - 24)) {
            context.drawTextWithShadow(this.textRenderer, line, (this.width - this.textRenderer.getWidth(line)) / 2, infoY, 13421772);
            infoY += 10;
        }

        int statusY = this.height / 2 + 75;

        for (OrderedText line : this.textRenderer.wrapLines(this.status, this.width - 24)) {
            if (statusY >= this.height - 38) {
                break;
            }

            context.drawTextWithShadow(this.textRenderer, line, (this.width - this.textRenderer.getWidth(line)) / 2, statusY, 16764032);
            statusY += 10;
        }

        context.draw();
        this.step();
    }

    public void close() {
        this.client.setScreen(this.parent);
    }

    public void removed() {
        this.running = false;
        if (this.renderer != null) {
            this.renderer.close();
            this.renderer = null;
        }

        this.io.shutdown();
    }
}
