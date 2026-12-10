package dev.teekasfigure.exporter;

import java.util.Locale;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.client.gui.widget.SliderWidget;
import net.minecraft.server.integrated.IntegratedServer;
import net.minecraft.text.OrderedText;
import net.minecraft.text.Text;

public final class PlayerOptionsScreen extends Screen {
    private static final int INFO_TOP = 134;
    private static final int INFO_TEXT_TOP = 138;
    private static final int INFO_BOTTOM_MARGIN = 36;
    private final PlayerScreen parent;
    private int scroll;
    private int contentHeight;

    public PlayerOptionsScreen(PlayerScreen parent) {
        super(UiText.text("teekasfigure.player.options"));
        this.parent = parent;
    }

    protected void init() {
        int w = Math.min(360, this.width - 24);
        int left = (this.width - w) / 2;
        this.addDrawableChild(
            ButtonWidget.builder(UiText.text(PlayerSettings.clearOthers() ? "teekasfigure.player.clean_on" : "teekasfigure.player.clean_off"), b -> {
                PlayerSettings.setClearOthers(!PlayerSettings.clearOthers());
                b.setMessage(UiText.text(PlayerSettings.clearOthers() ? "teekasfigure.player.clean_on" : "teekasfigure.player.clean_off"));
            }).dimensions(left, 50, w, 20).build()
        );
        this.addDrawableChild(new PlayerOptionsScreen.ScaleSlider(left, 76, w));
        this.addDrawableChild(
            ButtonWidget.builder(endBehaviorLabel(), b -> {
                boolean loop = !PlayerSettings.loop();
                PlayerSettings.setLoop(loop);
                b.setMessage(endBehaviorLabel());
                IntegratedServer server = this.client.getServer();
                if (server != null) {
                    server.execute(() -> WorldVideoPlayer.setLoop(server, loop));
                }
            }).dimensions(left, 102, w, 20).build()
        );
        this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.back"), b -> this.close()).dimensions(left, this.height - 28, w, 20).build()
        );
    }

    private static Text endBehaviorLabel() {
        return UiText.text(PlayerSettings.loop() ? "teekasfigure.player.end_loop" : "teekasfigure.player.end_pause");
    }

    public boolean shouldPause() {
        return false;
    }

    public void render(DrawContext context, int mouseX, int mouseY, float delta) {
        super.render(context, mouseX, mouseY, delta);
        context.drawCenteredTextWithShadow(this.textRenderer, this.title, this.width / 2, 20, 16777215);
        int w = Math.min(360, this.width - 24);
        int left = (this.width - w) / 2;
        int lineY = INFO_TEXT_TOP - this.scroll;
        int bottom = this.height - INFO_BOTTOM_MARGIN;
        context.enableScissor(left, INFO_TOP, left + w, bottom);

        for (String key : new String[]{
            "teekasfigure.player.projection_info",
            "teekasfigure.player.keys_info",
            "teekasfigure.player.scale_info",
            "teekasfigure.player.clean_warning",
            "teekasfigure.player.profile_info"
        }) {
            for (OrderedText line : this.textRenderer.wrapLines(UiText.text(key), w)) {
                context.drawTextWithShadow(this.textRenderer, line, left, lineY, key.contains("warning") ? 16755285 : 14540253);
                lineY += 10;
            }

            lineY += 12;
        }

        context.disableScissor();
        this.contentHeight = lineY + this.scroll - INFO_TEXT_TOP;
        int visibleHeight = Math.max(0, bottom - INFO_TEXT_TOP);
        if (this.contentHeight > visibleHeight) {
            context.fill(left + w + 2, INFO_TOP, left + w + 4, bottom, -10066330);
        }
    }

    public boolean mouseScrolled(double mouseX, double mouseY, double horizontalAmount, double verticalAmount) {
        int visibleHeight = Math.max(0, this.height - INFO_BOTTOM_MARGIN - INFO_TEXT_TOP);
        this.scroll = (int)Math.clamp((double)this.scroll - verticalAmount * 20.0, 0.0, (double)Math.max(0, this.contentHeight - visibleHeight));
        return true;
    }

    public void close() {
        this.client.setScreen(this.parent);
    }

    private final class ScaleSlider extends SliderWidget {
        ScaleSlider(int x, int y, int width) {
            super(x, y, width, 20, Text.empty(), toSlider(PlayerSettings.sceneScale()));
            this.updateMessage();
        }

        protected void updateMessage() {
            this.setMessage(UiText.text("teekasfigure.player.scale", String.format(Locale.ROOT, "%.2f", PlayerSettings.sceneScale())));
        }

        protected void applyValue() {
            PlayerSettings.setSceneScale(fromSlider(this.value));
            this.updateMessage();
        }

        /** The slider is logarithmic: equal steps double or halve the scale. */
        private static double toSlider(double scale) {
            return Math.log(scale / PlayerSettings.MIN_SCALE) / Math.log(PlayerSettings.MAX_SCALE / PlayerSettings.MIN_SCALE);
        }

        private static double fromSlider(double value) {
            return PlayerSettings.MIN_SCALE * Math.pow(PlayerSettings.MAX_SCALE / PlayerSettings.MIN_SCALE, value);
        }
    }
}
