package dev.teekasfigure.exporter;

import java.util.Locale;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.client.gui.widget.SliderWidget;
import net.minecraft.text.OrderedText;
import net.minecraft.text.Text;

public final class PlayerOptionsScreen extends Screen {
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
            ButtonWidget.builder(UiText.text(this.parent.clearOthers ? "teekasfigure.player.clean_on" : "teekasfigure.player.clean_off"), b -> {
                this.parent.clearOthers = !this.parent.clearOthers;
                b.setMessage(UiText.text(this.parent.clearOthers ? "teekasfigure.player.clean_on" : "teekasfigure.player.clean_off"));
            }).dimensions(left, 50, w, 20).build()
        );
        this.addDrawableChild(new PlayerOptionsScreen.ScaleSlider(left, 76, w));
        this.addDrawableChild(
            ButtonWidget.builder(UiText.text("teekasfigure.export.back"), b -> this.close()).dimensions(left, this.height - 28, w, 20).build()
        );
    }

    public boolean shouldPause() {
        return false;
    }

    public void render(DrawContext context, int mouseX, int mouseY, float delta) {
        super.render(context, mouseX, mouseY, delta);
        context.drawCenteredTextWithShadow(this.textRenderer, this.title, this.width / 2, 20, 16777215);
        int w = Math.min(360, this.width - 24);
        int left = (this.width - w) / 2;
        int lineY = 112 - this.scroll;
        context.enableScissor(left, 108, left + w, this.height - 36);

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
        this.contentHeight = lineY + this.scroll - 112;
        if (this.contentHeight > this.height - 146) {
            context.fill(left + w + 2, 108, left + w + 4, this.height - 36, -10066330);
        }
    }

    public boolean mouseScrolled(double mouseX, double mouseY, double horizontalAmount, double verticalAmount) {
        this.scroll = (int)Math.clamp((double)this.scroll - verticalAmount * 20.0, 0.0, (double)Math.max(0, this.contentHeight - (this.height - 146)));
        return true;
    }

    public void close() {
        this.client.setScreen(this.parent);
    }

    private final class ScaleSlider extends SliderWidget {
        ScaleSlider(int x, int y, int width) {
            super(x, y, width, 20, Text.empty(), (Math.log(PlayerOptionsScreen.this.parent.sceneScale) / Math.log(2.0) + 2.0) / 5.0);
            this.updateMessage();
        }

        protected void updateMessage() {
            this.setMessage(UiText.text("teekasfigure.player.scale", String.format(Locale.ROOT, "%.2f", PlayerOptionsScreen.this.parent.sceneScale)));
        }

        protected void applyValue() {
            PlayerOptionsScreen.this.parent.sceneScale = Math.pow(2.0, this.value * 5.0 - 2.0);
            this.updateMessage();
        }
    }
}
