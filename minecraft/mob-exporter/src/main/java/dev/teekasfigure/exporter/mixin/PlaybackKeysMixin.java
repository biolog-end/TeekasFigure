package dev.teekasfigure.exporter.mixin;

import dev.teekasfigure.exporter.OrthoCamera;
import dev.teekasfigure.exporter.WorldVideoPlayer;
import net.minecraft.client.Keyboard;
import net.minecraft.client.MinecraftClient;
import net.minecraft.server.integrated.IntegratedServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin({Keyboard.class})
public abstract class PlaybackKeysMixin {
    public PlaybackKeysMixin() {
    }

    @Inject(
        method = {"onKey"},
        at = {@At("TAIL")}
    )
    private void tf$controls(long window, int key, int scanCode, int action, int modifiers, CallbackInfo ci) {
        MinecraftClient client = MinecraftClient.getInstance();
        if (window == client.getWindow().getHandle() && client.currentScreen == null && OrthoCamera.active()) {
            IntegratedServer server = client.getServer();
            if (server != null) {
                if ((modifiers & 14) == 0) {
                    if (action == 1) {
                        if (key == 80) {
                            server.execute(() -> WorldVideoPlayer.pause(server));
                        } else if (key == 82) {
                            server.execute(() -> WorldVideoPlayer.restart(server));
                        } else if (key == 79) {
                            OrthoCamera.enabled = !OrthoCamera.enabled;
                        }
                    }

                    if ((action == 1 || action == 2) && (key == 263 || key == 262)) {
                        int direction = key == 263 ? -1 : 1;
                        boolean oneFrame = (modifiers & 1) != 0;
                        server.execute(() -> {
                            if (oneFrame) {
                                WorldVideoPlayer.seek(server, (long)direction);
                            } else {
                                WorldVideoPlayer.seekSeconds(server, direction);
                            }
                        });
                    }
                }
            }
        }
    }
}
