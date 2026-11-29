package dev.teekasfigure.exporter;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.option.CloudRenderMode;
import net.minecraft.client.option.GameOptions;
import net.minecraft.client.option.ParticlesMode;

public final class ViewProfile {
    private static ViewProfile.Saved saved;

    public ViewProfile() {
    }

    public static void tick(MinecraftClient client) {
        boolean active = client.world != null && OrthoCamera.active();
        if (!active) {
            restore();
        } else if (saved == null) {
            GameOptions o = client.options;
            saved = new ViewProfile.Saved(
                o,
                (CloudRenderMode)o.getCloudRenderMode().getValue(),
                (ParticlesMode)o.getParticles().getValue(),
                (Boolean)o.getEntityShadows().getValue(),
                (Boolean)o.getBobView().getValue(),
                o.hudHidden,
                (Integer)o.getViewDistance().getValue(),
                (Integer)o.getSimulationDistance().getValue(),
                (Integer)o.getMaxFps().getValue(),
                (Boolean)o.getEnableVsync().getValue(),
                o.pauseOnLostFocus
            );
            o.getCloudRenderMode().setValue(CloudRenderMode.OFF);
            o.getParticles().setValue(ParticlesMode.MINIMAL);
            o.getEntityShadows().setValue(false);
            o.getBobView().setValue(false);
            o.hudHidden = true;
            WorldVideoPlayer.Status status = WorldVideoPlayer.status;
            double span = status != null && status.view() != null ? Math.max(status.view().physicalWidth(), status.view().physicalHeight()) : 32.0;
            int neededChunks = Math.clamp((long)((int)Math.ceil(span / 32.0) + 1), 2, 8);
            o.getViewDistance().setValue(neededChunks);
            o.getSimulationDistance().setValue(Math.min(saved.simulation(), 5));
            if (VideoRecorder.isActive()) {
                o.getEnableVsync().setValue(false);
                o.getMaxFps().setValue(Math.max(saved.fps(), 120));
                o.pauseOnLostFocus = false;
            } else {
                o.getMaxFps().setValue(Math.min(saved.fps(), 60));
            }
        }
    }

    public static void restore() {
        ViewProfile.Saved s = saved;
        if (s != null) {
            saved = null;
            GameOptions o = s.options();
            o.getCloudRenderMode().setValue(s.clouds());
            o.getParticles().setValue(s.particles());
            o.getEntityShadows().setValue(s.shadows());
            o.getBobView().setValue(s.bob());
            o.hudHidden = s.hud();
            o.getViewDistance().setValue(s.view());
            o.getSimulationDistance().setValue(s.simulation());
            o.getMaxFps().setValue(s.fps());
            o.getEnableVsync().setValue(s.vsync());
            o.pauseOnLostFocus = s.pauseOnLostFocus();
        }
    }

    private static record Saved(
        GameOptions options,
        CloudRenderMode clouds,
        ParticlesMode particles,
        boolean shadows,
        boolean bob,
        boolean hud,
        int view,
        int simulation,
        int fps,
        boolean vsync,
        boolean pauseOnLostFocus
    ) {
    }
}