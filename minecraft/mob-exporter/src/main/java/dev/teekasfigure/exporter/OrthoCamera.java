package dev.teekasfigure.exporter;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.util.Window;
import net.minecraft.util.math.Vec3d;
import org.joml.Matrix4f;

public final class OrthoCamera {
    public static boolean enabled = true;
    /** Half the visible span over the canvas span: a 5% margin around the stage. */
    private static final float HALF_SPAN = 0.525F;

    public OrthoCamera() {
    }

    /** The canvas size in framebuffer pixels (even), or null unless an orthographic scene is shown. */
    public static int[] canvasPixels(int width, int height) {
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        if (!enabled || status == null || status.view() == null) {
            return null;
        }
        WorldVideoPlayer.View v = status.view();
        double aspect = (double)width / Math.max(1, height);
        double half = Math.max(v.height(), v.width() / aspect) * HALF_SPAN;
        int w = (int)Math.min(width, Math.round(width * v.width() / (2.0 * half * aspect))) & ~1;
        int h = (int)Math.min(height, Math.round(height * v.height() / (2.0 * half))) & ~1;
        return w > 0 && h > 0 ? new int[]{w, h} : null;
    }

    public static boolean active() {
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        return status != null && status.view() != null;
    }

    public static float farPlane() {
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        return status != null && status.view() != null ? farPlane(status.view()) : 512.0F;
    }

    private static float farPlane(WorldVideoPlayer.View v) {
        MinecraftClient client = MinecraftClient.getInstance();
        Vec3d camera = client.gameRenderer.getCamera().getPos();
        return (float)Math.min(
            2.0E7,
            Math.max(
                512.0,
                camera.distanceTo(new Vec3d(v.centerX(), v.centerY(), v.centerZ()))
                    + Math.max(v.topY() - v.baseY(), Math.max(v.physicalWidth(), v.physicalHeight()))
                    + 256.0
            )
        );
    }

    public static Matrix4f projection(double fov) {
        WorldVideoPlayer.Status status = WorldVideoPlayer.status;
        if (status != null && status.view() != null) {
            WorldVideoPlayer.View v = status.view();
            Window window = MinecraftClient.getInstance().getWindow();
            float aspect = (float)window.getFramebufferWidth() / (float)Math.max(1, window.getFramebufferHeight());
            if (!enabled) {
                return new Matrix4f().perspective((float)Math.toRadians(fov), aspect, 0.05F, farPlane(v));
            } else {
                float half = (float)Math.max(v.height(), v.width() / (double)aspect) * HALF_SPAN;
                return new Matrix4f().setOrtho(-half * aspect, half * aspect, -half, half, 0.05F, farPlane(v));
            }
        } else {
            return null;
        }
    }
}
