package dev.teekasfigure.exporter;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.systems.VertexSorter;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.SimpleFramebuffer;
import net.minecraft.client.render.DiffuseLighting;
import net.minecraft.client.render.VertexConsumerProvider.Immediate;
import net.minecraft.client.render.entity.EntityRenderDispatcher;
import net.minecraft.client.texture.NativeImage;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.entity.LivingEntity;
import net.minecraft.util.math.RotationAxis;
import org.joml.Matrix4f;
import org.joml.Matrix4fStack;
import org.joml.Quaternionf;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;

public final class CaptureRenderer implements AutoCloseable {
    private final MinecraftClient client;
    private final SimpleFramebuffer framebuffer;
    private final int resolution;

    public CaptureRenderer(MinecraftClient client, int resolution) {
        this.client = client;
        this.resolution = resolution;
        this.framebuffer = new SimpleFramebuffer(resolution, resolution, true, MinecraftClient.IS_SYSTEM_MAC);
        this.framebuffer.setClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    }

    public CaptureRenderer.Capture capture(LivingEntity entity) {
        return this.capture(entity, CaptureRenderer.View.TOP);
    }

    public CaptureRenderer.Capture capture(LivingEntity entity, CaptureRenderer.View captureView) {
        double span = Math.max(1.0, (double)Math.max(entity.getWidth(), entity.getHeight())) * 4.0;
        double centerHorizontal = 0.0;
        double centerVertical = captureView == CaptureRenderer.View.TOP ? 0.0 : (double)entity.getHeight() / 2.0;
        NativeImage image = null;
        CaptureRenderer.Bounds bounds = null;

        for (int attempt = 0; attempt < 8; attempt++) {
            if (image != null) {
                image.close();
            }

            image = this.render(entity, span, centerHorizontal, centerVertical, captureView);

            try {
                bounds = this.bounds(image);
            } catch (Throwable var32) {
                image.close();
                throw var32;
            }

            if (!bounds.clipped(this.resolution)) {
                break;
            }

            span *= 2.0;
        }

        if (bounds.clipped(this.resolution)) {
            image.close();
            throw new IllegalStateException("Model does not fit capture");
        } else {
            centerHorizontal += ((double)(bounds.left + bounds.right + 1) / 2.0 / (double)this.resolution - 0.5) * span;
            double verticalPixel = (double)(bounds.top + bounds.bottom + 1) / 2.0 / (double)this.resolution;
            centerVertical += (captureView == CaptureRenderer.View.TOP ? verticalPixel - 0.5 : 0.5 - verticalPixel) * span;
            double fittedSpan = (double)Math.max(bounds.right - bounds.left + 1, bounds.bottom - bounds.top + 1) * span / (double)this.resolution * 1.15;
            image.close();
            image = this.render(entity, fittedSpan, centerHorizontal, centerVertical, captureView);

            try {
                bounds = this.bounds(image);
                if (bounds.clipped(this.resolution)) {
                    throw new IllegalStateException("Fitted model is clipped");
                } else {
                    double measureSpan = span;
                    double centerMeasure = captureView == CaptureRenderer.View.TOP ? (double)entity.getHeight() / 2.0 : 0.0;
                    double minDepth = 0.0;
                    double maxDepth = captureView == CaptureRenderer.View.TOP ? (double)entity.getHeight() : (double)entity.getWidth();
                    int attempt = 0;

                    while (attempt < 8) {
                        CaptureRenderer.View measureView = captureView == CaptureRenderer.View.TOP ? CaptureRenderer.View.FRONT : CaptureRenderer.View.TOP;
                        NativeImage measured = this.render(entity, measureSpan, centerHorizontal, centerMeasure, measureView);

                        label121: {
                            try {
                                CaptureRenderer.Bounds b = this.bounds(measured);
                                if (!b.clipped(this.resolution)) {
                                    if (captureView == CaptureRenderer.View.TOP) {
                                        minDepth = Math.min(0.0, centerMeasure + (0.5 - ((double)b.bottom + 1.0) / (double)this.resolution) * measureSpan)
                                            - 0.05;
                                        maxDepth = Math.max(
                                                (double)entity.getHeight(), centerMeasure + (0.5 - (double)b.top / (double)this.resolution) * measureSpan
                                            )
                                            + 0.15;
                                    } else {
                                        double minZ = centerMeasure + ((double)b.top / (double)this.resolution - 0.5) * measureSpan;
                                        double maxZ = centerMeasure + (((double)b.bottom + 1.0) / (double)this.resolution - 0.5) * measureSpan;
                                        minDepth = -maxZ - 0.05;
                                        maxDepth = -minZ + 0.15;
                                    }
                                    break label121;
                                }
                            } catch (Throwable var33) {
                                if (measured != null) {
                                    try {
                                        measured.close();
                                    } catch (Throwable var31) {
                                        var33.addSuppressed(var31);
                                    }
                                }

                                throw var33;
                            }

                            if (measured != null) {
                                measured.close();
                            }

                            measureSpan *= 2.0;
                            if (attempt == 7) {
                                throw new IllegalStateException("Cannot measure model height");
                            }

                            attempt++;
                            continue;
                        }

                        if (measured != null) {
                            measured.close();
                        }
                        break;
                    }

                    unpremultiply(image);
                    return new CaptureRenderer.Capture(
                        image, centerHorizontal, centerVertical, (minDepth + maxDepth) / 2.0, fittedSpan, minDepth, (maxDepth - minDepth) * 1.1
                    );
                }
            } catch (Throwable var34) {
                image.close();
                throw var34;
            }
        }
    }

    private NativeImage render(LivingEntity entity, double span, double centerX, double centerOther, CaptureRenderer.View viewMode) {
        boolean top = viewMode == CaptureRenderer.View.TOP;
        EntityRenderDispatcher dispatcher = this.client.getEntityRenderDispatcher();
        Immediate vertices = this.client.getBufferBuilders().getEntityVertexConsumers();
        vertices.draw();
        boolean depth = GL11.glIsEnabled(2929);
        boolean blend = GL11.glIsEnabled(3042);
        boolean cull = GL11.glIsEnabled(2884);
        Quaternionf oldRotation = new Quaternionf(dispatcher.getRotation());
        RenderSystem.backupProjectionMatrix();
        Matrix4fStack view = RenderSystem.getModelViewStack();
        view.pushMatrix();
        view.identity();
        RenderSystem.applyModelViewMatrix();

        NativeImage error;
        try {
            this.framebuffer.clear(MinecraftClient.IS_SYSTEM_MAC);
            this.framebuffer.beginWrite(true);
            RenderSystem.setProjectionMatrix(
                new Matrix4f().setOrtho((float)(-span) / 2.0F, (float)span / 2.0F, (float)(-span) / 2.0F, (float)span / 2.0F, -2048.0F, 2048.0F),
                VertexSorter.BY_Z
            );
            RenderSystem.enableDepthTest();
            RenderSystem.enableCull();
            RenderSystem.enableBlend();
            RenderSystem.defaultBlendFunc();
            RenderSystem.setShaderColor(1.0F, 1.0F, 1.0F, 1.0F);
            Vector3f light = top ? new Vector3f(0.0F, 0.0F, 1.0F) : new Vector3f(0.0F, 1.0F, 0.0F);
            RenderSystem.setShaderLights(light, light);
            dispatcher.setRotation(new Quaternionf().rotationX(top ? (float) (-Math.PI / 2) : 0.0F));
            MatrixStack matrices = new MatrixStack();
            if (top) {
                matrices.multiply(RotationAxis.POSITIVE_X.rotationDegrees(90.0F));
                matrices.translate(-centerX, 0.0, -centerOther);
            } else {
                matrices.translate(-centerX, -centerOther, 0.0);
            }

            dispatcher.getRenderer(entity).render(entity, 180.0F, 0.0F, matrices, vertices, 15728880);
            vertices.draw();
            this.framebuffer.beginRead();
            NativeImage image = new NativeImage(this.resolution, this.resolution, false);

            try {
                image.loadFromTextureImage(0, false);
                image.mirrorVertically();
                error = image;
            } catch (Throwable var29) {
                image.close();
                throw var29;
            } finally {
                this.framebuffer.endRead();
            }
        } finally {
            dispatcher.setRotation(oldRotation);
            view.popMatrix();
            RenderSystem.applyModelViewMatrix();
            RenderSystem.restoreProjectionMatrix();
            this.client.getFramebuffer().beginWrite(true);
            RenderSystem.setShaderColor(1.0F, 1.0F, 1.0F, 1.0F);
            if (depth) {
                RenderSystem.enableDepthTest();
            } else {
                RenderSystem.disableDepthTest();
            }

            if (blend) {
                RenderSystem.enableBlend();
            } else {
                RenderSystem.disableBlend();
            }

            if (cull) {
                RenderSystem.enableCull();
            } else {
                RenderSystem.disableCull();
            }

            DiffuseLighting.enableGuiDepthLighting();
        }

        return error;
    }

    private CaptureRenderer.Bounds bounds(NativeImage image) {
        int minX = this.resolution;
        int minY = this.resolution;
        int maxX = -1;
        int maxY = -1;

        for (int y = 0; y < this.resolution; y++) {
            for (int x = 0; x < this.resolution; x++) {
                if (image.getColor(x, y) >>> 24 != 0) {
                    minX = Math.min(minX, x);
                    minY = Math.min(minY, y);
                    maxX = Math.max(maxX, x);
                    maxY = Math.max(maxY, y);
                }
            }
        }

        if (maxX < 0) {
            throw new IllegalStateException("Model rendered no visible pixels");
        } else {
            return new CaptureRenderer.Bounds(minX, minY, maxX, maxY);
        }
    }

    private static void unpremultiply(NativeImage image) {
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                int c = image.getColor(x, y);
                int a = c >>> 24;
                if (a > 0 && a < 255) {
                    int r = Math.min(255, (c & 0xFF) * 255 / a);
                    int g = Math.min(255, (c >>> 8 & 0xFF) * 255 / a);
                    int b = Math.min(255, (c >>> 16 & 0xFF) * 255 / a);
                    image.setColor(x, y, a << 24 | b << 16 | g << 8 | r);
                }
            }
        }
    }

    @Override
    public void close() {
        this.framebuffer.delete();
    }

    private static record Bounds(int left, int top, int right, int bottom) {
        boolean clipped(int size) {
            return this.left < 2 || this.top < 2 || this.right >= size - 2 || this.bottom >= size - 2;
        }
    }

    public static record Capture(
        NativeImage image, double centerHorizontal, double centerVertical, double centerDepth, double span, double minDepth, double depth
    ) {
    }

    public static enum View {
        TOP,
        FRONT;

        private View() {
        }
    }
}
