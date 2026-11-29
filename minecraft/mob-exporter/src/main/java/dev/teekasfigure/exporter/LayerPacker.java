package dev.teekasfigure.exporter;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

public final class LayerPacker {
    private static final int MASK = 64;
    private static final int STRIDE = 65;

    public LayerPacker() {
    }

    public static LayerPacker.Layout pack(
        List<SceneTimeline.Shape> shapes, SceneTimeline.Brush[] brushes, LayerPacker.Footprint[] masks, double width, double height, AtomicBoolean cancelled
    ) throws IOException {
        double cell = Math.max(1.0, Math.max(width, height) / 128.0);
        int columns = (int)Math.ceil(width / cell);
        int rows = (int)Math.ceil(height / cell);
        double[] tops = new double[columns * rows];
        double[] bottoms = new double[shapes.size()];
        int[] covered = new int[tops.length];
        double highest = 0.0;

        for (int i = 0; i < shapes.size(); i++) {
            if (cancelled.get()) {
                throw new IOException("Cancelled");
            }

            SceneTimeline.Shape q = shapes.get(i);
            SceneTimeline.Brush brush = brushes[q.brush()];
            LayerPacker.Footprint mask = masks[q.brush()];
            double cos = Math.cos(q.rotation());
            double sin = Math.sin(q.rotation());
            double extent = q.size() * (Math.abs(cos) + Math.abs(sin)) / 2.0;
            int left = Math.max(0, (int)Math.floor((q.x() - extent) / cell));
            int right = Math.min(columns, (int)Math.ceil((q.x() + extent) / cell));
            int top = Math.max(0, (int)Math.floor((q.y() - extent) / cell));
            int bottom = Math.min(rows, (int)Math.ceil((q.y() + extent) / cell));
            double radius = cell * (Math.abs(cos) + Math.abs(sin)) / 2.0 / q.size();
            double base = 0.0;
            int n = 0;

            for (int y = top; y < bottom; y++) {
                for (int x = left; x < right; x++) {
                    double dx = ((double)x + 0.5) * cell - q.x();
                    double dy = ((double)y + 0.5) * cell - q.y();
                    if (mask.touches((cos * dx + sin * dy) / q.size() + 0.5, (-sin * dx + cos * dy) / q.size() + 0.5, radius)) {
                        int index = y * columns + x;
                        covered[n++] = index;
                        base = Math.max(base, tops[index]);
                    }
                }
            }

            bottoms[i] = base;
            double roof = base + brush.depth() * q.size() / brush.span() + 2.0;

            for (int c = 0; c < n; c++) {
                tops[covered[c]] = roof;
            }

            highest = Math.max(highest, roof);
        }

        return new LayerPacker.Layout(bottoms, highest);
    }

    public static final class Footprint {
        private final int[] sum;

        private Footprint(int[] sum) {
            this.sum = sum;
        }

        public static LayerPacker.Footprint solid() {
            int[] sum = new int[4225];

            for (int y = 1; y <= 64; y++) {
                for (int x = 1; x <= 64; x++) {
                    sum[y * 65 + x] = x * y;
                }
            }

            return new LayerPacker.Footprint(sum);
        }

        public static LayerPacker.Footprint read(Path path) throws IOException {
            if (Files.size(path) > 16777216L) {
                throw new IOException("Brush texture is too large");
            } else {
                boolean[] cells = new boolean[4096];

                try (ImageInputStream input = ImageIO.createImageInputStream(path.toFile())) {
                    if (input == null) {
                        throw new IOException("Cannot read brush texture: " + path);
                    }

                    Iterator<ImageReader> readers = ImageIO.getImageReaders(input);
                    if (!readers.hasNext()) {
                        throw new IOException("Unsupported brush texture");
                    }

                    ImageReader reader = readers.next();

                    try {
                        reader.setInput(input, true, true);
                        int w = reader.getWidth(0);
                        int h = reader.getHeight(0);
                        if (w <= 0 || h <= 0 || w > 2048 || h > 2048) {
                            throw new IOException("Brush dimensions exceed decoder budget");
                        }

                        BufferedImage image = reader.read(0);

                        for (int y = 0; y < h; y++) {
                            for (int x = 0; x < w; x++) {
                                if (image.getRGB(x, y) >>> 24 != 0) {
                                    cells[y * 64 / h * 64 + x * 64 / w] = true;
                                }
                            }
                        }

                        image.flush();
                    } finally {
                        reader.dispose();
                    }
                }

                return fromCells(cells);
            }
        }

        public static LayerPacker.Footprint fromCells(boolean[] cells) {
            if (cells.length != 4096) {
                throw new IllegalArgumentException("Expected 64x64 footprint");
            } else {
                int[] sum = new int[4225];

                for (int y = 0; y < 64; y++) {
                    for (int x = 0; x < 64; x++) {
                        sum[(y + 1) * 65 + x + 1] = (cells[y * 64 + x] ? 1 : 0) + sum[y * 65 + x + 1] + sum[(y + 1) * 65 + x] - sum[y * 65 + x];
                    }
                }

                return new LayerPacker.Footprint(sum);
            }
        }

        boolean touches(double u, double v, double radius) {
            int x0 = Math.max(0, (int)Math.floor((u - radius) * 64.0));
            int y0 = Math.max(0, (int)Math.floor((v - radius) * 64.0));
            int x1 = Math.min(64, (int)Math.ceil((u + radius) * 64.0));
            int y1 = Math.min(64, (int)Math.ceil((v + radius) * 64.0));
            return x0 < x1 && y0 < y1 && this.sum[y1 * 65 + x1] - this.sum[y0 * 65 + x1] - this.sum[y1 * 65 + x0] + this.sum[y0 * 65 + x0] > 0;
        }
    }

    public static record Layout(double[] bottoms, double height) {
    }
}
