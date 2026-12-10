package dev.teekasfigure.exporter;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

public final class SceneTimeline implements AutoCloseable {
    public final Path folder;
    public final String sourceName;
    public final double fps;
    public final double width;
    public final double height;
    public final long count;
    public final SceneTimeline.Brush[] brushes;
    public final int peakMobs;
    public final double pixelsPerBlock;
    public final double maxStackHeight;
    public final boolean perspectiveCompensated;
    public final boolean frontView;
    public final double perspectiveDistance;
    public final double perspectiveBaseFactor;
    public final double physicalWidth;
    public final double physicalHeight;
    public final int interpolationStride;
    private final double sourceFps;
    private final long sourceCount;
    private final AtomicBoolean cancelled;
    private BufferedReader reader;
    /** Schema 2: zlib frame records in {@code frames.bin}; schema 1: JSON lines. */
    private final boolean binaryFrames;
    private DataInputStream binaryReader;
    private long nextIndex;
    private SceneTimeline.Frame current;
    private Path playbackCache;
    private RandomAccessFile playbackReader;
    private long[] offsets;
    private final char[] textBuffer = new char[8192];
    private int textCursor;
    private int textLength;
    private final LayerPacker.Footprint[] footprints;
    public static final double MAX_WORLD_SCALE = 32.0;
    /** Tallest top-view stack of layers in blocks; the stage starts at Y 2048. */
    private static final double MAX_STACK_HEIGHT = 2048.0;

    public SceneTimeline(Path manifestPath, long budget, AtomicBoolean cancelled, AtomicInteger progress) throws IOException {
        this(manifestPath, budget, cancelled, progress, 1.0, false, 70.0, 1.7777777777777777);
    }

    public SceneTimeline(Path manifestPath, long budget, AtomicBoolean cancelled, AtomicInteger progress, double requestedWorldScale) throws IOException {
        this(manifestPath, budget, cancelled, progress, requestedWorldScale, false, 70.0, 1.7777777777777777);
    }

    public SceneTimeline(
        Path manifestPath,
        long budget,
        AtomicBoolean cancelled,
        AtomicInteger progress,
        double requestedWorldScale,
        boolean perspectiveCompensated,
        double cameraFov,
        double cameraAspect
    ) throws IOException {
        this.cancelled = cancelled;
        this.perspectiveCompensated = perspectiveCompensated;
        if (!Double.isFinite(requestedWorldScale) || requestedWorldScale < 0.25 || requestedWorldScale > MAX_WORLD_SCALE) {
            throw new IOException("Scene scale must be between 0.25x and 32x");
        } else if (Double.isFinite(cameraFov)
            && !(cameraFov < 20.0)
            && !(cameraFov > 150.0)
            && Double.isFinite(cameraAspect)
            && !(cameraAspect < 0.25)
            && !(cameraAspect > 4.0)) {
            this.folder = manifestPath.toAbsolutePath().getParent();
            JsonObject root = readObject(manifestPath, 4194304);
            int schema = root.get("schema_version").getAsInt();
            this.binaryFrames = schema == 2;
            if ((schema == 1 || schema == 2) && root.get("complete").getAsBoolean()) {
                this.sourceName = root.has("source_name") && root.get("source_name").isJsonPrimitive() ? root.get("source_name").getAsString() : "";
                JsonArray dimensions = root.getAsJsonArray("canvas_px");
                this.width = positive(dimensions.get(0));
                this.height = positive(dimensions.get(1));
                this.sourceFps = positive(root.get("fps"));
                this.sourceCount = root.get("frame_count").getAsLong();
                if (this.sourceCount <= 0L) {
                    throw new IOException("Scene has no frames");
                } else {
                    int interpolationSteps = 0;
                    boolean video = root.has("is_video") && root.get("is_video").getAsBoolean();
                    if (video && root.has("settings") && root.get("settings").isJsonObject()) {
                        JsonElement configured = root.getAsJsonObject("settings").get("interpolation_steps");
                        if (configured != null && configured.isJsonPrimitive() && configured.getAsJsonPrimitive().isNumber()) {
                            long value = configured.getAsLong();
                            if (value < 0L || value > 1000L) {
                                throw new IOException("Interpolation step count exceeds playback safety limit");
                            }

                            interpolationSteps = (int)value;
                        }
                    }

                    this.interpolationStride = interpolationSteps + 1;
                    this.fps = this.sourceFps / (double)this.interpolationStride;
                    this.count = (this.sourceCount - 1L) / (long)this.interpolationStride + 1L;
                    Runtime runtime = Runtime.getRuntime();
                    long availableHeap = runtime.maxMemory() - runtime.totalMemory() + runtime.freeMemory();
                    if (this.count < 2147483647L && this.count <= availableHeap / 64L) {
                        this.brushes = new SceneTimeline.Brush[root.getAsJsonArray("brushes").size()];
                        this.footprints = new LayerPacker.Footprint[this.brushes.length];
                        Arrays.fill(this.footprints, LayerPacker.Footprint.solid());

                        for (JsonElement element : root.getAsJsonArray("brushes")) {
                            JsonObject row = element.getAsJsonObject();
                            if (row.has("texture")) {
                                int index = row.get("index").getAsInt();
                                if (index < 0 || index >= this.brushes.length) {
                                    throw new IOException("Invalid texture index");
                                }

                                Path texture = this.folder.resolve(row.get("texture").getAsString()).normalize();
                                if (!texture.startsWith(this.folder)) {
                                    throw new IOException("Brush texture is outside the scene folder");
                                }

                                if (cancelled.get()) {
                                    throw new IOException("Cancelled");
                                }

                                this.footprints[index] = LayerPacker.Footprint.read(texture);
                            }
                        }

                        JsonArray mappings = JsonParser.parseString(readText(this.folder.resolve("minecraft_mapping.json"), 4194304)).getAsJsonArray();
                        Boolean detectedFront = null;

                        for (JsonElement elementx : mappings) {
                            JsonObject row = elementx.getAsJsonObject();
                            int indexx = row.get("brush_index").getAsInt();
                            if (indexx < 0 || indexx >= this.brushes.length || this.brushes[indexx] != null) {
                                throw new IOException("Invalid brush index");
                            }

                            if (row.get("entity_type") != null && !row.get("entity_type").isJsonNull()) {
                                String type = row.get("entity_type").getAsString();
                                if (!type.matches("[a-z0-9_.-]+:[a-z0-9_./-]+")) {
                                    throw new IOException("Invalid entity type");
                                }

                                String captureView = row.has("capture_view") ? row.get("capture_view").getAsString() : "top";
                                if (!captureView.equals("top") && !captureView.equals("front")) {
                                    throw new IOException("Unknown mob capture view: " + captureView);
                                }

                                boolean front = captureView.equals("front");
                                if (detectedFront != null && detectedFront != front) {
                                    throw new IOException("A scene cannot mix top-view and front-view mob brushes");
                                }

                                detectedFront = front;
                                JsonArray size = row.getAsJsonArray("reference_size_blocks");
                                double span = positive(size.get(0));
                                if (Math.abs(positive(size.get(1)) - span) > span * 0.001) {
                                    throw new IOException("Mob capture scale must be uniform");
                                }

                                JsonArray pivot = row.getAsJsonArray("pivot_blocks");
                                JsonObject variant = row.has("variant") && row.get("variant").isJsonObject() ? row.getAsJsonObject("variant") : new JsonObject();
                                this.brushes[indexx] = new SceneTimeline.Brush(
                                    type,
                                    span,
                                    value(row.get("yaw_offset_degrees")),
                                    positive(row.get("depth_blocks")),
                                    row.has("min_depth_blocks") ? value(row.get("min_depth_blocks")) : 0.0,
                                    value(pivot.get(0)),
                                    value(pivot.get(1)),
                                    value(pivot.get(2)),
                                    row.has("pose") ? row.get("pose").getAsString() : "",
                                    variant.has("color") ? variant.get("color").getAsString() : "",
                                    variant.has("pattern") ? variant.get("pattern").getAsString() : "",
                                    variant.has("variant") ? variant.get("variant").getAsString() : ""
                                );
                            }
                        }

                        this.frontView = Boolean.TRUE.equals(detectedFront);
                        int peak = 0;
                        double peakDepthPixels = 0.0;
                        double maxScaleNumerator = 0.0;
                        this.offsets = new long[(int)this.count + 1];
                        this.playbackCache = Files.createTempFile("teekasfigure-playback-", ".bin");

                        try {
                            this.open();

                            try (DataOutputStream cache = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(this.playbackCache)))) {
                                long kept = 0L;

                                for (long i = 0L; i < this.sourceCount; i++) {
                                    boolean keyframe = i % (long)this.interpolationStride == 0L;
                                    SceneTimeline.Frame frame = this.readFrame(keyframe, kept);
                                    if (frame == null) {
                                        throw new IOException("Truncated timeline");
                                    }

                                    progress.set((int)Math.min(2147483647L, i + 1L));
                                    if (keyframe) {
                                        peak = Math.max(peak, frame.shapes.size());
                                        if ((long)peak > budget) {
                                            throw new IOException("Mobs: " + peak + "; replay budget: " + budget + ". Increase the budget to try this scene.");
                                        }

                                        for (SceneTimeline.Shape shape : frame.shapes) {
                                            SceneTimeline.Brush brush = this.brushes[shape.brush];
                                            double numerator = shape.size / brush.span;
                                            maxScaleNumerator = Math.max(maxScaleNumerator, numerator);
                                        }

                                        peakDepthPixels = Math.max(peakDepthPixels, frame.height());
                                        long bytes = 20L + 56L * (long)frame.shapes().size();
                                        if (Files.getFileStore(this.playbackCache).getUsableSpace() < bytes + 268435456L) {
                                            throw new IOException("Not enough temporary disk space for playback cache");
                                        }

                                        this.offsets[(int)kept + 1] = Math.addExact(this.offsets[(int)kept], bytes);
                                        cache.writeLong(frame.index());
                                        cache.writeInt(frame.shapes().size());
                                        cache.writeDouble(frame.height());

                                        for (int j = 0; j < frame.shapes().size(); j++) {
                                            SceneTimeline.Shape shape = frame.shapes().get(j);
                                            cache.writeLong(shape.id());
                                            cache.writeInt(shape.brush());
                                            cache.writeDouble(shape.x());
                                            cache.writeDouble(shape.y());
                                            cache.writeDouble(shape.size());
                                            cache.writeDouble(shape.rotation());
                                            cache.writeDouble(frame.bottoms()[j]);
                                            cache.writeInt(shape.dyes());
                                        }

                                        kept++;
                                    }
                                }

                                if (kept != this.count) {
                                    throw new IOException("Incorrect keyframe count");
                                }

                                if (this.readFrame(false, -1L) != null) {
                                    throw new IOException("Extra frames beyond manifest count");
                                }
                            } finally {
                                this.closeFrames();
                            }

                            this.peakMobs = peak;
                            double var61 = Math.max(
                                8.0, Math.max(Math.max(this.width, this.height) / 80.0, Math.max(maxScaleNumerator / 8.0, peakDepthPixels / 128.0))
                            );
                            double var63 = Math.max(this.width / (2.0 * cameraAspect), this.height / 2.0) / Math.tan(Math.toRadians(cameraFov) / 2.0) * 1.1;
                            double farFactor = perspectiveCompensated ? 1.0 + peakDepthPixels / var63 : 1.0;
                            if (Double.isFinite(farFactor) && !(farFactor > 1000000.0)) {
                                this.pixelsPerBlock = Math.max(
                                    var61 / requestedWorldScale,
                                    Math.max(
                                        this.frontView ? (var63 + peakDepthPixels) / 112.0 : 1.0,
                                        Math.max(
                                            Math.max(this.width, this.height) * farFactor / 192.0,
                                            Math.max(maxScaleNumerator * farFactor / Participant.MAX_SCALE, peakDepthPixels / (this.frontView ? 96.0 : MAX_STACK_HEIGHT))
                                        )
                                    )
                                );
                                this.maxStackHeight = peakDepthPixels / this.pixelsPerBlock;
                                this.perspectiveDistance = perspectiveCompensated ? var63 / this.pixelsPerBlock : 0.0;
                                this.perspectiveBaseFactor = farFactor;
                                this.physicalWidth = this.width / this.pixelsPerBlock * farFactor;
                                this.physicalHeight = this.height / this.pixelsPerBlock * farFactor;
                                if (Double.isFinite(this.pixelsPerBlock)
                                    && Double.isFinite(this.maxStackHeight)
                                    && !(this.maxStackHeight > MAX_STACK_HEIGHT)
                                    && Double.isFinite(this.physicalWidth)
                                    && Double.isFinite(this.physicalHeight)
                                    && !(this.physicalWidth > 192.001)
                                    && !(this.physicalHeight > 192.001)
                                    && (!perspectiveCompensated || !(this.perspectiveDistance < 0.25))) {
                                    long estimatedBytes = (long)peak * 96L * 1024L + 67108864L;
                                    if ((double)estimatedBytes > (double)(runtime.maxMemory() - runtime.totalMemory() + runtime.freeMemory()) * 0.65) {
                                        throw new IOException(
                                            "Not enough Java heap for " + peak + " world mobs. Reduce scene size or increase Minecraft memory."
                                        );
                                    } else {
                                        this.playbackReader = new RandomAccessFile(this.playbackCache.toFile(), "r");
                                        this.current = this.readCached(0L);
                                    }
                                } else {
                                    throw new IOException("Scene is too deep for a safe perspective-compensated world stage");
                                }
                            } else {
                                throw new IOException("Scene has too much layer depth for safe perspective compensation");
                            }
                        } catch (RuntimeException | Error | IOException var49) {
                            if (this.playbackReader != null) {
                                try {
                                    this.playbackReader.close();
                                } catch (IOException var45) {
                                }
                            }

                            Files.deleteIfExists(this.playbackCache);
                            throw var49;
                        }
                    } else {
                        throw new IOException("Timeline index exceeds safe Java memory budget");
                    }
                }
            } else {
                throw new IOException("Scene must be complete, schema version 1 or 2");
            }
        } else {
            throw new IOException("Invalid camera field of view or window aspect ratio");
        }
    }

    public synchronized SceneTimeline.Frame advanceTo(long index) throws IOException {
        if (this.cancelled.get()) {
            throw new IOException("Cancelled");
        } else {
            index = Math.max(0L, Math.min(this.count - 1L, index));
            if (index != this.current.index()) {
                this.current = this.readCached(index);
            }

            return this.current;
        }
    }

    private SceneTimeline.Frame readCached(long index) throws IOException {
        if (this.cancelled.get()) {
            throw new IOException("Cancelled");
        } else {
            int bytes = Math.toIntExact(this.offsets[(int)index + 1] - this.offsets[(int)index]);
            byte[] data = new byte[bytes];
            this.playbackReader.seek(this.offsets[(int)index]);
            this.playbackReader.readFully(data);

            SceneTimeline.Frame var16;
            try (DataInputStream input = new DataInputStream(new ByteArrayInputStream(data))) {
                long frameIndex = input.readLong();
                int size = input.readInt();
                double height = input.readDouble();
                ArrayList<SceneTimeline.Shape> shapes = new ArrayList<>(size);
                double[] bottoms = new double[size];

                for (int i = 0; i < size; i++) {
                    if ((i & 0xFF) == 0 && this.cancelled.get()) {
                        throw new IOException("Cancelled");
                    }

                    long id = input.readLong();
                    int brush = input.readInt();
                    double x = input.readDouble();
                    double y = input.readDouble();
                    double shapeSize = input.readDouble();
                    double rotation = input.readDouble();
                    bottoms[i] = input.readDouble();
                    shapes.add(new SceneTimeline.Shape(id, brush, x, y, shapeSize, rotation, input.readInt()));
                }

                var16 = new SceneTimeline.Frame(frameIndex, List.copyOf(shapes), bottoms, height);
            }

            return var16;
        }
    }

    private void open() throws IOException {
        this.nextIndex = 0L;
        if (this.binaryFrames) {
            this.binaryReader = new DataInputStream(new BufferedInputStream(Files.newInputStream(this.folder.resolve(FRAMES_BIN)), 1 << 16));
            byte[] header = new byte[HEADER.length];
            this.binaryReader.readFully(header);
            if (!Arrays.equals(header, HEADER)) {
                throw new IOException("Unknown frames.bin header");
            }
        } else {
            this.reader = Files.newBufferedReader(this.folder.resolve("frames.jsonl"));
            this.textCursor = this.textLength = 0;
        }
    }

    private void closeFrames() throws IOException {
        try {
            if (this.reader != null) {
                this.reader.close();
            }
            if (this.binaryReader != null) {
                this.binaryReader.close();
            }
        } finally {
            this.reader = null;
            this.binaryReader = null;
        }
    }

    static final String FRAMES_BIN = "frames.bin";
    static final byte[] HEADER = {'T', 'K', 'F', 'S', 2, 0, 0, 0};
    private static final int SHAPE_BYTES = 42;
    /** {@code DyeColor.getEntityColor()} of Minecraft 1.21.1, in {@code DyeColor} order. */
    private static final int[] DYES = {
        0xF9FFFE, 0xF9801D, 0xC74EBD, 0x3AB3DA, 0xFED83D, 0x80C71F, 0xF38BAA, 0x474F52,
        0x9D9D97, 0x169C9C, 0x8932B8, 0x3C44AA, 0x835432, 0x5E7C16, 0xB02E26, 0x1D1D21
    };

    /** The next decompressed record of {@code input}, or null at its end. */
    static ByteBuffer readRecord(DataInputStream input) throws IOException {
        int length;
        try {
            length = Integer.reverseBytes(input.readInt());
        } catch (EOFException end) {
            return null;
        }
        if (length < 0 || length > 1 << 30) {
            throw new IOException("Corrupt frame record");
        }
        byte[] packed = new byte[length];
        input.readFully(packed);
        Inflater inflater = new Inflater();
        try {
            inflater.setInput(packed);
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream(length * 3);
            byte[] chunk = new byte[1 << 16];
            while (!inflater.finished()) {
                int n = inflater.inflate(chunk);
                if (n == 0 && (inflater.needsInput() || inflater.needsDictionary())) {
                    throw new IOException("Truncated frame record");
                }
                if (out.size() + n > 1 << 30) {
                    throw new IOException("Frame exceeds safe decoder memory");
                }
                out.write(chunk, 0, n);
            }
            ByteBuffer raw = ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
            if (raw.remaining() < 12) {
                throw new IOException("Corrupt frame record");
            }
            long count = Integer.toUnsignedLong(raw.getInt(8));
            if (raw.remaining() != 12 + count * SHAPE_BYTES) {
                throw new IOException("Frame record length disagrees with its shape count");
            }
            return raw;
        } catch (DataFormatException e) {
            throw new IOException("Corrupt frame record", e);
        } finally {
            inflater.end();
        }
    }

    private static int dyeId(int rgb) throws IOException {
        for (int i = 0; i < DYES.length; i++) {
            if (DYES[i] == rgb) {
                return i;
            }
        }
        throw new IOException("Unknown dye color");
    }

    /** A binary shape's {@code body | pattern << 4} dye ids, or -1 when it is not two-tone. */
    private static int binaryDyes(ByteBuffer raw, int at) throws IOException {
        if (raw.get(at + 10) != 2) {
            return -1;
        }
        int body = (raw.get(at + 30) & 0xFF) << 16 | (raw.get(at + 31) & 0xFF) << 8 | raw.get(at + 32) & 0xFF;
        int pattern = (raw.get(at + 33) & 0xFF) << 16 | (raw.get(at + 34) & 0xFF) << 8 | raw.get(at + 35) & 0xFF;
        return dyeId(body) | dyeId(pattern) << 4;
    }

    /**
     * Brush index and dyes ({@code body | pattern << 4}, or -1) of every shape in frame {@code frame}
     * of the scene, in either schema.
     */
    public static List<int[]> rawShapes(Path manifestPath, long frame) throws IOException {
        Path folder = manifestPath.toAbsolutePath().getParent();
        ArrayList<int[]> result = new ArrayList<>();
        if (readObject(manifestPath, 4194304).get("schema_version").getAsInt() == 2) {
            try (DataInputStream input = new DataInputStream(new BufferedInputStream(Files.newInputStream(folder.resolve(FRAMES_BIN))))) {
                input.readFully(new byte[HEADER.length]);
                ByteBuffer raw = null;
                for (long i = 0; i <= frame; i++) {
                    raw = readRecord(input);
                    if (raw == null) {
                        throw new IOException("Frame " + frame + " is missing");
                    }
                }
                int count = raw.getInt(8);
                for (int i = 0; i < count; i++) {
                    int at = 12 + i * SHAPE_BYTES;
                    result.add(new int[] {raw.getShort(at + 8) & 0xFFFF, binaryDyes(raw, at)});
                }
            }
        } else {
            JsonObject root = JsonParser.parseString(Files.readAllLines(folder.resolve("frames.jsonl")).get((int)frame)).getAsJsonObject();
            for (JsonElement element : root.getAsJsonArray("shapes")) {
                JsonObject shape = element.getAsJsonObject();
                result.add(new int[] {shape.get("brush_index").getAsInt(), dyes(shape)});
            }
        }
        return result;
    }

    private SceneTimeline.Frame readBinaryFrame(boolean decodeShapes, long playbackIndex) throws IOException {
        ByteBuffer raw = readRecord(this.binaryReader);
        if (raw == null) {
            return null;
        }
        long index = raw.getLong(0);
        if (index != this.nextIndex++) {
            throw new IOException("Non-contiguous frame index");
        } else if (!decodeShapes) {
            return new SceneTimeline.Frame(playbackIndex, List.of(), new double[0], 0.0);
        }
        int count = raw.getInt(8);
        ArrayList<SceneTimeline.Shape> result = new ArrayList<>(count);
        HashSet<Long> ids = new HashSet<>();
        for (int i = 0; i < count; i++) {
            if ((i & 0xFF) == 0 && this.cancelled.get()) {
                throw new IOException("Cancelled");
            }
            int at = 12 + i * SHAPE_BYTES;
            int kind = raw.get(at + 10);
            this.addShape(
                result,
                ids,
                raw.getLong(at),
                raw.getShort(at + 8) & 0xFFFF,
                kind == 1 || kind == 2,
                (raw.get(at + 29) & 0xFF) / 255.0,
                (raw.getShort(at + 36) & 0xFFFF) / 65536.0,
                (raw.getShort(at + 38) & 0xFFFF) / 1000.0,
                (raw.getShort(at + 40) & 0xFFFF) / 1000.0,
                raw.getInt(at + 19) / 64.0,
                raw.getInt(at + 23) / 64.0,
                raw.getInt(at + 11) / 64.0,
                raw.getInt(at + 15) / 64.0,
                (raw.getShort(at + 27) & 0xFFFF) / 65536.0 * Math.PI * 2,
                binaryDyes(raw, at)
            );
        }
        List<SceneTimeline.Shape> shapes = List.copyOf(result);
        LayerPacker.Layout layout = LayerPacker.pack(shapes, this.brushes, this.footprints, this.width, this.height, this.cancelled);
        return new SceneTimeline.Frame(playbackIndex, shapes, layout.bottoms(), layout.height());
    }

    /** Validates one shape for real-mob playback and adds it. */
    private void addShape(
        ArrayList<SceneTimeline.Shape> result, HashSet<Long> ids, long id, int brush, boolean original, double opacity, double hue,
        double saturation, double brightness, double sx, double sy, double x, double y, double rotation, int dyes
    ) throws IOException {
        if (id < 0L || !ids.add(id) || brush < 0 || brush >= this.brushes.length || this.brushes[brush] == null) {
            throw new IOException("Invalid ID or missing automatic mob mapping");
        }
        // Hue is a fraction of a turn: 0 and 1 are the same unchanged hue.
        double hueShift = Math.abs(Math.IEEEremainder(hue, 1.0));
        if (!original || Math.abs(opacity - 1.0) > 1.0E-4 || hueShift > 1.0E-4 || Math.abs(saturation - 1.0) > 1.0E-4
            || Math.abs(brightness - 1.0) > 1.0E-4) {
            throw new IOException("Evolved keyframes require real-mob settings: original colors, unchanged HSV and full opacity");
        }
        if (!(sx > 0.0) || !(sy > 0.0) || !Double.isFinite(sx) || !Double.isFinite(sy)) {
            throw new IOException("Expected positive value");
        }
        if (Math.abs(sx - sy) > sx * 0.001) {
            throw new IOException("Mobs require uniform scaling");
        }
        if (x < 0.0 || y < 0.0 || x > this.width || y > this.height) {
            throw new IOException("Placement is outside canvas");
        }
        if (this.frontView && Math.abs(Math.IEEEremainder(rotation, Math.PI * 2)) > 1.0E-4) {
            throw new IOException("Front-view mob scenes require rotation disabled in TeekasFigure");
        }
        result.add(new SceneTimeline.Shape(id, brush, x, y, sx, this.frontView ? 0.0 : rotation, dyes));
    }

    private SceneTimeline.Frame readFrame(boolean decodeShapes, long playbackIndex) throws IOException {
        if (this.cancelled.get()) {
            throw new IOException("Cancelled");
        } else if (this.binaryFrames) {
            return this.readBinaryFrame(decodeShapes, playbackIndex);
        } else {
            StringBuilder line = new StringBuilder();
            boolean end = false;

            while (!end) {
                if (this.cancelled.get()) {
                    throw new IOException("Cancelled");
                }

                if (this.textCursor == this.textLength) {
                    this.textLength = this.reader.read(this.textBuffer);
                    this.textCursor = 0;
                    if (this.textLength < 0) {
                        if (line.isEmpty()) {
                            return null;
                        }

                        throw new IOException("Incomplete frame line");
                    }
                }

                int start = this.textCursor;

                while (this.textCursor < this.textLength && this.textBuffer[this.textCursor] != '\n') {
                    this.textCursor++;
                }

                int bytes = this.textCursor - start;
                if (line.length() + bytes > 33554432) {
                    throw new IOException("Frame exceeds safe decoder memory");
                }

                line.append(this.textBuffer, start, bytes);
                if (this.textCursor < this.textLength) {
                    this.textCursor++;
                    end = true;
                }
            }

            JsonObject root = JsonParser.parseString(line.toString()).getAsJsonObject();
            long index = root.get("frame_index").getAsLong();
            if (index != this.nextIndex++) {
                throw new IOException("Non-contiguous frame index");
            } else if (Math.abs(value(root.get("time_seconds")) - (double)index / this.sourceFps) > 1.0E-6) {
                throw new IOException("Invalid frame timestamp");
            } else if (!decodeShapes) {
                return new SceneTimeline.Frame(playbackIndex, List.of(), new double[0], 0.0);
            } else {
                ArrayList<SceneTimeline.Shape> result = new ArrayList<>();
                HashSet<Long> ids = new HashSet<>();

                for (JsonElement element : root.getAsJsonArray("shapes")) {
                    JsonObject p = element.getAsJsonObject();
                    JsonArray size = p.getAsJsonArray("size_px");
                    JsonArray pos = p.getAsJsonArray("center_px");
                    this.addShape(
                        result,
                        ids,
                        p.get("id").getAsLong(),
                        p.get("brush_index").getAsInt(),
                        p.get("original_colors").getAsBoolean(),
                        value(p.get("opacity")),
                        value(p.get("hue_turns")),
                        value(p.get("saturation")),
                        value(p.get("brightness")),
                        positive(size.get(0)),
                        positive(size.get(1)),
                        value(pos.get(0)),
                        value(pos.get(1)),
                        value(p.get("rotation_radians")),
                        dyes(p)
                    );
                }

                List<SceneTimeline.Shape> shapes = List.copyOf(result);
                LayerPacker.Layout layout = LayerPacker.pack(shapes, this.brushes, this.footprints, this.width, this.height, this.cancelled);
                return new SceneTimeline.Frame(playbackIndex, shapes, layout.bottoms(), layout.height());
            }
        }
    }

    private static int dyes(JsonObject shape) throws IOException {
        if (!shape.has("dyes")) {
            return -1;
        }

        JsonArray dyes = shape.getAsJsonArray("dyes");
        if (dyes.size() != 2) {
            throw new IOException("Expected a body and a pattern dye");
        }

        int body = dyes.get(0).getAsInt();
        int pattern = dyes.get(1).getAsInt();
        if (body < 0 || body > 15 || pattern < 0 || pattern > 15) {
            throw new IOException("Unknown dye id");
        }

        return body | pattern << 4;
    }

    public static double value(JsonElement p) throws IOException {
        if (p != null && p.isJsonPrimitive() && p.getAsJsonPrimitive().isNumber()) {
            double v = p.getAsDouble();
            if (!Double.isFinite(v)) {
                throw new IOException("Non-finite value");
            } else {
                return v;
            }
        } else {
            throw new IOException("Expected a number");
        }
    }

    public static double positive(JsonElement p) throws IOException {
        double v = value(p);
        if (v <= 0.0) {
            throw new IOException("Expected positive value");
        } else {
            return v;
        }
    }

    private static String readText(Path path, int max) throws IOException {
        if (Files.size(path) > (long)max) {
            throw new IOException("Metadata exceeds safe memory limit");
        } else {
            return Files.readString(path);
        }
    }

    private static JsonObject readObject(Path path, int max) throws IOException {
        return JsonParser.parseString(readText(path, max)).getAsJsonObject();
    }

    public void cancel() {
        this.cancelled.set(true);
    }

    @Override
    public synchronized void close() throws IOException {
        this.cancel();

        try {
            this.closeFrames();
        } finally {
            try {
                if (this.playbackReader != null) {
                    this.playbackReader.close();
                }
            } finally {
                if (this.playbackCache != null) {
                    Files.deleteIfExists(this.playbackCache);
                }
            }
        }
    }

    /**
     * {@code color}, {@code pattern} and {@code variant} name the vanilla dye, tropical fish pattern
     * and natural look the brush was captured with, or are empty.
     */
    public static record Brush(
        String type, double span, double yaw, double depth, double minDepth, double pivotX, double pivotY, double pivotZ, String pose, String color, String pattern,
        String variant
    ) {
    }

    public static record Frame(long index, List<SceneTimeline.Shape> shapes, double[] bottoms, double height) {
    }

    /** {@code dyes}: a two-tone mob's body and pattern dye ids as {@code body | pattern << 4}, or -1. */
    public static record Shape(long id, int brush, double x, double y, double size, double rotation, int dyes) {
    }
}
