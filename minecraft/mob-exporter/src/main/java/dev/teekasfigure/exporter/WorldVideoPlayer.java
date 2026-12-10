package dev.teekasfigure.exporter;

import java.util.ArrayDeque;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import it.unimi.dsi.fastutil.ints.Int2ObjectMap;
import net.minecraft.block.Blocks;
import net.minecraft.entity.Entity;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.decoration.Brightness;
import net.minecraft.entity.decoration.DisplayEntity;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.registry.Registries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ChunkTicketType;
import net.minecraft.server.world.ServerChunkLoadingManager;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.Identifier;
import net.minecraft.util.math.AffineTransformation;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.ChunkPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.GameMode;
import org.joml.Quaternionf;
import org.joml.Vector3f;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public final class WorldVideoPlayer {
    private static final Logger LOG = LoggerFactory.getLogger("TeekasFigure");
    private static final long UPDATE_BUDGET = 4000000L;
    private static final long PLAYBACK_LEAD = 50000000L;
    private static final ExecutorService IO = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "TeekasFigure timeline");
        t.setDaemon(true);
        return t;
    });
    private static final ChunkTicketType<UUID> TICKET = ChunkTicketType.create("teekasfigure", Comparator.comparing(UUID::toString));
    public static volatile WorldVideoPlayer.Status status;
    private static WorldVideoPlayer.Session session;

    public WorldVideoPlayer() {
    }

    public static void start(MinecraftServer server, UUID owner, SceneTimeline scene) {
        start(server, owner, scene, false, 70.0, 1.7777777777777777);
    }

    public static void start(MinecraftServer server, UUID owner, SceneTimeline scene, boolean clearOthers) {
        start(server, owner, scene, clearOthers, 70.0, 1.7777777777777777);
    }

    public static void start(MinecraftServer server, UUID owner, SceneTimeline scene, boolean clearOthers, double cameraFov, double cameraAspect) {
        start(server, owner, scene, clearOthers, cameraFov, cameraAspect, true);
    }

    public static void start(
        MinecraftServer server, UUID owner, SceneTimeline scene, boolean clearOthers, double cameraFov, double cameraAspect, boolean loop
    ) {
        stop(server);
        PlaybackWatchdog.resume();
        WorldVideoPlayer.Session s = null;

        try {
            ServerPlayerEntity player = server.getPlayerManager().getPlayer(owner);
            if (player == null) {
                throw new Exception("Player left the world");
            }

            s = new WorldVideoPlayer.Session(server, player, scene, cameraFov, cameraAspect, loop);
            session = s;
            if (clearOthers) {
                for (ServerWorld world : server.getWorlds()) {
                    for (Entity entity : world.iterateEntities()) {
                        if (!(entity instanceof PlayerEntity)) {
                            s.cleanup.add(entity);
                        }
                    }
                }
            }

            prepare(s, scene.advanceTo(0L), false);
            LOG.info(
                "Starting cached scene: {} keyframes, {} mobs peak, {} fps, interpolation stride {} ignored, stage Y {}; optional entity deletion: {}",
                new Object[]{scene.count, scene.peakMobs, scene.fps, scene.interpolationStride, s.view.baseY, s.cleanup.size()}
            );
            resetCamera(server);
            publish(s, null);
        } catch (Exception var15) {
            LOG.error("Scene start failed", var15);
            if (s != null) {
                stop(server);
            } else {
                PlaybackWatchdog.disarm();

                try {
                    scene.close();
                } catch (Exception var14) {
                }
            }

            status = new WorldVideoPlayer.Status(0L, scene.count, 0, true, false, var15.toString(), null, 0.0, 0L);
        }
    }

    private static void prepare(WorldVideoPlayer.Session s, SceneTimeline.Frame frame, boolean manualSeek) throws Exception {
        WorldVideoPlayer.Placement[] placements = new WorldVideoPlayer.Placement[frame.shapes().size()];
        HashMap<Long, WorldVideoPlayer.Actor> previous = new HashMap<>(s.actors);
        HashMap<EntityType<?>, ArrayDeque<WorldVideoPlayer.Actor>> spare = new HashMap<>();

        for (int i = 0; i < placements.length; i++) {
            WorldVideoPlayer.Placement p = placements[i] = new WorldVideoPlayer.Placement(s, frame, i);
            WorldVideoPlayer.Actor actor = previous.get(p.shape.id());
            if (actor != null && !actor.mob.isRemoved() && actor.mob.getType() == p.type) {
                p.actor = actor;
                previous.remove(p.shape.id());
            }
        }

        for (WorldVideoPlayer.Actor actor : previous.values()) {
            if (!actor.mob.isRemoved()) {
                spare.computeIfAbsent(actor.mob.getType(), k -> new ArrayDeque<>()).add(actor);
            }
        }

        for (WorldVideoPlayer.Placement p : placements) {
            if (p.actor == null) {
                ArrayDeque<WorldVideoPlayer.Actor> pool = spare.get(p.type);
                if (pool != null && !pool.isEmpty()) {
                    p.actor = pool.removeFirst();
                }
            }
        }

        for (ArrayDeque<WorldVideoPlayer.Actor> pool : spare.values()) {
            for (WorldVideoPlayer.Actor actorx : pool) {
                s.retired.add(actorx.mob);
            }
        }

        s.actors.clear();
        s.requiredChunks.clear();
        s.requiredChunks
            .add(
                new ChunkPos(
                    BlockPos.ofFloored(
                        s.view.centerX - s.view.physicalWidth / 2.0, s.view.baseY, s.frontView ? s.view.centerZ : s.view.centerZ - s.view.physicalHeight / 2.0
                    )
                )
            );

        for (WorldVideoPlayer.Placement px : placements) {
            if (px.actor != null) {
                s.actors.put(px.shape.id(), px.actor);
            }

            s.requiredChunks.add(new ChunkPos(BlockPos.ofFloored(px.x, px.y, px.z)));
        }

        if (s.frame != null && !manualSeek && s.scene.count > 1L) {
            s.skipped = s.skipped + Math.max(0L, (frame.index() - s.frame.index() + s.scene.count) % s.scene.count - 1L);
        }

        s.frame = frame;
        s.placements = placements;
        s.applyIndex = 0;
        s.applying = true;
        s.frameStarted = System.nanoTime();
    }

    private static void backdrop(WorldVideoPlayer.Session s) {
        DisplayEntity.BlockDisplayEntity floor = EntityType.BLOCK_DISPLAY.create(s.world);
        if (floor != null) {
            floor.setBlockState(Blocks.BLACK_CONCRETE.getDefaultState());
            floor.setNoGravity(true);
            floor.setViewRange(1024.0F);
            floor.setBrightness(new Brightness(15, 15));
            floor.setCustomName(Text.literal("[TeekasFigure:" + s.key + ":floor:1]"));
            if (s.frontView) {
                floor.setTransformation(
                    new AffineTransformation(
                        new Vector3f(), new Quaternionf(), new Vector3f((float)s.view.physicalWidth, (float)s.view.physicalHeight, 0.1F), new Quaternionf()
                    )
                );
                floor.setPosition(s.view.centerX - s.view.physicalWidth / 2.0, s.view.baseY, s.view.centerZ + 0.2);
            } else {
                floor.setTransformation(
                    new AffineTransformation(
                        new Vector3f(), new Quaternionf(), new Vector3f((float)s.view.physicalWidth, 0.1F, (float)s.view.physicalHeight), new Quaternionf()
                    )
                );
                floor.setPosition(s.view.centerX - s.view.physicalWidth / 2.0, s.view.baseY - 0.2, s.view.centerZ - s.view.physicalHeight / 2.0);
            }

            s.world.spawnEntity(floor);
            s.backdrop = floor;
        }
    }

    public static void resetCamera(MinecraftServer server) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            ServerPlayerEntity player = server.getPlayerManager().getPlayer(s.owner);
            if (player != null) {
                player.changeGameMode(GameMode.CREATIVE);
                double halfVisible = Math.max(s.view.height / 2.0, s.view.width / (2.0 * s.cameraAspect));
                double distance = s.perspectiveCompensated
                    ? s.referenceDistance
                    : Math.max(16.0, halfVisible / Math.tan(Math.toRadians(s.cameraFov) / 2.0) * 1.1 + 2.0);
                if (s.frontView) {
                    player.teleport(s.world, s.view.centerX, s.view.centerY, s.view.centerZ - s.scene.maxStackHeight - distance, 0.0F, 0.0F);
                } else {
                    player.teleport(s.world, s.view.centerX, s.view.topY + distance, s.view.centerZ, 180.0F, 90.0F);
                }

                player.getAbilities().flying = true;
                player.setVelocity(Vec3d.ZERO);
                player.sendAbilitiesUpdate();
            }
        }
    }

    public static void resetCamera(MinecraftServer server, double fov, double aspect) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            s.cameraFov = safeFov(fov);
            s.cameraAspect = safeAspect(aspect);
            resetCamera(server);
        }
    }

    private static double safeFov(double fov) {
        return Double.isFinite(fov) ? Math.clamp(fov, 20.0, 150.0) : 70.0;
    }

    private static double safeAspect(double aspect) {
        return Double.isFinite(aspect) ? Math.clamp(aspect, 0.25, 4.0) : 1.7777777777777777;
    }

    public static void setLoop(MinecraftServer server, boolean loop) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server && s.loop != loop) {
            if (!loop && s.playbackStart != 0L && s.scene.count > 1L && s.frame != null) {
                long now = System.nanoTime();
                // Re-anchor inside the current pass so elapsed time from prior loops never jumps straight to the end.
                s.anchorFrame = s.requestedFrame >= 0L ? s.requestedFrame : s.frame.index();
                s.playbackStart = now;
                if (s.paused) {
                    s.pausedAt = now;
                }

                if (s.requestedFrame < 0L && s.frame.index() == s.scene.count - 1L) {
                    s.next = null;
                }
            }

            s.loop = loop;
        }
    }

    public static void pause(MinecraftServer server) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            long now = System.nanoTime();
            s.paused = !s.paused;
            if (!s.paused
                && s.playbackStart != 0L
                && s.frame != null
                && Schedule.shouldRestartOnResume(s.frame.index(), s.requestedFrame, s.applying, s.scene.count, s.loop)) {
                seekTo(s, 0L);
                publish(s, null);
                return;
            }

            if (s.playbackStart != 0L) {
                if (s.paused) {
                    s.pausedAt = now;
                } else {
                    s.playbackStart = s.playbackStart + (now - s.pausedAt);
                    s.pausedAt = 0L;
                }
            }

            s.sampleStarted = now;
            s.completedSample = 0;
            s.actualFps = 0.0;
            publish(s, null);
        }
    }

    public static void restart(MinecraftServer server) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            s.paused = false;
            seekTo(s, 0L);
            publish(s, null);
        }
    }

    public static void seek(MinecraftServer server, long frameDelta) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server && s.scene.count > 1L) {
            long current = s.requestedFrame >= 0L ? s.requestedFrame : s.desired(System.nanoTime());
            seekTo(s, Math.clamp(current + frameDelta, 0L, s.scene.count - 1L));
            publish(s, null);
        }
    }

    public static void seekSeconds(MinecraftServer server, int seconds) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            long frames = Math.min(s.scene.count, Math.max(1L, Math.round(s.scene.fps)));
            seek(server, seconds < 0 ? -frames : frames);
        }
    }

    private static void seekTo(WorldVideoPlayer.Session s, long target) {
        long now = System.nanoTime();
        s.anchorFrame = target;
        s.playbackStart = now;
        s.pausedAt = s.paused ? now : 0L;
        s.sampleStarted = now;
        s.completedSample = 0;
        s.actualFps = 0.0;
        if (!s.applying && s.frame.index() == target) {
            s.requestedFrame = -1L;
            s.next = null;
        } else {
            s.requestedFrame = target;
            prefetch(s, target);
        }
    }

    public static void ownerLeaving(MinecraftServer server, UUID owner) {
        if (session != null && session.server == server && session.owner.equals(owner)) {
            stop(server);
        }
    }

    public static void tick(MinecraftServer server) {
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            if (server.getPlayerManager().getPlayer(s.owner) == null) {
                stop(server);
            } else {
                try {
                    long now = System.nanoTime();
                    if (!s.applying
                        && s.next != null
                        && s.next.isDone()
                        && (s.requestedFrame >= 0L || !s.paused && s.scene.count > 1L && s.desired(now) != s.frame.index())) {
                        SceneTimeline.Frame ready = s.next.join();
                        s.next = null;
                        if (s.requestedFrame >= 0L) {
                            if (ready.index() == s.requestedFrame) {
                                s.requestedFrame = -1L;
                                prepare(s, ready, true);
                            } else {
                                prefetch(s, s.requestedFrame);
                            }
                        } else if (!s.paused && s.scene.count > 1L) {
                            long desired = s.desired(now);
                            if (ready.index() == desired && desired != s.frame.index()) {
                                prepare(s, ready, false);
                            } else if (desired != s.frame.index()) {
                                prefetch(s, desired);
                            }
                        }
                    }

                    long deadline = System.nanoTime() + 4000000L;

                    while (!s.cleanup.isEmpty() && System.nanoTime() < deadline) {
                        s.cleanup.removeFirst().discard();
                    }

                    if (!s.cleanup.isEmpty()) {
                        publish(s, null);
                        return;
                    }

                    if (s.applying) {
                        boolean ready = true;

                        for (ChunkPos chunk : s.requiredChunks) {
                            ready = requestChunk(s, chunk) && ready;
                        }

                        if (!ready) {
                            if (System.nanoTime() - s.frameStarted > 20000000000L) {
                                throw new Exception("Stage chunks did not load within 20 seconds; playback cancelled");
                            }

                            publish(s, null);
                            return;
                        }

                        if (!s.initialized) {
                            backdrop(s);
                            s.initialized = true;
                        }

                        // The whole keyframe goes out in one tick and one bundle: a frame
                        // spread over ticks shows holes and a mix of two keyframes.
                        FrameBundle.begin(server.getPlayerManager().getPlayer(s.owner));
                        try {
                            while (!s.retired.isEmpty()) {
                                s.retired.removeFirst().discard();
                            }

                            while (s.applyIndex < s.placements.length) {
                                WorldVideoPlayer.Placement p = s.placements[s.applyIndex++];
                                boolean created = p.actor == null;
                                if (created) {
                                    if (!(p.type.create(s.world) instanceof MobEntity mob)) {
                                        throw new Exception("Unsupported mob: " + p.brush.type());
                                    }

                                    mob.setAiDisabled(true);
                                    mob.setNoGravity(true);
                                    mob.noClip = true;
                                    mob.setSilent(true);
                                    mob.setInvulnerable(true);
                                    mob.setPersistent();
                                    p.actor = new WorldVideoPlayer.Actor(mob);
                                    s.actors.put(p.shape.id(), p.actor);
                                }

                                WorldVideoPlayer.Actor actor = p.actor;
                                MobEntity mob = actor.mob;
                                boolean poseChanged = !p.brush.pose().equals(actor.pose);
                                if (created || poseChanged) {
                                    CapturePoses.apply(mob, p.brush.pose());
                                }

                                boolean scaleChanged = actor.scale != p.scale;
                                if (created || poseChanged || scaleChanged || actor.horizontalScale != p.horizontalScale) {
                                    mob.setCustomName(
                                        Text.literal(
                                            "[TeekasFigure:"
                                                + s.key
                                                + ":actor:"
                                                + mob.getId()
                                                + ":"
                                                + p.brush.pose()
                                                + ":"
                                                + p.scale
                                                + ":"
                                                + p.horizontalScale
                                                + ":"
                                                + (s.frontView ? "front" : "top")
                                                + "]"
                                        )
                                    );
                                    if (created || poseChanged || scaleChanged) {
                                        mob.calculateDimensions();
                                    }

                                    actor.pose = p.brush.pose();
                                    actor.scale = p.scale;
                                    actor.horizontalScale = p.horizontalScale;
                                }

                                if (created || mob.getX() != p.x || mob.getY() != p.y || mob.getZ() != p.z || mob.getYaw() != p.yaw) {
                                    mob.refreshPositionAndAngles(p.x, p.y, p.z, p.yaw, 0.0F);
                                    mob.prevYaw = p.yaw;
                                    mob.bodyYaw = p.yaw;
                                    mob.prevBodyYaw = p.yaw;
                                    mob.setHeadYaw(p.yaw);
                                    mob.prevHeadYaw = p.yaw;
                                }

                                if (actor.look != p.look) {
                                    CaptureVariants.paint(mob, p.look);
                                    actor.look = p.look;
                                }

                                if (created && !s.world.spawnEntity(mob)) {
                                    throw new Exception("Could not spawn " + p.brush.type());
                                }
                            }

                            sendMoves(s);
                        } finally {
                            FrameBundle.end();
                        }

                        if (s.applyIndex >= s.placements.length) {
                            s.applying = false;
                            now = System.nanoTime();
                            if (s.playbackStart == 0L) {
                                s.playbackStart = now;
                                s.sampleStarted = now;
                                if (s.paused) {
                                    s.pausedAt = now;
                                }
                            } else {
                                s.completedSample++;
                            }

                            long sampleElapsed = (s.paused ? s.pausedAt : now) - s.sampleStarted;
                            if (sampleElapsed >= 1000000000L || s.frame.index() == s.scene.count - 1L && sampleElapsed > 0L) {
                                s.actualFps = (double)s.completedSample * 1.0E9 / (double)sampleElapsed;
                                s.completedSample = 0;
                                s.sampleStarted = now;
                            }
                        }
                    }

                    if (!s.applying && !s.paused && s.requestedFrame < 0L && Schedule.shouldAutoPause(s.frame.index(), s.scene.count, s.loop)) {
                        long endNow = System.nanoTime();
                        s.paused = true;
                        s.anchorFrame = s.frame.index();
                        s.playbackStart = endNow;
                        s.pausedAt = endNow;
                        s.next = null;
                    }

                    if (!s.applying && s.next == null) {
                        if (s.requestedFrame >= 0L) {
                            prefetch(s, s.requestedFrame);
                        } else if (!s.paused && s.scene.count > 1L) {
                            long desired = s.desired(System.nanoTime());
                            long nextFrame = Schedule.nextPrefetch(s.frame.index(), desired, s.scene.count, s.loop);
                            if (nextFrame >= 0L) {
                                prefetch(s, nextFrame);
                            }
                        }
                    }

                    publish(s, null);
                } catch (Exception var13) {
                    LOG.error("Scene update failed", var13);
                    String message = var13.toString();
                    stop(server);
                    status = new WorldVideoPlayer.Status(0L, 0L, 0, true, false, message, null, 0.0, 0L);
                }
            }
        }
    }

    /** Runs the actors' trackers now, so moves join this frame's bundle instead of the next tick. */
    private static void sendMoves(WorldVideoPlayer.Session s) {
        Int2ObjectMap<ServerChunkLoadingManager.EntityTracker> trackers = s.world.getChunkManager().chunkLoadingManager.entityTrackers;
        for (WorldVideoPlayer.Actor actor : s.actors.values()) {
            ServerChunkLoadingManager.EntityTracker tracker = trackers.get(actor.mob.getId());
            if (tracker != null) {
                tracker.entry.tick();
            }
        }
    }

    private static void prefetch(WorldVideoPlayer.Session s, long index) {
        s.next = CompletableFuture.supplyAsync(() -> {
            try {
                return s.scene.advanceTo(index);
            } catch (Exception var4) {
                throw new CompletionException(var4);
            }
        }, IO);
    }

    private static boolean requestChunk(WorldVideoPlayer.Session s, ChunkPos chunk) throws Exception {
        if (s.tickets.add(chunk)) {
            if (s.tickets.size() > 256) {
                throw new Exception("Stage exceeds safe loaded chunk budget");
            }

            s.world.getChunkManager().addTicket(TICKET, chunk, 2, s.key);
        }

        return s.world.getChunkManager().getWorldChunk(chunk.x, chunk.z) != null;
    }

    private static void publish(WorldVideoPlayer.Session s, String error) {
        status = new WorldVideoPlayer.Status(
            s.frame.index(), s.scene.count, s.actors.size(), s.paused, s.applying || s.next != null && !s.next.isDone(), error, s.view, s.actualFps, s.skipped
        );
    }

    public static void stop(MinecraftServer server) {
        PlaybackWatchdog.disarm();
        WorldVideoPlayer.Session s = session;
        if (s != null && s.server == server) {
            session = null;
            s.scene.cancel();

            for (WorldVideoPlayer.Actor actor : s.actors.values()) {
                actor.mob.discard();
            }

            for (Entity entity : s.retired) {
                entity.discard();
            }

            while (!s.cleanup.isEmpty()) {
                Entity entity = s.cleanup.removeFirst();
                if (Participant.owned(entity)) {
                    entity.discard();
                }
            }

            if (s.backdrop != null) {
                s.backdrop.discard();
            }

            for (ChunkPos chunk : s.tickets) {
                s.world.getChunkManager().removeTicket(TICKET, chunk, 2, s.key);
            }

            ServerPlayerEntity player = server.getPlayerManager().getPlayer(s.owner);
            if (player != null) {
                player.changeGameMode(s.oldMode);
                player.teleport(s.world, s.oldPosition.x, s.oldPosition.y, s.oldPosition.z, s.oldYaw, s.oldPitch);
                player.getAbilities().flying = s.oldFlying && player.getAbilities().allowFlying;
                player.setVelocity(Vec3d.ZERO);
                player.sendAbilitiesUpdate();
            }

            LOG.info("Stopped scene: {} frames/s, {} skipped; restored player", s.actualFps, s.skipped);
            IO.execute(() -> {
                try {
                    s.scene.close();
                } catch (Exception var2) {
                }
            });
            status = null;
        } else {
            status = null;
        }
    }

    private static final class Actor {
        final MobEntity mob;
        String pose;
        float scale = Float.NaN;
        float horizontalScale = Float.NaN;
        int look = Integer.MIN_VALUE;

        Actor(MobEntity mob) {
            this.mob = mob;
        }
    }

    private static final class Placement {
        final SceneTimeline.Shape shape;
        final SceneTimeline.Brush brush;
        final EntityType<?> type;
        final double x;
        final double y;
        final double z;
        final float yaw;
        final float scale;
        final float horizontalScale;
        final int look;
        WorldVideoPlayer.Actor actor;

        Placement(WorldVideoPlayer.Session s, SceneTimeline.Frame frame, int index) throws Exception {
            this.shape = frame.shapes().get(index);
            this.brush = s.scene.brushes[this.shape.brush()];
            this.type = s.types[this.shape.brush()];
            this.look = CaptureVariants.look(
                this.type, s.dyes[this.shape.brush()], s.patterns[this.shape.brush()], this.shape.dyes(), s.naturals[this.shape.brush()]
            );
            double baseScale = this.shape.size() / s.scene.pixelsPerBlock / this.brush.span();
            this.scale = (float)baseScale;
            double theta = (s.frontView ? 0.0 : Math.IEEEremainder(this.shape.rotation(), Math.PI * 2))
                + Math.toRadians(Math.IEEEremainder(this.brush.yaw(), 360.0));
            this.yaw = (float)Math.toDegrees(theta);
            double cos = Math.cos(theta);
            double sin = Math.sin(theta);
            if (s.frontView) {
                double layer = frame.bottoms()[index] / s.scene.pixelsPerBlock - this.brush.minDepth() * baseScale;
                this.z = s.view.centerZ - layer;
                double perspective = s.perspectiveCompensated
                    ? Math.clamp((this.z - s.cameraAxis) / s.referenceDistance, 1.0, s.scene.perspectiveBaseFactor)
                    : 1.0;
                this.horizontalScale = (float)(baseScale * perspective);
                double localX = this.shape.x() / s.scene.pixelsPerBlock - s.view.width / 2.0 - this.brush.pivotX() * baseScale;
                double localY = s.view.height / 2.0 - this.shape.y() / s.scene.pixelsPerBlock - this.brush.pivotY() * baseScale;
                this.x = s.view.centerX + localX * perspective;
                this.y = s.view.centerY + localY * perspective;
            } else {
                this.y = s.view.baseY + frame.bottoms()[index] / s.scene.pixelsPerBlock - this.brush.minDepth() * baseScale;
                double perspective = s.perspectiveCompensated
                    ? Math.clamp((s.cameraAxis - this.y) / s.referenceDistance, 1.0, s.scene.perspectiveBaseFactor)
                    : 1.0;
                this.horizontalScale = (float)(baseScale * perspective);
                double localX = this.shape.x() / s.scene.pixelsPerBlock
                    - s.view.width / 2.0
                    + (this.brush.pivotX() * cos - this.brush.pivotZ() * sin) * baseScale;
                double localZ = this.shape.y() / s.scene.pixelsPerBlock
                    - s.view.height / 2.0
                    + (this.brush.pivotX() * sin + this.brush.pivotZ() * cos) * baseScale;
                this.x = s.view.centerX + localX * perspective;
                this.z = s.view.centerZ + localZ * perspective;
            }

            if (!Double.isFinite(this.x)
                || !Double.isFinite(this.y)
                || !Double.isFinite(this.z)
                || !Float.isFinite(this.scale)
                || this.scale <= 0.0F
                || !Float.isFinite(this.horizontalScale)
                || this.horizontalScale <= 0.0F
                || this.horizontalScale > Participant.MAX_SCALE + 0.001F
                || Math.abs(this.x) > 2.99E7
                || Math.abs(this.z) > 2.99E7
                || Math.abs(this.y) > 1.9E7) {
                throw new Exception("Placement exceeds safe world coordinates");
            }
        }
    }

    private static final class Session {
        final MinecraftServer server;
        final ServerWorld world;
        final UUID owner;
        final UUID key = UUID.randomUUID();
        final Vec3d oldPosition;
        final float oldYaw;
        final float oldPitch;
        final GameMode oldMode;
        final boolean oldFlying;
        final SceneTimeline scene;
        final WorldVideoPlayer.View view;
        final boolean perspectiveCompensated;
        final boolean frontView;
        final double referenceDistance;
        final double cameraAxis;
        final EntityType<?>[] types;
        /** Per brush: the dye, tropical fish pattern and natural look ids it was captured with, or -1. */
        final int[] dyes;
        final int[] patterns;
        final int[] naturals;
        final Map<Long, WorldVideoPlayer.Actor> actors = new HashMap<>();
        final Set<ChunkPos> tickets = new HashSet<>();
        final Set<ChunkPos> requiredChunks = new HashSet<>();
        final ArrayDeque<Entity> cleanup = new ArrayDeque<>();
        /** Actors the prepared keyframe no longer uses; removed together with its changes. */
        final ArrayDeque<Entity> retired = new ArrayDeque<>();
        Entity backdrop;
        SceneTimeline.Frame frame;
        CompletableFuture<SceneTimeline.Frame> next;
        long requestedFrame = -1L;
        long anchorFrame;
        WorldVideoPlayer.Placement[] placements;
        int applyIndex;
        int completedSample;
        long frameStarted = System.nanoTime();
        long playbackStart;
        long pausedAt;
        long sampleStarted;
        long skipped;
        double actualFps;
        double cameraFov;
        double cameraAspect;
        boolean initialized;
        boolean applying = true;
        boolean paused;
        boolean loop;

        Session(MinecraftServer server, ServerPlayerEntity player, SceneTimeline scene, double cameraFov, double cameraAspect, boolean loop) throws Exception {
            this.server = server;
            this.world = player.getServerWorld();
            this.owner = player.getUuid();
            this.scene = scene;
            this.loop = loop;
            this.cameraFov = WorldVideoPlayer.safeFov(cameraFov);
            this.cameraAspect = WorldVideoPlayer.safeAspect(cameraAspect);
            this.oldPosition = player.getPos();
            this.oldYaw = player.getYaw();
            this.oldPitch = player.getPitch();
            this.oldMode = player.interactionManager.getGameMode();
            this.oldFlying = player.getAbilities().flying;
            double width = scene.width / scene.pixelsPerBlock;
            double height = scene.height / scene.pixelsPerBlock;
            double base = Math.max(2048.0, Math.max((double)(this.world.getTopY() + 1024), player.getY() + 4.0));
            this.frontView = scene.frontView;
            if (base + scene.maxStackHeight + scene.physicalHeight + 32.0 > 1.9E7) {
                throw new Exception("Stage exceeds Minecraft coordinate safety bounds");
            } else {
                if (this.frontView) {
                    double centerY = base + scene.physicalHeight / 2.0;
                    this.view = new WorldVideoPlayer.View(
                        true,
                        player.getX(),
                        centerY,
                        player.getZ(),
                        base,
                        base + scene.physicalHeight,
                        width,
                        height,
                        scene.physicalWidth,
                        scene.physicalHeight
                    );
                } else {
                    this.view = new WorldVideoPlayer.View(
                        false,
                        player.getX(),
                        base + scene.maxStackHeight / 2.0,
                        player.getZ(),
                        base,
                        base + scene.maxStackHeight,
                        width,
                        height,
                        scene.physicalWidth,
                        scene.physicalHeight
                    );
                }

                this.perspectiveCompensated = scene.perspectiveCompensated;
                this.referenceDistance = this.perspectiveCompensated ? scene.perspectiveDistance : 1.0;
                this.cameraAxis = this.frontView ? this.view.centerZ - scene.maxStackHeight - this.referenceDistance : this.view.topY + this.referenceDistance;
                this.types = new EntityType[scene.brushes.length];
                this.dyes = new int[scene.brushes.length];
                this.patterns = new int[scene.brushes.length];
                this.naturals = new int[scene.brushes.length];

                for (int i = 0; i < this.types.length; i++) {
                    if (scene.brushes[i] != null) {
                        Identifier id = Identifier.of(scene.brushes[i].type());
                        if (!Registries.ENTITY_TYPE.containsId(id)) {
                            throw new Exception("Unknown mob type: " + id);
                        }

                        this.types[i] = (EntityType<?>)Registries.ENTITY_TYPE.get(id);
                        this.dyes[i] = CaptureVariants.dye(scene.brushes[i].color());
                        this.patterns[i] = CaptureVariants.pattern(scene.brushes[i].pattern());
                        this.naturals[i] = CaptureVariants.natural(this.types[i], scene.brushes[i].variant());
                    }
                }
            }
        }

        long desired(long now) {
            if (this.playbackStart == 0L) {
                return 0L;
            }
            // A keyframe is applied at the end of the next server tick, so it is asked for a tick early.
            long played = this.paused ? this.pausedAt - this.playbackStart : now - this.playbackStart + PLAYBACK_LEAD;
            return Schedule.desired(this.anchorFrame, played, this.scene.fps, this.scene.count, this.loop);
        }
    }

    /** Pure frame-scheduling helpers without Minecraft references so headless checks can verify them. */
    public static final class Schedule {
        private Schedule() {
        }

        public static long desired(long anchorFrame, long playedNanos, double fps, long count, boolean loop) {
            if (count <= 1L) {
                return 0L;
            }
            double elapsed = (double)Math.max(0L, playedNanos) / 1.0E9;
            long steps = Math.max(0L, (long)Math.floor(elapsed * fps));
            long last = count - 1L;
            if (!loop) {
                long clampedAnchor = Math.clamp(anchorFrame, 0L, last);
                return steps >= last - clampedAnchor ? last : clampedAnchor + steps;
            }
            return (Math.floorMod(anchorFrame, count) + steps % count) % count;
        }

        public static long nextPrefetch(long currentFrame, long desiredFrame, long count, boolean loop) {
            if (count <= 1L) {
                return -1L;
            }
            if (desiredFrame != currentFrame) {
                return desiredFrame;
            }
            if (loop) {
                return (currentFrame + 1L) % count;
            }
            return currentFrame + 1L < count ? currentFrame + 1L : -1L;
        }

        public static boolean shouldAutoPause(long currentFrame, long count, boolean loop) {
            return count == 1L || !loop && currentFrame == count - 1L;
        }

        public static boolean shouldRestartOnResume(long currentFrame, long requestedFrame, boolean applying, long count, boolean loop) {
            if (loop || count <= 1L || applying) {
                return false;
            }
            long current = requestedFrame >= 0L ? requestedFrame : currentFrame;
            return current == count - 1L;
        }
    }

    public static record Status(
        long frame, long total, int mobs, boolean paused, boolean loading, String error, WorldVideoPlayer.View view, double actualFps, long skipped
    ) {
    }

    public static record View(
        boolean front,
        double centerX,
        double centerY,
        double centerZ,
        double baseY,
        double topY,
        double width,
        double height,
        double physicalWidth,
        double physicalHeight
    ) {
    }
}
