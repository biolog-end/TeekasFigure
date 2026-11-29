package dev.teekasfigure.exporter;

import java.util.ArrayList;
import java.util.List;
import net.minecraft.network.listener.ClientPlayPacketListener;
import net.minecraft.network.packet.Packet;
import net.minecraft.network.packet.s2c.play.BundleS2CPacket;
import net.minecraft.server.network.ServerCommonNetworkHandler;
import net.minecraft.server.network.ServerPlayerEntity;

/**
 * Holds back the owner's packets while a keyframe is applied and sends them as one bundle,
 * so the client never draws a frame with only part of the mobs moved, spawned or removed.
 */
public final class FrameBundle {
    // The network decoder rejects bundles over 4096 packets.
    private static final int MAX_PACKETS = 4000;
    private static final List<Packet<? super ClientPlayPacketListener>> PACKETS = new ArrayList<>();
    private static ServerCommonNetworkHandler target;
    private static Thread thread;

    private FrameBundle() {
    }

    public static void begin(ServerPlayerEntity player) {
        PACKETS.clear();
        target = player.networkHandler;
        thread = Thread.currentThread();
    }

    /** True when the packet joined the bundle instead of being sent now. */
    @SuppressWarnings("unchecked")
    public static boolean collect(ServerCommonNetworkHandler handler, Packet<?> packet) {
        if (handler != target || Thread.currentThread() != thread) {
            return false;
        }
        // Bundles cannot nest: vanilla sends each spawn as its own bundle.
        if (packet instanceof BundleS2CPacket bundle) {
            for (Packet<? super ClientPlayPacketListener> part : bundle.getPackets()) {
                PACKETS.add(part);
            }
        } else {
            PACKETS.add((Packet<? super ClientPlayPacketListener>)packet);
        }
        return true;
    }

    public static void end() {
        ServerCommonNetworkHandler handler = target;
        target = null;
        thread = null;
        if (handler != null) {
            for (int i = 0; i < PACKETS.size(); i += MAX_PACKETS) {
                handler.sendPacket(new BundleS2CPacket(new ArrayList<>(PACKETS.subList(i, Math.min(PACKETS.size(), i + MAX_PACKETS)))));
            }
        }
        PACKETS.clear();
    }
}
