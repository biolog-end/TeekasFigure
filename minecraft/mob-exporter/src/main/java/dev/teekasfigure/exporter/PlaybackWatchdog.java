package dev.teekasfigure.exporter;

import java.lang.management.ManagementFactory;
import java.lang.management.ThreadInfo;
import java.lang.management.ThreadMXBean;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.Arrays;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import org.slf4j.LoggerFactory;

public final class PlaybackWatchdog {
    private static volatile long clientBeat = System.nanoTime();
    private static volatile long serverBeat = clientBeat;
    private static volatile boolean armed;
    private static volatile boolean paused;
    private static volatile Path destination;
    private static final ScheduledExecutorService TIMER = Executors.newSingleThreadScheduledExecutor(r -> {
        Thread t = new Thread(r, "TeekasFigure stall diagnostic");
        t.setDaemon(true);
        return t;
    });

    public PlaybackWatchdog() {
    }

    public static void arm(Path gameDirectory) {
        destination = gameDirectory.toAbsolutePath().resolve("teekasfigure_exports/playback-stall.txt");
        resume();
    }

    public static void resume() {
        clientBeat = serverBeat = System.nanoTime();
        paused = false;
        armed = true;
    }

    public static void disarm() {
        armed = false;
    }

    public static void clientPulse(boolean gamePaused) {
        clientBeat = System.nanoTime();
        paused = gamePaused;
    }

    public static void serverPulse() {
        serverBeat = System.nanoTime();
    }

    private static void check() {
        if (armed && destination != null && !paused) {
            long now = System.nanoTime();
            if (now - clientBeat >= 10000000000L || now - serverBeat >= 10000000000L) {
                armed = false;

                try {
                    ThreadMXBean bean = ManagementFactory.getThreadMXBean();
                    long[] deadlocks = bean.findDeadlockedThreads();
                    StringBuilder text = new StringBuilder("TeekasFigure playback stall " + Instant.now() + "\n");
                    text.append("Client heartbeat seconds: ")
                        .append((double)(now - clientBeat) / 1.0E9)
                        .append("\nServer heartbeat seconds: ")
                        .append((double)(now - serverBeat) / 1.0E9)
                        .append("\nDeadlocked threads: ")
                        .append(Arrays.toString(deadlocks))
                        .append('\n');

                    for (ThreadInfo info : bean.dumpAllThreads(true, true)) {
                        text.append('\n')
                            .append(info.getThreadName())
                            .append(" [")
                            .append(info.getThreadId())
                            .append("] ")
                            .append(info.getThreadState())
                            .append(" lock ")
                            .append(info.getLockName())
                            .append(" owner ")
                            .append(info.getLockOwnerName())
                            .append('\n');

                        for (StackTraceElement frame : info.getStackTrace()) {
                            text.append("    at ").append(frame).append('\n');
                        }
                    }

                    Files.createDirectories(destination.getParent());
                    Files.writeString(destination, text);
                    LoggerFactory.getLogger("TeekasFigure").error("Playback stalled. Thread diagnostic: {}", destination);
                } catch (Exception var13) {
                    LoggerFactory.getLogger("TeekasFigure").warn("Could not write playback stall diagnostic", var13);
                }
            }
        }
    }

    static {
        TIMER.scheduleWithFixedDelay(PlaybackWatchdog::check, 1L, 1L, TimeUnit.SECONDS);
    }
}
