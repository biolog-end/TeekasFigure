package dev.teekasfigure.exporter;

import net.minecraft.entity.Entity;
import net.minecraft.text.Text;

public final class Participant {
    public static final String PREFIX = "[TeekasFigure:";
    /** Largest mob scale; mobs render bigger than vanilla allows through the scale mixins. */
    public static final float MAX_SCALE = 256.0F;
    private static final Participant.Info UNOWNED = new Participant.Info(false, 1.0F, 1.0F, false, "");

    public Participant() {
    }

    public static Participant.Info metadata(Entity entity) {
        Text name = entity.getCustomName();
        return entity instanceof ParticipantCache cache ? cache.teekasfigure$metadata(name) : parse(name);
    }

    public static Participant.Info parse(Text name) {
        if (name == null) {
            return UNOWNED;
        } else {
            String text = name.getString();
            if (!text.startsWith("[TeekasFigure:")) {
                return UNOWNED;
            } else {
                try {
                    String[] parts = text.substring("[TeekasFigure:".length(), text.length() - 1).split(":", -1);
                    int n = parts.length;
                    boolean front = n >= 1 && parts[n - 1].equals("front");
                    boolean taggedView = front || n >= 1 && parts[n - 1].equals("top");
                    if (taggedView && n >= 4) {
                        return new Participant.Info(
                            true, safeScale(Float.parseFloat(parts[n - 3])), safeScale(Float.parseFloat(parts[n - 2])), front, parts[n - 4]
                        );
                    } else {
                        if (n >= 3) {
                            try {
                                return new Participant.Info(
                                    true, safeScale(Float.parseFloat(parts[n - 2])), safeScale(Float.parseFloat(parts[n - 1])), false, parts[n - 3]
                                );
                            } catch (NumberFormatException var7) {
                            }
                        }

                        float scale = safeScale(Float.parseFloat(parts[n - 1]));
                        return new Participant.Info(true, scale, scale, false, n >= 2 ? parts[n - 2] : "");
                    }
                } catch (RuntimeException var8) {
                    return new Participant.Info(true, 1.0F, 1.0F, false, "");
                }
            }
        }
    }

    private static float safeScale(float scale) {
        return Float.isFinite(scale) && scale > 0.0F && scale <= MAX_SCALE ? scale : 1.0F;
    }

    public static boolean owned(Entity entity) {
        return metadata(entity).owned();
    }

    public static float scale(Entity entity) {
        return metadata(entity).scale();
    }

    public static float horizontalScale(Entity entity) {
        return metadata(entity).imageScale();
    }

    public static boolean front(Entity entity) {
        return metadata(entity).front();
    }

    public static record Info(boolean owned, float scale, float imageScale, boolean front, String pose) {
    }
}
