package dev.teekasfigure.exporter;

import org.joml.Matrix4fc;

public final class FrustumProjection {
    public FrustumProjection() {
    }

    public static boolean hasFixedWidth(Matrix4fc positionProjection) {
        return (positionProjection.properties() & 2) != 0;
    }
}
