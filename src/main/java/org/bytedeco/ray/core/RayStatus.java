package org.bytedeco.ray.core;

import org.bytedeco.ray.global.ray;
import org.bytedeco.javacpp.BytePointer;

/** Java-side mirror of Ray C++ Status semantics. */
public final class RayStatus {
    private final int code;
    private final String message;

    private RayStatus(int code, String message) {
        this.code = code;
        this.message = message == null ? "" : message;
    }

    public static RayStatus ok() { return new RayStatus(ray.RayStatusCode_OK, ""); }

    public static RayStatus from(int code, BytePointer error) {
        String message = code == ray.RayStatusCode_OK ? "" : (error == null || error.isNull() ? "" : error.getString());
        return new RayStatus(code, message);
    }

    public int code() { return code; }
    public boolean isOk() { return code == ray.RayStatusCode_OK; }
    public String message() { return message; }

    @Override public String toString() {
        return isOk() ? "OK" : "code=" + code + " message=" + message;
    }
}
