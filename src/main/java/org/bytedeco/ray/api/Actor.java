package org.bytedeco.ray.api;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.ray;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.RayActor;
import org.bytedeco.ray.global.RayObjectRef;
import org.bytedeco.ray.global.RayTaskFn;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.PointerPointer;

import java.nio.charset.StandardCharsets;
import java.util.function.Function;

public final class Actor {
    private final RayActor handle;

    public Actor(RayActor handle) { this.handle = handle; }

    public static Actor create(String name) { return create(name, null, 1, 0); }

    public static Actor create(String name, String runtimeEnvJson, int numCpus, int numGpus) {
        RayString error = new RayString();
        BytePointer namePtr = new BytePointer(name, java.nio.charset.StandardCharsets.UTF_8);
        BytePointer envPtr = runtimeEnvJson == null ? null : new BytePointer(runtimeEnvJson, java.nio.charset.StandardCharsets.UTF_8);
        RayActor actor = new RayActor();
        try {
            int code = ray.ray_actor_create(namePtr, envPtr, numCpus, numGpus, actor, error);
            if (code != ray.RayStatusCode_OK) throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            return new Actor(actor);
        } finally {
            Ray.closeQuietly(error);
            Ray.closeQuietly(namePtr);
            Ray.closeQuietly(envPtr);
            Ray.closeQuietly(actor);
        }
    }

    public ObjectRef<byte[]> call(String method, String payload, java.util.function.Function<byte[], byte[]> task) {
        return call(method, payload.getBytes(StandardCharsets.UTF_8), task);
    }

    public ObjectRef<byte[]> call(String method, byte[] payload, java.util.function.Function<byte[], byte[]> task) {
        RayTaskFn callback = newCallback(task);
        RayString error = new RayString();
        BytePointer methodPtr = new BytePointer(method, java.nio.charset.StandardCharsets.UTF_8);
        BytePointer payloadPtr = new BytePointer(Math.max(1, payload.length));
        if (payload.length > 0) payloadPtr.put(payload);
        RayObjectRef ref = new RayObjectRef();
        try {
            int code = ray.ray_actor_call(handle, methodPtr, payloadPtr, payload.length, callback, ref, error);
            if (code != ray.RayStatusCode_OK) throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            return new ObjectRef<>(ref, decoded -> decoded);
        } finally {
            Ray.closeQuietly(callback);
            Ray.closeQuietly(error);
            Ray.closeQuietly(methodPtr);
            Ray.closeQuietly(payloadPtr);
            Ray.closeQuietly(ref);
        }
    }

    public int state() { return ray.ray_actor_state(handle); }

    public RayStatus release() {
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_actor_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    public static RayTaskFn newCallback(Function<byte[], byte[]> task) {
        return new RayTaskFn() {
            @Override public int call(BytePointer input, long length, BytePointer output, long outputCapacity, LongPointer outputLength) {
                try {
                    byte[] bytes = new byte[(int) Math.max(0, length)];
                    if (bytes.length > 0) input.get(bytes);
                    byte[] result = task.apply(bytes);
                    if (result == null) result = new byte[0];
                    int n = (int) Math.min(result.length, Math.max(0, outputCapacity - 1));
                    if (n > 0) output.put(result, 0, n);
                    if (n < output.capacity()) output.put(n, (byte) 0);
                    outputLength.put(0, n);
                    return ray.RayStatusCode_OK;
                } catch (Throwable t) {
                    return ray.RayStatusCode_INTERNAL;
                }
            }
        };
    }
}
