package org.bytedeco.ray.api;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.ray;
import org.bytedeco.ray.global.RayObjectRef;
import org.bytedeco.ray.global.RayTaskFn;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;

import java.nio.charset.StandardCharsets;
import java.util.function.Function;

public final class RayRemote {
    private RayRemote() {}

    @FunctionalInterface public interface Task extends Function<byte[], byte[]> {}

    public static <T> ObjectRef<T> remote(String name, String payload, Task task, Function<byte[], T> decoder) {
        return remote(name, payload.getBytes(StandardCharsets.UTF_8), task, decoder);
    }

    public static <T> ObjectRef<T> remote(String name, byte[] payload, Task task, Function<byte[], T> decoder) {
        RayTaskFn callback = Actor.newCallback(task);
        RayString error = new RayString();
        BytePointer namePtr = new BytePointer(name, java.nio.charset.StandardCharsets.UTF_8);
        BytePointer payloadPtr = new BytePointer(Math.max(1, payload.length));
        if (payload.length > 0) payloadPtr.put(payload);
        RayObjectRef ref = new RayObjectRef();
        try {
            int code = ray.ray_task_submit(namePtr, payloadPtr, payload.length, callback, ref, error);
            if (code != ray.RayStatusCode_OK) throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            return new ObjectRef<>(ref, decoder);
        } finally {
            Ray.closeQuietly(callback);
            Ray.closeQuietly(error);
            Ray.closeQuietly(namePtr);
            Ray.closeQuietly(payloadPtr);
        }
    }
}
