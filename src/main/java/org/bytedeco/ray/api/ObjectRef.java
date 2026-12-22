package org.bytedeco.ray.api;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.ray;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.RayActor;
import org.bytedeco.ray.global.RayObjectRef;
import org.bytedeco.ray.global.RayTaskFn;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.Function;

public final class ObjectRef<T> {
    private final RayObjectRef handle;
        private final java.util.function.Function<byte[], T> decoder;

    public ObjectRef(RayObjectRef handle, Function<byte[], T> decoder) {
        this.handle = handle;
                this.decoder = decoder;
    }

    public String id() {
        BytePointer id = new BytePointer(64);
        try {
            ray.ray_object_ref_id(handle, id, 64);
            return id.getString();
        } finally { Ray.closeQuietly(id); }
    }

    public int state() { return ray.ray_object_ref_state(handle); }

    public RayStatus status() {
        RayString error = new RayString();
        BytePointer out = new BytePointer(1024 * 1024);
        LongPointer length = new LongPointer(1);
        try {
            return RayStatus.from(ray.ray_get(handle, out, 1024 * 1024, length, error), error.data());
        } finally {
            Ray.closeQuietly(out);
            Ray.closeQuietly(length);
            Ray.closeQuietly(error);
        }
    }

    public T get() {
        RayString error = new RayString();
        BytePointer out = new BytePointer(1024 * 1024);
        LongPointer length = new LongPointer(1);
        try {
            int code = ray.ray_get(handle, out, 1024 * 1024, length, error);
            if (code != ray.RayStatusCode_OK) throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            long size = length.get();
            byte[] bytes = new byte[(int) Math.max(0, Math.min(size, out.limit()))];
            if (bytes.length > 0) out.get(bytes);
            return decoder.apply(bytes);
        } finally {
            Ray.closeQuietly(out);
            Ray.closeQuietly(length);
            Ray.closeQuietly(error);
        }
    }

    public RayStatus release() {
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_object_ref_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    public RayObjectRef handle() { return handle; }

    public static <T> List<ObjectRef<T>> wait(List<ObjectRef<T>> refs, int numReturns, long timeoutMs) {
        if (refs == null || refs.isEmpty()) return new ArrayList<>();
        PointerPointer<RayObjectRef> array = new PointerPointer<>(refs.size());
        IntPointer readyIndices = new IntPointer(Math.max(1, numReturns));
        IntPointer readyCount = new IntPointer(1);
        RayString error = new RayString();
        try {
            for (int i = 0; i < refs.size(); i++) array.put(i, refs.get(i).handle());
            int code = ray.ray_wait(array, refs.size(), numReturns, timeoutMs, readyCount, readyIndices, error);
            if (code != ray.RayStatusCode_OK) throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            List<ObjectRef<T>> result = new ArrayList<>();
            for (int i = 0; i < readyCount.get(); i++) result.add(refs.get(readyIndices.get(i)));
            return result;
        } finally {
            Ray.closeQuietly(array);
            Ray.closeQuietly(readyIndices);
            Ray.closeQuietly(readyCount);
            Ray.closeQuietly(error);
        }
    }
}
