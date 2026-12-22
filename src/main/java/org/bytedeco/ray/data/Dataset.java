package org.bytedeco.ray.data;

import org.bytedeco.ray.api.Actor;
import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.RayDataset;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.RayTaskFn;
import org.bytedeco.ray.global.ray;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.function.Function;

/** Java mirror of {@code ray.data.Dataset} backed by the C++ dataset ABI. */
public final class Dataset implements AutoCloseable {
    private final RayDataset handle;

    private Dataset(RayDataset handle) { this.handle = handle; }

    public static Dataset fromItems(Collection<String> items) {
        if (items == null) throw new IllegalArgumentException("items must be non-null");
        StringBuilder json = new StringBuilder("[");
        boolean first = true;
        for (String item : items) {
            if (!first) json.append(',');
            first = false;
            json.append('"').append(escape(item)).append('"');
        }
        json.append(']');
        return fromJson(json.toString());
    }

    public static Dataset fromJson(String itemsJson) {
        RayString error = new RayString();
        RayDataset dataset = new RayDataset();
        BytePointer jsonPtr = new BytePointer(itemsJson == null ? "[]" : itemsJson, StandardCharsets.UTF_8);
        try {
            int code = ray.ray_dataset_from_items(jsonPtr, dataset, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new Dataset(dataset);
        } finally {
            Ray.closeQuietly(error);
            Ray.closeQuietly(jsonPtr);
        }
    }

    public Dataset map(Function<String, String> mapper) {
        if (mapper == null) throw new IllegalArgumentException("mapper must be non-null");
        RayTaskFn callback = Actor.newCallback(payload -> {
            String input = new String(payload, StandardCharsets.UTF_8);
            String output = mapper.apply(input);
            return output == null ? new byte[0] : output.getBytes(StandardCharsets.UTF_8);
        });
        RayString error = new RayString();
        RayDataset output = new RayDataset();
        try {
            int code = ray.ray_dataset_map(handle, callback, output, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new Dataset(output);
        } finally {
            Ray.closeQuietly(callback);
            Ray.closeQuietly(error);
        }
    }

    public long count() {
        RayString error = new RayString();
        LongPointer count = new LongPointer(1);
        try {
            int code = ray.ray_dataset_count(handle, count, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return count.get();
        } finally {
            Ray.closeQuietly(count);
            Ray.closeQuietly(error);
        }
    }

    public RayDataset handle() { return handle; }

    public RayStatus release() {
        if (handle == null || handle.isNull()) return RayStatus.ok();
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_dataset_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    @Override public void close() { release(); }

    private static String escape(String value) {
        if (value == null) return "";
        return value.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t");
    }
}
