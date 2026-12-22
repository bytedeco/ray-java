package org.bytedeco.ray.presets;

import org.bytedeco.javacpp.annotation.Platform;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.tools.Info;
import org.bytedeco.javacpp.tools.InfoMapper;
import org.bytedeco.javacpp.tools.InfoMap;

@Properties(
    value = @Platform(value = "linux", include = "ray.h", link = "jniray", library = "jniray_jni"),
    target = "org.bytedeco.ray.global",
    global = "org.bytedeco.ray.global.ray"
)
public class ray implements InfoMapper {
    @Override
    public void map(InfoMap infoMap) {
        infoMap.putFirst(new Info().enumerate(false))
               .put(new Info("RAY_OK", "RAY_ERROR_INVALID_ARGUMENT", "RAY_ERROR_NOT_FOUND",
                             "RAY_ERROR_CONFLICT", "RAY_ERROR_UNAVAILABLE", "RAY_ERROR_INTERNAL",
                             "RAY_ERROR_CANCELLED", "RAY_ERROR_TIMEOUT").cppTypes().annotations());
    }
}
