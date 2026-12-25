"""Choose Mesa software explicitly, independent of EGL GPU enumeration order."""

import ctypes as ct
import os
from pathlib import Path


def cpu_context():
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if not mesa.is_file():
        raise RuntimeError("Install Mesa EGL with llvmpipe or render the cache on another host.")
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa)
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["MESA_SHADER_CACHE_DISABLE"] = "true"
    os.environ.setdefault("LP_NUM_THREADS", "4")
    import moderngl as gl

    egl = ct.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [ct.c_char_p]
    egl.eglGetProcAddress.restype = ct.c_void_p
    enumerate_egl = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
    info_egl = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not enumerate_egl or not info_egl:
        raise RuntimeError("EGL device query unavailable")
    devices = ct.CFUNCTYPE(ct.c_uint, ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int))(
        enumerate_egl
    )
    query = ct.CFUNCTYPE(ct.c_char_p, ct.c_void_p, ct.c_int)(info_egl)
    arr = (ct.c_void_p * 64)()
    n = ct.c_int()
    if not devices(len(arr), arr, ct.byref(n)):
        raise RuntimeError("Could not enumerate EGL devices")
    for i in range(n.value):
        ext = query(arr[i], 0x3055) or b""
        if b"EGL_MESA_device_software" in ext:
            return gl.create_standalone_context(backend="egl", device_index=i)
    raise RuntimeError("No EGL_MESA_device_software device found")


if __name__ == "__main__":
    print(cpu_context().info["GL_RENDERER"])
