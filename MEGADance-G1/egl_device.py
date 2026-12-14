"""Print the headless EGL device index corresponding to an nvidia-smi GPU UUID."""

import ctypes
import sys
from uuid import UUID


def egl_device_index(gpu_uuid):
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p

    def extension(name, *argument_types):
        prototype = ctypes.CFUNCTYPE(ctypes.c_uint, *argument_types)
        return prototype(egl.eglGetProcAddress(name.encode()))

    int_pointer = ctypes.POINTER(ctypes.c_int)
    query_devices = extension(
        "eglQueryDevicesEXT", ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), int_pointer
    )
    query_binary = extension(
        "eglQueryDeviceBinaryEXT",
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        int_pointer,
    )
    devices = (ctypes.c_void_p * 32)()
    count = ctypes.c_int()
    query_devices(len(devices), devices, ctypes.byref(count))
    target = UUID(gpu_uuid.removeprefix("GPU-")).bytes
    egl_device_uuid_ext = 0x335C
    for index in range(count.value):
        value = (ctypes.c_ubyte * 16)()
        size = ctypes.c_int()
        success = query_binary(
            devices[index], egl_device_uuid_ext, len(value), value, ctypes.byref(size)
        )
        if success and bytes(value) == target:
            return index
    raise ValueError(f"No EGL device corresponds to {gpu_uuid}")


if __name__ == "__main__":
    print(egl_device_index(sys.argv[1]))
