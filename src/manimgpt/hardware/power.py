import sys
from contextlib import contextmanager

# SetThreadExecutionState flags: ES_CONTINUOUS | ES_SYSTEM_REQUIRED.
_KEEP_AWAKE = 0x80000000 | 0x00000001
_RELEASE = 0x80000000


@contextmanager
def keep_awake():
    """Ask Windows not to idle-sleep while a long supervised job runs; the request ends with the block or process.

    It does not stop sleep from a closed lid or the power button. Elsewhere it does nothing.
    """
    if sys.platform != "win32":
        yield False
        return
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = (ctypes.c_uint32,)
    kernel.SetThreadExecutionState.restype = ctypes.c_uint32
    granted = kernel.SetThreadExecutionState(_KEEP_AWAKE) != 0
    try:
        yield granted
    finally:
        kernel.SetThreadExecutionState(_RELEASE)
