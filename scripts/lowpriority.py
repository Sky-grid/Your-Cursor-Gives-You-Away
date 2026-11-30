"""Run heavy experiments politely: below-normal priority and a capped CPU thread count.

Import and call `lower()` at the top of an experiment script. It is a no-op outside Windows
except for the thread cap.
"""

import ctypes
import os
import sys

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
THREADS = 4


def lower(threads: int = THREADS) -> None:
    if os.environ.get("MOUSE_FULL_SPEED") == "1":  # unattended runs: normal priority, all cores
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, str(threads))
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        # The pseudo-handle is -1; declare 64-bit handle types or it is truncated to 32 bits.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS):
            print(f"warning: could not lower priority (error {kernel32.GetLastError()})",
                  file=sys.stderr)
    try:
        import torch  # noqa: PLC0415 -- optional, only when the script uses it
        torch.set_num_threads(threads)
    except ImportError:
        pass
