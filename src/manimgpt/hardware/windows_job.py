import ctypes as ct
from ctypes import wintypes as win
from contextlib import contextmanager


class BasicLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_longlong), ("job_time", ct.c_longlong), ("flags", win.DWORD),
                ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
                ("active_processes", win.DWORD), ("affinity", ct.c_size_t),
                ("priority", win.DWORD), ("scheduling", win.DWORD)]


class ExtendedLimits(ct.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", ct.c_ulonglong * 6),
                ("process_commit", ct.c_size_t), ("job_commit", ct.c_size_t),
                ("peak_process_commit", ct.c_size_t), ("peak_job_commit", ct.c_size_t)]


@contextmanager
def limited_job(pid: int, cpu_seconds: int, commit_bytes: int):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ct.c_void_p, win.LPCWSTR)
    kernel.CreateJobObjectW.restype = win.HANDLE
    kernel.OpenProcess.argtypes = (win.DWORD, win.BOOL, win.DWORD)
    kernel.OpenProcess.restype = win.HANDLE
    kernel.SetInformationJobObject.argtypes = (win.HANDLE, ct.c_int, ct.c_void_p, win.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (win.HANDLE, win.HANDLE)
    kernel.CloseHandle.argtypes = (win.HANDLE,)

    limits = ExtendedLimits()
    limits.basic.process_time = cpu_seconds * 10_000_000
    limits.basic.active_processes = 1
    # KILL_ON_JOB_CLOSE, JOB_MEMORY, ACTIVE_PROCESS and PROCESS_TIME.
    limits.basic.flags = 0x2000 | 0x0200 | 0x0008 | 0x0002
    limits.job_commit = commit_bytes
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        # JobObjectExtendedLimitInformation and PROCESS_SET_QUOTA | PROCESS_TERMINATE.
        if not kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        process = kernel.OpenProcess(0x0100 | 0x0001, False, pid)
        if not process:
            raise ct.WinError(ct.get_last_error())
        try:
            if not kernel.AssignProcessToJobObject(job, process):
                raise ct.WinError(ct.get_last_error())
        finally:
            kernel.CloseHandle(process)
        yield
    finally:
        kernel.CloseHandle(job)
