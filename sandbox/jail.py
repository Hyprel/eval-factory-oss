# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a rule process gives up before it runs user code: its limits, its file descriptors and, with a seccomp filter,
every system call that Python code does not need to compute and to write its answer. Stdlib only, Linux only.

The filter is an allowlist. Everything else returns EPERM, among it: opening or creating a file, sockets, execve,
clone and fork (so no thread either), kill, ptrace, process_vm_*, prctl, seccomp, bpf, io_uring, setuid, shared memory
and IPC, namespaces and mounts. `mmap` may not share or map executable memory, and `mprotect` may not make any
executable. A rule may read its own CPU clock but not another process's or thread's, and ask only for its own CPUs. A
system call of another architecture, or of x32, kills the process.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import resource
import signal

AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
# name -> (x86_64, aarch64) from the kernel's unistd.h; None where the architecture has no such call
SYSCALLS: dict[str, tuple[int | None, int | None]] = {
    "read": (0, 63), "write": (1, 64), "close": (3, 57), "fstat": (5, 80), "lseek": (8, 62),
    "mmap": (9, 222), "mprotect": (10, 226), "munmap": (11, 215), "mremap": (25, 216), "madvise": (28, 233), "brk": (12, 214),
    "rt_sigaction": (13, 134), "rt_sigprocmask": (14, 135), "rt_sigreturn": (15, 139), "sigaltstack": (131, 132),
    "restart_syscall": (219, 128), "futex": (202, 98), "sched_yield": (24, 124), "sched_getaffinity": (204, 123),
    "nanosleep": (35, 101), "clock_nanosleep": (230, 115), "clock_gettime": (228, 113), "clock_getres": (229, 114),
    "gettimeofday": (96, 169), "time": (201, None), "getrandom": (318, 278),
    "getpid": (39, 172), "gettid": (186, 178), "getppid": (110, 173), "getuid": (102, 174), "geteuid": (107, 175),
    "getgid": (104, 176), "getegid": (108, 177), "getgroups": (115, 158),
    "exit": (60, 93), "exit_group": (231, 94),
}
_X32 = 0x40000000
_PROT_EXEC, _MAP_SHARED = 0x4, 0x1  # MAP_SHARED_VALIDATE (3) has the MAP_SHARED bit too
_OTHERS_CLOCK = 0x80000000  # a negative clock id names another process's or thread's CPU clock (or a device's)

# classic BPF, linux/filter.h
_LOAD, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06
RET_KILL, RET_EPERM, RET_ALLOW = 0x80000000, 0x00050000 | errno.EPERM, 0x7FFF0000


def program(arch: str) -> list[tuple[int, int, int, int]]:
    """The filter for one architecture as (code, jt, jf, k) instructions over seccomp_data {nr, arch, ip, args[6]}."""
    column = list(AUDIT_ARCH).index(arch)

    def arg(n: int) -> tuple[int, int, int, int]:
        return (_LOAD, 0, 0, 16 + 8 * n)  # the low word: where the flags are (little endian)

    def refuse_if(bit: int) -> list[tuple[int, int, int, int]]:
        return [(_JSET, 0, 1, bit), (_RET, 0, 0, RET_EPERM)]

    out = [(_LOAD, 0, 0, 4), (_JEQ, 1, 0, AUDIT_ARCH[arch]), (_RET, 0, 0, RET_KILL), (_LOAD, 0, 0, 0)]
    if arch == "x86_64":
        out += [(_JGE, 0, 1, _X32), (_RET, 0, 0, RET_KILL)]
    checks = {"mmap": [arg(2), *refuse_if(_PROT_EXEC), arg(3), *refuse_if(_MAP_SHARED)], "mprotect": [arg(2), *refuse_if(_PROT_EXEC)],
              "sched_getaffinity": [arg(0), (_JEQ, 1, 0, 0), (_RET, 0, 0, RET_EPERM)]}  # pid 0: itself
    checks |= {name: [arg(0), *refuse_if(_OTHERS_CLOCK)] for name in ("clock_gettime", "clock_getres", "clock_nanosleep")}
    for name, numbers in SYSCALLS.items():
        if (nr := numbers[column]) is None:
            continue
        block = [*checks.get(name, []), (_RET, 0, 0, RET_ALLOW)]
        out += [(_JEQ, 0, len(block), nr), *block]  # every block returns, so the next test still finds nr loaded
    out.append((_RET, 0, 0, RET_EPERM))
    return out


class _Instruction(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_Instruction))]


_libc = ctypes.CDLL(None, use_errno=True)
PR_SET_PDEATHSIG, PR_SET_DUMPABLE, PR_SET_SECCOMP, PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS = 1, 4, 22, 36, 38
_SECCOMP_MODE_FILTER = 2


def prctl(option: int, value: int, pointer: int = 0) -> None:
    args = (ctypes.c_ulong(value), ctypes.c_ulong(pointer), ctypes.c_ulong(0), ctypes.c_ulong(0))
    if _libc.prctl(ctypes.c_int(option), *args) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"prctl({option}) failed: {os.strerror(code)}")


def _built() -> _Program | None:
    arch = os.uname().machine
    if arch not in AUDIT_ARCH:
        return None
    instructions = program(arch)
    array = (_Instruction * len(instructions))(*[_Instruction(*i) for i in instructions])
    return _Program(len(instructions), array)


_FILTER = _built()


def oom_score(value: int) -> None:
    """When the container runs out of memory, the kernel kills the higher score first: rules, then their sessions.
    Only ever raises the score: without a capability it may not go below what the container was started with (a
    Kubernetes Burstable pod starts near 1000)."""
    fd = os.open("/proc/self/oom_score_adj", os.O_RDWR)
    try:
        if int(os.read(fd, 16)) < value:
            os.pwrite(fd, str(value).encode(), 0)
    finally:
        os.close(fd)


def lock(log_fd: int, result_fd: int, parent: int, cpu_s: int, memory_mb: int) -> None:
    """For a freshly forked rule process. Afterwards fd 1 and 2 are `log_fd`, fd 3 is `result_fd`, nothing else is
    open and the filter is on. Raises OSError when any of it cannot be done: then no user code may run."""
    os.setsid()
    prctl(PR_SET_PDEATHSIG, signal.SIGKILL)  # a session that dies takes its rules with it, sleeping ones too
    if os.getppid() != parent:
        raise OSError(errno.ESRCH, "the session is gone")
    log, result = fcntl.fcntl(log_fd, fcntl.F_DUPFD, 10), fcntl.fcntl(result_fd, fcntl.F_DUPFD, 10)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.dup2(result, 3)
    os.closerange(0, 1)
    os.closerange(4, 2**31 - 1)
    # the limit on files after closing: until here this process held every descriptor of its session
    for limit, value in ((resource.RLIMIT_CPU, (cpu_s, cpu_s + 1)), (resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20)),
                         (resource.RLIMIT_NOFILE, (32, 32)), (resource.RLIMIT_CORE, (0, 0))):
        resource.setrlimit(limit, value)  # soft CPU below hard: SIGXCPU names the CPU limit
    oom_score(1000)
    prctl(PR_SET_DUMPABLE, 0)
    install()


def install() -> None:
    if _FILTER is None:
        raise OSError(errno.ENOSYS, f"no seccomp filter for the {os.uname().machine} architecture")
    prctl(PR_SET_NO_NEW_PRIVS, 1)
    prctl(PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(_FILTER))
