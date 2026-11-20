"""Unprivileged Linux Landlock filesystem boundary for method subprocesses.

Hidden evaluator source and history are unreadable. Methods remain free to
supply arbitrary reconstruction code; there is no whitelist of algorithms.
The kernel boundary is inherited by subprocesses. Failure to enforce it is
an evaluator error, never a permissive fallback.
"""
import ctypes
import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DENIED = {'eval', '.git', 'scoring', 'notes', 'redteam', 'trajectory', '.codex', '.claude'}
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.syscall.restype = ctypes.c_long

class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]

class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]

def restrict_method_fs():
    abi = LIBC.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError('Landlock ABI >= 3 is required for hidden evaluation')
    handled = (1 << 15) - 1
    read = (1 << 0) | (1 << 2) | (1 << 3)
    file_rights = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
    attr = Ruleset(handled)
    ruleset = LIBC.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), 'landlock_create_ruleset')
    def allow(path, access):
        p = Path(path)
        if not p.exists():
            return
        if not p.is_dir():
            access &= file_rights
        fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(access, fd)
            if LIBC.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
                raise OSError(ctypes.get_errno(), f'landlock_add_rule {p}')
        finally:
            os.close(fd)
    try:
        # Do not allow / or /home: either would re-expose the hidden workspace.
        for p in ['/usr', '/lib', '/lib64', '/bin', '/sbin', '/etc', '/opt', '/dev', '/proc', '/sys', '/tmp', '/var', '/run', '/.singularity.d/libs']:
            allow(p, handled)
        # Python discovers namespace packages by listing its sys.path directories.
        # READ_DIR grants names only; hidden descendants still lack READ_FILE.
        allow(WORKSPACE, 1 << 3)
        for p in WORKSPACE.iterdir():
            if p.name not in DENIED:
                allow(p, handled if p.name in {'outputs', 'tmp', '.cache', '.local'} else read)
        if LIBC.prctl(38, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS')
        if LIBC.syscall(446, ruleset, 0) != 0:
            raise OSError(ctypes.get_errno(), 'landlock_restrict_self')
    finally:
        os.close(ruleset)
