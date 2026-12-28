# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import platform
import subprocess
import sys

import pytest

import deepspeed
from deepspeed.ops.op_builder import AsyncIOBuilder

IO_PGETEVENTS = {"x86_64": 333, "aarch64": 292}  # system call numbers

# Reads argv[1] with system call argv[2] failing with ENOSYS, as in a sandbox or on a kernel that lacks it.
READ_WITHOUT_SYSCALL = """
import ctypes, struct, sys
import torch
from deepspeed.ops.op_builder import AsyncIOBuilder

path, nr, overlap_events = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "True"
aio_handle = AsyncIOBuilder().load(verbose=False).aio_handle

# if (seccomp_data.nr == nr) return SECCOMP_RET_ERRNO | ENOSYS; else return SECCOMP_RET_ALLOW;
code = [(0x20, 0, 0, 0), (0x15, 0, 1, nr), (0x06, 0, 0, 0x00050000 | 38), (0x06, 0, 0, 0x7fff0000)]
filters = ctypes.create_string_buffer(b"".join(struct.pack("=HBBI", *c) for c in code))
program = struct.pack("@HP", len(code), ctypes.addressof(filters))
libc = ctypes.CDLL(None, use_errno=True)
assert libc.prctl(38, 1, 0, 0, 0) == 0  # PR_SET_NO_NEW_PRIVS
assert libc.prctl(22, 2, program, 0, 0) == 0  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER

expected = torch.frombuffer(bytearray(open(path, "rb").read()), dtype=torch.uint8)
handle = aio_handle(64 * 1024, 4, False, overlap_events, 1)
buffer = handle.new_cpu_locked_tensor(expected.numel(), expected).zero_()
assert handle.async_pread(buffer, path, 0) == 0
assert handle.wait() == 1
print("correct" if torch.equal(buffer, expected) else "wrong data")
"""


@pytest.mark.parametrize("overlap_events", [False, True])
def test_read_without_io_pgetevents(tmp_path, overlap_events):
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io is not compatible with this environment")
    if platform.machine() not in IO_PGETEVENTS:
        pytest.skip(f"unknown system call number of {platform.machine()}")

    path = tmp_path / "data"
    path.write_bytes(bytes(range(1, 256)) * 4096 + bytes(4096))  # 1 MiB

    args = [str(path), str(IO_PGETEVENTS[platform.machine()]), str(overlap_events)]
    result = subprocess.run([sys.executable, "-c", READ_WITHOUT_SYSCALL, *args],
                            capture_output=True,
                            text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "correct", result.stdout
