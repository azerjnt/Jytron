#!/usr/bin/env python3
"""Minimal AArch64 ELF64 decoder/executor for verifying Jytron native binaries on x86_64.

Note: This is a functional machine-code verifier (NOT a performance benchmark).
It loads actual ELF64 segments produced by jyasm/jyc2, enforces W^X segment flags,
decodes ARMv8-A integer/FP/NEON/SDOT/SHA-256 instructions emitted by Jytron, and
handles the Linux syscalls used by Jytron binaries (openat, read, close, write, exit,
futex, clone-fallback, mmap).
"""
from __future__ import annotations
import hashlib
import math
import os
import struct
import time
import sys

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def s64(v: int) -> int:
    v &= MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def s32(v: int) -> int:
    v &= MASK32
    return v - (1 << 32) if v >= (1 << 31) else v


def s8(v: int) -> int:
    v &= 0xFF
    return v - 256 if v >= 128 else v


def s16(v: int) -> int:
    v &= 0xFFFF
    return v - 65536 if v >= 32768 else v


def f32_from_u32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & MASK32))[0]


def u32_from_f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f16_to_f32_u32(h: int) -> int:
    val = struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]
    return u32_from_f32(val)


def round_half_even_i32(x: float) -> int:
    if math.isnan(x):
        return 0
    if x >= 2147483648.0:
        return 2147483647
    if x <= -2147483648.0:
        return -2147483648
    # Python round() uses round-half-to-even (matches ARM64 fcvtns).
    return max(-2147483648, min(2147483647, round(x)))


def ror32(x: int, n: int) -> int:
    x &= MASK32
    n &= 31
    return ((x >> n) | (x << (32 - n))) & MASK32


def _sha_choose(x, y, z):
    return (((y ^ z) & x) ^ z) & MASK32


def _sha_maj(x, y, z):
    return ((x & y) | (x & z) | (y & z)) & MASK32


def _sha_sigma0(x):
    return (ror32(x, 2) ^ ror32(x, 13) ^ ror32(x, 22)) & MASK32


def _sha_sigma1(x):
    return (ror32(x, 6) ^ ror32(x, 11) ^ ror32(x, 25)) & MASK32


class Memory:
    def __init__(self):
        # Sorted list of [start, end, bytearray, perms]
        self.segs = []
        self.next_mmap = 0x10000000

    def map(self, addr: int, size: int, perms: int, data: bytes | None = None):
        buf = bytearray(size)
        if data:
            buf[:len(data)] = data
        self.segs.append([addr, addr + size, buf, perms])

    def mmap_anon(self, size: int, perms: int) -> int:
        aligned = (size + 0xFFF) & ~0xFFF
        if aligned == 0:
            aligned = 0x1000
        addr = self.next_mmap
        self.next_mmap += aligned + 0x10000
        self.map(addr, aligned, perms)
        return addr

    def _find(self, addr: int, size: int, need_write: bool = False):
        for start, end, buf, perms in self.segs:
            if start <= addr and addr + size <= end:
                if need_write and not (perms & 2):
                    raise MemoryError(f"write to non-writable address 0x{addr:x}")
                return buf, addr - start
        raise MemoryError(f"invalid memory access addr=0x{addr:x} size={size}")

    def read_bytes(self, addr: int, size: int) -> bytes:
        buf, off = self._find(addr, size, False)
        return bytes(buf[off:off + size])

    def write_bytes(self, addr: int, data: bytes):
        buf, off = self._find(addr, len(data), True)
        buf[off:off + len(data)] = data

    def read_u8(self, addr: int) -> int:
        buf, off = self._find(addr, 1, False)
        return buf[off]

    def write_u8(self, addr: int, val: int):
        buf, off = self._find(addr, 1, True)
        buf[off] = val & 0xFF

    def read_u32(self, addr: int) -> int:
        buf, off = self._find(addr, 4, False)
        return struct.unpack_from("<I", buf, off)[0]

    def write_u32(self, addr: int, val: int):
        buf, off = self._find(addr, 4, True)
        struct.pack_into("<I", buf, off, val & MASK32)

    def read_u64(self, addr: int) -> int:
        buf, off = self._find(addr, 8, False)
        return struct.unpack_from("<Q", buf, off)[0]

    def write_u64(self, addr: int, val: int):
        buf, off = self._find(addr, 8, True)
        struct.pack_into("<Q", buf, off, val & MASK64)

    def read_cstr(self, addr: int) -> str:
        out = bytearray()
        cur = addr
        while True:
            b = self.read_u8(cur)
            if b == 0:
                return out.decode("utf-8", errors="replace")
            out.append(b)
            cur += 1


class AArch64Emu:
    def __init__(self, path: str, cwd: str | None = None, max_steps: int = 50_000_000):
        self.cwd = cwd or os.getcwd()
        self.max_steps = max_steps
        self.mem = Memory()
        self.x = [0] * 32  # x[31] is SP; GPR reads treat 31 as XZR where architectural
        self.v = [bytearray(16) for _ in range(32)]
        self.N = self.Z = self.C = self.V = 0
        self.stdout = bytearray()
        self.fds: dict[int, int] = {}
        self.next_fd = 3
        self.exit_code: int | None = None
        self.steps = 0
        self.wx_violations = 0
        self.forbid_sdot = False
        self.code_words: dict[int, int] = {}
        self.entry = self._load_elf(path)
        self.pc = self.entry
        # Map stack (16 MiB RW, non-exec)
        sp_base = 0x70000000
        sp_size = 16 * 1024 * 1024
        self.mem.map(sp_base, sp_size, 3)
        self.x[31] = sp_base + sp_size - 0x1000

    def set_auxv_hwcap(self, hwcap: int, forbid_sdot: bool = False):
        self.forbid_sdot = forbid_sdot
        sp = self.x[31] - 0x80
        self.x[31] = sp
        # [argc=0, argv_null=0, envp_null=0, AT_HWCAP=16, hwcap, AT_NULL=0, 0]
        for i, val in enumerate([0, 0, 0, 16, hwcap & MASK64, 0, 0]):
            self.mem.write_u64(sp + i * 8, val)

    def _load_elf(self, path: str) -> int:
        with open(path, "rb") as f:
            raw = f.read()
        if raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
            raise ValueError("not ELF64 little-endian")
        e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum = struct.unpack_from("<HHIQQQIHHH", raw, 16)
        if e_machine != 183:
            raise ValueError(f"not AArch64 ELF (e_machine={e_machine})")
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", raw, off)
            if p_type != 1:
                continue
            if (p_flags & 2) and (p_flags & 1):
                self.wx_violations += 1
                raise ValueError(f"W^X violation in PT_LOAD segment {i} (flags={p_flags})")
            data = raw[p_offset:p_offset + p_filesz]
            self.mem.map(p_vaddr, p_memsz, p_flags, data)
            if p_flags & 1:
                for pos in range(0, len(data) - 3, 4):
                    self.code_words[p_vaddr + pos] = struct.unpack_from("<I", data, pos)[0]
        return e_entry

    def _gx(self, r: int) -> int:
        return 0 if r == 31 else (self.x[r] & MASK64)

    def _sx(self, r: int, val: int):
        if r != 31:
            self.x[r] = val & MASK64

    def _set_flags_sub64(self, a: int, b: int) -> int:
        a &= MASK64
        b &= MASK64
        res = (a - b) & MASK64
        self.N = (res >> 63) & 1
        self.Z = 1 if res == 0 else 0
        self.C = 1 if a >= b else 0
        sa, sb, sr = a >> 63, b >> 63, res >> 63
        self.V = 1 if (sa != sb and sr != sa) else 0
        return res

    def _cond(self, c: int) -> bool:
        if c == 0: return self.Z == 1
        if c == 1: return self.Z == 0
        if c == 2: return self.C == 1
        if c == 3: return self.C == 0
        if c == 4: return self.N == 1
        if c == 5: return self.N == 0
        if c == 6: return self.V == 1
        if c == 7: return self.V == 0
        if c == 8: return self.C == 1 and self.Z == 0
        if c == 9: return not (self.C == 1 and self.Z == 0)
        if c == 10: return self.N == self.V
        if c == 11: return self.N != self.V
        if c == 12: return self.Z == 0 and self.N == self.V
        if c == 13: return not (self.Z == 0 and self.N == self.V)
        return True

    def _vu32(self, r: int) -> list[int]:
        return list(struct.unpack("<4I", self.v[r]))

    def _set_vu32(self, r: int, vals: list[int]):
        self.v[r][:] = struct.pack("<4I", *[v & MASK32 for v in vals])

    def _vf32(self, r: int) -> list[float]:
        return list(struct.unpack("<4f", self.v[r]))

    def _set_vf32(self, r: int, vals: list[float]):
        self.v[r][:] = struct.pack("<4f", *vals)

    def _syscall(self):
        nr = self._gx(8)
        if nr in (93, 94):  # exit / exit_group
            self.exit_code = s64(self._gx(0)) & 0xFF
            return True
        if nr == 64:  # write
            fd = s64(self._gx(0))
            buf = self._gx(1)
            cnt = self._gx(2)
            data = self.mem.read_bytes(buf, cnt)
            if fd == 1:
                self.stdout.extend(data)
                self._sx(0, cnt)
            elif fd in self.fds:
                try:
                    n_wr = os.write(self.fds[fd], data)
                    self._sx(0, n_wr)
                except OSError:
                    self._sx(0, (-5) & MASK64)
            else:
                self._sx(0, cnt)
            return False
        if nr == 222:  # mmap (anon or file-backed read-only)
            length = self._gx(1)
            prot = self._gx(2)
            flags = self._gx(3)
            fd = s64(self._gx(4))
            off = self._gx(5)
            if length == 0:
                self._sx(0, (-22) & MASK64)
            else:
                addr = self.mem.mmap_anon(length, (prot & 7) | 2)
                if not (flags & 0x20) and fd >= 0 and fd in self.fds:
                    try:
                        data = os.pread(self.fds[fd], length, off)
                        self.mem.write_bytes(addr, data)
                    except OSError:
                        self._sx(0, (-5) & MASK64)
                        return False
                elif fd >= 0 and not (flags & 0x20):
                    self._sx(0, (-9) & MASK64)
                    return False
                self._sx(0, addr)
            return False
        if nr == 215:  # munmap (no-op in bump-backed emulator memory)
            self._sx(0, 0)
            return False
        if nr == 233:  # madvise (no-op advisory hint in emulator)
            self._sx(0, 0)
            return False
        if nr == 56:  # openat
            name = self.mem.read_cstr(self._gx(1))
            if name == "/proc/self/auxv":
                # Never leak host x86_64 AT_HWCAP into an emulated AArch64 binary.
                self._sx(0, (-2) & MASK64)
                return False
            flags = s64(self._gx(2)) & 0xFFFF
            mode = s64(self._gx(3)) & 0o777
            full = name if os.path.isabs(name) else os.path.join(self.cwd, name)
            try:
                os_flags = os.O_RDONLY
                if (flags & 3) == 1:
                    os_flags = os.O_WRONLY
                elif (flags & 3) == 2:
                    os_flags = os.O_RDWR
                if flags & 0o100:
                    os_flags |= os.O_CREAT
                if flags & 0o1000:
                    os_flags |= os.O_TRUNC
                if flags & 0o2000:
                    os_flags |= os.O_APPEND
                host_fd = os.open(full, os_flags, mode or 0o644)
                fd = self.next_fd
                self.next_fd += 1
                self.fds[fd] = host_fd
                self._sx(0, fd)
            except OSError:
                self._sx(0, (-2) & MASK64)
            return False
        if nr == 62:  # lseek
            fd = s64(self._gx(0))
            off = s64(self._gx(1))
            whence = s64(self._gx(2))
            host_fd = self.fds.get(fd)
            if host_fd is None:
                self._sx(0, (-9) & MASK64)
            else:
                try:
                    pos = os.lseek(host_fd, off, whence)
                    self._sx(0, pos & MASK64)
                except OSError:
                    self._sx(0, (-22) & MASK64)
            return False
        if nr == 63:  # read
            fd = s64(self._gx(0))
            buf = self._gx(1)
            cnt = self._gx(2)
            host_fd = self.fds.get(fd)
            if host_fd is None:
                self._sx(0, (-9) & MASK64)
            else:
                try:
                    data = os.read(host_fd, cnt)
                    self.mem.write_bytes(buf, data)
                    self._sx(0, len(data))
                except OSError:
                    self._sx(0, (-5) & MASK64)
            return False
        if nr == 57:  # close
            fd = s64(self._gx(0))
            host_fd = self.fds.pop(fd, None)
            if host_fd is not None:
                os.close(host_fd)
            self._sx(0, 0)
            return False
        if nr == 220:  # clone -> simulate failure -11 (EAGAIN) so caller clears futex & runs inline!
            self._sx(0, (-11) & MASK64)
            return False
        if nr == 113:  # clock_gettime
            ts_ptr = self._gx(1)
            ns = time.monotonic_ns()
            self.mem.write_bytes(ts_ptr, struct.pack("<qq", ns // 1_000_000_000, ns % 1_000_000_000))
            self._sx(0, 0)
            return False
        if nr == 98:  # futex
            self._sx(0, 0)
            return False
        if nr == 123:  # sched_getaffinity -> emulate 1-core mask
            size = self._gx(1)
            mask_ptr = self._gx(2)
            if size >= 8:
                buf = bytearray(min(size, 16))
                buf[0] = 1
                self.mem.write_bytes(mask_ptr, bytes(buf))
                self._sx(0, len(buf))
            else:
                self._sx(0, (-22) & MASK64)  # EINVAL
            return False
        if nr == 29:  # ioctl -> -ENOTTY (non-TTY emulator)
            self._sx(0, (-25) & MASK64)
            return False
        if nr == 73:  # ppoll -> 0 (no extra ready fd)
            self._sx(0, 0)
            return False
        raise NotImplementedError(f"unsupported syscall {nr} at pc=0x{self.pc:x}")

    def run(self) -> int:
        while self.exit_code is None:
            if self.steps >= self.max_steps:
                raise RuntimeError(f"max_steps ({self.max_steps}) exceeded at pc=0x{self.pc:x}")
            self.steps += 1
            pc = self.pc
            w = self.code_words.get(pc)
            if w is None:
                raise RuntimeError(f"fetch outside executable segment pc=0x{pc:x}")
            self.pc = pc + 4
            self._exec(w, pc)
        return self.exit_code

    def _exec(self, w: int, pc: int):
        # SVC #0
        if w == 0xD4000001:
            self._syscall()
            return
        # RET (x30)
        if w == 0xD65F03C0:
            self.pc = self._gx(30)
            return
        # DMB ISH / YIELD / CLREX
        if w in (0xD5033BBF, 0xD503203F):
            return
        if w == 0xD5033F5F:
            self._excl_addr = None
            return
        # LDAXR xT, [xN] (64-bit)
        if (w & 0xFFFFFC00) == 0xC85FFC00:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            addr = self._gx(rn)
            self._excl_addr = addr
            self._sx(rt, self.mem.read_u64(addr))
            return
        # STLXR wS, xT, [xN] (64-bit)
        if (w & 0xFFE0FC00) == 0xC800FC00:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            rs = (w >> 16) & 0x1F
            addr = self._gx(rn)
            if getattr(self, "_excl_addr", None) == addr:
                self.mem.write_u64(addr, self._gx(rt))
                self._excl_addr = None
                self._sx(rs, 0)
            else:
                self._sx(rs, 1)
            return
        # Unconditional B / BL
        if (w & 0x7C000000) == 0x14000000:
            imm = w & 0x3FFFFFF
            if imm >= (1 << 25):
                imm -= 1 << 26
            if w & 0x80000000:
                self._sx(30, pc + 4)
            self.pc = pc + (imm << 2)
            return
        # B.cond
        if (w & 0xFF000010) == 0x54000000:
            if self._cond(w & 0xF):
                imm = (w >> 5) & 0x7FFFF
                if imm >= (1 << 18):
                    imm -= 1 << 19
                self.pc = pc + (imm << 2)
            return
        # CBZ / CBNZ (64-bit)
        if (w & 0xFE000000) == 0xB4000000:
            rt = w & 0x1F
            nz = (w >> 24) & 1
            val = self._gx(rt)
            if (val != 0) if nz else (val == 0):
                imm = (w >> 5) & 0x7FFFF
                if imm >= (1 << 18):
                    imm -= 1 << 19
                self.pc = pc + (imm << 2)
            return
        # MOVZ / MOVK / MOVN (64-bit)
        if (w & 0x9F800000) in (0x92800000, 0xD2800000, 0xF2800000):
            op = (w >> 29) & 3
            hw = (w >> 21) & 3
            imm = (w >> 5) & 0xFFFF
            rd = w & 0x1F
            sh = hw * 16
            if op == 0:  # MOVN
                self._sx(rd, (~(imm << sh)) & MASK64)
            elif op == 2:  # MOVZ
                self._sx(rd, imm << sh)
            else:  # MOVK
                cur = self._gx(rd) & ~(0xFFFF << sh)
                self._sx(rd, cur | (imm << sh))
            return
        # ADD / SUB / SUBS / CMP (immediate, 64-bit, sh=0)
        if (w & 0x1F800000) == 0x11000000 and (w & 0x80000000):
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            imm = (w >> 10) & 0xFFF
            if (w >> 22) & 1:
                imm <<= 12
            is_sub = (w >> 30) & 1
            set_f = (w >> 29) & 1
            # SP vs XZR rules: ADD/SUB (non-S) treat rn/rd 31 as SP; SUBS treats rd 31 as XZR and rn 31 as SP.
            a = self.x[rn] if rn == 31 else self._gx(rn)
            if is_sub:
                res = self._set_flags_sub64(a, imm) if set_f else ((a - imm) & MASK64)
            else:
                res = (a + imm) & MASK64
            if set_f:
                self._sx(rd, res)
            else:
                self.x[rd] = res & MASK64
            return
        # ADD / SUB extended register (SP, UXTX #0): 0x8B206000 / 0xCB206000
        if (w & 0xFFE0FC00) in (0x8B206000, 0xCB206000):
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            a = self.x[rn] if rn == 31 else self._gx(rn)
            b = self._gx(rm)
            res = ((a - b) if (w & 0x40000000) else (a + b)) & MASK64
            self.x[rd] = res
            return
        # ADD / SUB / SUBS / CMP (shifted register, 64-bit, shift=0)
        if (w & 0x9F20FC00) in (0x8B000000, 0xCB000000, 0xEB000000):
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            a = self._gx(rn)
            b = self._gx(rm)
            if (w & 0xFF20FC00) == 0xEB000000:
                res = self._set_flags_sub64(a, b)
                self._sx(rd, res)
            elif (w & 0xFF20FC00) == 0xCB000000:
                self._sx(rd, a - b)
            else:
                self._sx(rd, a + b)
            return
        # Logical ORR / AND (imm) / BIC
        if (w & 0xFFE0FC00) == 0xAA000000:
            self._sx(w & 0x1F, self._gx((w >> 5) & 0x1F) | self._gx((w >> 16) & 0x1F))
            return
        if (w & 0xFFE0FC00) == 0x8A000000:
            self._sx(w & 0x1F, self._gx((w >> 5) & 0x1F) & self._gx((w >> 16) & 0x1F))
            return
        if (w & 0xFFE0FC00) == 0x8A200000:
            self._sx(w & 0x1F, self._gx((w >> 5) & 0x1F) & (~self._gx((w >> 16) & 0x1F)))
            return
        if (w & 0xFFE0FC00) == 0xCA000000:
            self._sx(w & 0x1F, self._gx((w >> 5) & 0x1F) ^ self._gx((w >> 16) & 0x1F))
            return
        if (w & 0xFFFFFC00) in (0x92400000, 0x92400400, 0x92400800, 0x92400C00, 0x92401000, 0x92401400, 0x92401800, 0x92401C00):
            mask = {0x92400000: 1, 0x92400400: 3, 0x92400800: 7, 0x92400C00: 15, 0x92401000: 31, 0x92401400: 63, 0x92401800: 127, 0x92401C00: 255}[w & 0xFFFFFC00]
            self._sx(w & 0x1F, self._gx((w >> 5) & 0x1F) & mask)
            return
        # UBFM (LSR / LSL immediate 64-bit)
        if (w & 0xFFC00000) == 0xD3400000:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            imms = (w >> 10) & 0x3F
            immr = (w >> 16) & 0x3F
            v = self._gx(rn)
            if imms == 63:  # LSR
                self._sx(rd, v >> immr)
            elif imms < immr:  # LSL
                sh = 64 - immr
                self._sx(rd, (v << sh) & MASK64)
            else:
                self._sx(rd, (v >> immr) & ((1 << (imms - immr + 1)) - 1))
            return
        # SBFM -> SXTW (0x93407C00)
        if (w & 0xFFFFFC00) == 0x93407C00:
            self._sx(w & 0x1F, s32(self._gx((w >> 5) & 0x1F)) & MASK64)
            return
        # Variable shifts LSLV / LSRV / UDIV / SDIV
        if (w & 0xFFE0FC00) in (0x9AC02000, 0x9AC02400, 0x9AC00800, 0x9AC00C00):
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            op = w & 0xFFE0FC00
            a, b = self._gx(rn), self._gx(rm)
            if op == 0x9AC02000:
                self._sx(rd, (a << (b & 63)) & MASK64)
            elif op == 0x9AC02400:
                self._sx(rd, a >> (b & 63))
            elif op == 0x9AC00800:
                self._sx(rd, 0 if b == 0 else a // b)
            else:
                sa, sb = s64(a), s64(b)
                if sb == 0:
                    self._sx(rd, 0)
                else:
                    q = abs(sa) // abs(sb)
                    self._sx(rd, q if (sa < 0) == (sb < 0) else -q)
            return
        # MADD / MSUB / MUL (64-bit)
        if (w & 0xFFE00000) == 0x9B000000:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            ra = (w >> 10) & 0x1F
            rm = (w >> 16) & 0x1F
            is_sub = (w >> 15) & 1
            prod = (self._gx(rn) * self._gx(rm)) & MASK64
            acc = self._gx(ra)
            self._sx(rd, (acc - prod) if is_sub else (acc + prod))
            return
        # LDAR W / STLR W (32-bit acquire/release)
        if (w & 0xFFFFFC00) == 0x88DFFC00:
            rt = w & 0x1F; rn = (w >> 5) & 0x1F
            self._sx(rt, self.mem.read_u32(self._gx(rn)))
            return
        if (w & 0xFFFFFC00) == 0x889FFC00:
            rt = w & 0x1F; rn = (w >> 5) & 0x1F
            self.mem.write_u32(self._gx(rn), self._gx(rt) & 0xFFFFFFFF)
            return
        # EOR Xd, Xn, #1 (logical imm N=1, immr=0, imms=0)
        if (w & 0xFFFFFC00) == 0xD2400000:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            self._sx(rd, self._gx(rn) ^ 1)
            return
        # UMULH
        if (w & 0xFFE0FC00) == 0x9BC07C00:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            self._sx(rd, ((self._gx(rn) * self._gx(rm)) >> 64) & MASK64)
            return
        # CSEL
        if (w & 0xFFE00C00) == 0x9A800000:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            cond = (w >> 12) & 0xF
            self._sx(rd, self._gx(rn) if self._cond(cond) else self._gx(rm))
            return
        # CSINC (CSET)
        if (w & 0xFFE00C00) == 0x9A800400:
            rd = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            cond = (w >> 12) & 0xF
            self._sx(rd, self._gx(rn) if self._cond(cond) else (self._gx(rm) + 1))
            return
        # LDR X [xn, xm] (unscaled byte register offset)
        if (w & 0xFFE0FC00) == 0xF8606800:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            self._sx(rt, self.mem.read_u64(self._gx(rn) + self._gx(rm)))
            return
        # LDADD (64-bit atomic add)
        if (w & 0xFFE0FC00) == 0xF8200000:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            rs = (w >> 16) & 0x1F
            addr = self.x[rn] if rn == 31 else self._gx(rn)
            old = self.mem.read_u64(addr)
            self.mem.write_u64(addr, (old + self._gx(rs)) & MASK64)
            self._sx(rt, old)
            return
        # LDR/STR unsigned imm 64-bit
        if (w & 0xFFC00000) in (0xF9400000, 0xF9000000):
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 8
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + off
            if w & 0x00400000:
                self._sx(rt, self.mem.read_u64(addr))
            else:
                self.mem.write_u64(addr, self._gx(rt))
            return
        # LDR W unsigned imm 32-bit
        if (w & 0xFFC00000) == 0xB9400000:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 4
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + off
            self._sx(rt, self.mem.read_u32(addr))
            return
        # STRB [xn] (imm 0) / STR X post #8 / pre #-16 / LDR post #16
        if (w & 0xFFC00000) == 0x39000000:
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            off = (w >> 10) & 0xFFF
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + off
            self.mem.write_u8(addr, self._gx(rt))
            return
        if (w & 0xFFE00C00) in (0xF8000400, 0xF8000C00, 0xF8400400):
            rt = w & 0x1F
            rn = (w >> 5) & 0x1F
            imm = (w >> 12) & 0x1FF
            if imm >= 256:
                imm -= 512
            base = self.x[rn] if rn == 31 else self._gx(rn)
            is_pre = bool(w & 0x800)
            is_load = bool(w & 0x00400000)
            addr = base + imm if is_pre else base
            if is_load:
                self._sx(rt, self.mem.read_u64(addr))
            else:
                self.mem.write_u64(addr, self._gx(rt))
            self.x[rn] = (base + imm) & MASK64
            return
        # Register-offset scalar loads/stores
        if (w & 0xFFE0EC00) == 0xF8606800:  # LDR X [xn, xm, lsl #0/3]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            sh = 3 if (w & 0x1000) else 0
            self._sx(rt, self.mem.read_u64(self._gx(rn) + (self._gx(rm) << sh)))
            return
        if (w & 0xFFE0EC00) == 0xF8206800:  # STR X [xn, xm, lsl #0/3]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            sh = 3 if (w & 0x1000) else 0
            self.mem.write_u64(self._gx(rn) + (self._gx(rm) << sh), self._gx(rt))
            return
        if (w & 0xFFE0EC00) == 0xB8A06800:  # LDRSW [xn, xm, lsl #0/2] (note jyyk uses 0xB8A07800 -> sh=2!)
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            sh = 2 if (w & 0x1000) else 0
            self._sx(rt, s32(self.mem.read_u32(self._gx(rn) + (self._gx(rm) << sh))) & MASK64)
            return
        if (w & 0xFFE0EC00) == 0x78606800:  # LDRH [xn, xm, lsl #0/1]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            sh = 1 if (w & 0x1000) else 0
            self._sx(rt, int.from_bytes(self.mem.read_bytes(self._gx(rn) + (self._gx(rm) << sh), 2), "little"))
            return
        if (w & 0xFFE0EC00) == 0x78206800:  # STRH [xn, xm, lsl #0/1]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            sh = 1 if (w & 0x1000) else 0
            self.mem.write_bytes(self._gx(rn) + (self._gx(rm) << sh), (self._gx(rt) & 0xFFFF).to_bytes(2, "little"))
            return
        if (w & 0xFFE0FC00) == 0xB8606800:  # LDR W [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rt, self.mem.read_u32(self._gx(rn) + self._gx(rm)))
            return
        if (w & 0xFFE0FC00) == 0x38606800:  # LDRB [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rt, self.mem.read_u8(self._gx(rn) + self._gx(rm)))
            return
        if (w & 0xFFE0FC00) == 0x38A06800:  # LDRSB X [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rt, s8(self.mem.read_u8(self._gx(rn) + self._gx(rm))) & MASK64)
            return
        if (w & 0xFFE0FC00) == 0x38206800:  # STRB [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.mem.write_u8(self._gx(rn) + self._gx(rm), self._gx(rt))
            return
        # PRFM (prefetch hint) -> NOP
        if (w & 0xFFC00000) == 0xF9800000:
            return
        if (w & 0xFFC00000) == 0xAC400000:  # LDNP Q1, Q2, [xn, #imm7*16]
            rt1, rn, rt2 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40: imm7 -= 0x80
            base = self._gx(rn) + imm7 * 16
            self.v[rt1][:] = self.mem.read_bytes(base, 16)
            self.v[rt2][:] = self.mem.read_bytes(base + 16, 16)
            return
        # FP scalar LDR/STR S, D, and Q
        if (w & 0xFFC00000) == 0xFD400000:  # LDR D [xn, #off]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 8
            base = self.x[rn] if rn == 31 else self._gx(rn)
            self.v[rt][:] = self.mem.read_bytes(base + off, 8) + bytes(8)
            return
        if (w & 0xFFC00000) == 0xBD400000:  # LDR S [xn, #off]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 4
            base = self.x[rn] if rn == 31 else self._gx(rn)
            val = self.mem.read_u32(base + off)
            self.v[rt][:] = struct.pack("<I", val) + bytes(12)
            return
        if (w & 0xFFE00C00) == 0xBC000400:  # STR S [xn], #simm9 (post-index)
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            imm9 = (w >> 12) & 0x1FF
            if imm9 & 0x100: imm9 -= 0x200
            addr = self.x[rn] if rn == 31 else self._gx(rn)
            self.mem.write_u32(addr, struct.unpack_from("<I", self.v[rt], 0)[0])
            self._sx(rn, (addr + imm9) & MASK64)
            return
        if (w & 0xFFC00000) == 0xBD000000:  # STR S [xn, #off]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 4
            base = self.x[rn] if rn == 31 else self._gx(rn)
            self.mem.write_u32(base + off, struct.unpack_from("<I", self.v[rt], 0)[0])
            return
        if (w & 0xFFE0FC00) == 0xBC606800:  # LDR S [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            val = self.mem.read_u32(self._gx(rn) + self._gx(rm))
            self.v[rt][:] = struct.pack("<I", val) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0xB8206800:  # STR W [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.mem.write_u32(self._gx(rn) + self._gx(rm), self._gx(rt) & MASK32)
            return
        if (w & 0xFFE0FC00) == 0xBC206800:  # STR S [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.mem.write_u32(self._gx(rn) + self._gx(rm), struct.unpack_from("<I", self.v[rt], 0)[0])
            return
        if (w & 0xFFC00000) in (0x3DC00000, 0x3D800000):  # LDR/STR Q [xn, #off]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 16
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + off
            if w & 0x00400000:
                self.v[rt][:] = self.mem.read_bytes(addr, 16)
            else:
                self.mem.write_bytes(addr, bytes(self.v[rt]))
            return
        if (w & 0xFFE0FC00) in (0x3CE06800, 0x3CA06800):  # LDR/STR Q [xn, xm]
            rt, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            addr = self._gx(rn) + self._gx(rm)
            if w & 0x00400000:
                self.v[rt][:] = self.mem.read_bytes(addr, 16)
            else:
                self.mem.write_bytes(addr, bytes(self.v[rt]))
            return
        # LDP/STP Qt1, Qt2, [xn, #imm] (signed offset, imm in -1024..1008 step 16)
        if (w & 0xFFC00000) in (0xAD400000, 0xAD000000):
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            rt2 = (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40:
                imm7 -= 0x80
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + imm7 * 16
            if w & 0x00400000:
                self.v[rt][:] = self.mem.read_bytes(addr, 16)
                self.v[rt2][:] = self.mem.read_bytes(addr + 16, 16)
            else:
                self.mem.write_bytes(addr, bytes(self.v[rt]))
                self.mem.write_bytes(addr + 16, bytes(self.v[rt2]))
            return
        # LD2 {vt.4s, vt+1.4s}, [xn]
        if (w & 0xFFFFFC00) == 0x4C408800:
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            raw = self.mem.read_bytes(self._gx(rn), 32)
            a, b = bytearray(), bytearray()
            for i in range(4):
                a.extend(raw[8 * i:8 * i + 4])
                b.extend(raw[8 * i + 4:8 * i + 8])
            self.v[rt][:] = a
            self.v[(rt + 1) & 31][:] = b
            return
        # UZP1 vd.8h, vn.8h, vm.8h
        if (w & 0xFFE0FC00) == 0x4E401800:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            src = bytes(self.v[rn]) + bytes(self.v[rm])
            out = bytearray()
            for i in range(0, 16, 2):
                out.extend(src[2 * i:2 * i + 2])
            self.v[rd][:] = out
            return
        # UZP1 vd.16b, vn.16b, vm.16b
        if (w & 0xFFE0FC00) == 0x4E001800:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            src = bytes(self.v[rn]) + bytes(self.v[rm])
            self.v[rd][:] = bytes(src[2 * i] for i in range(16))
            return
        # UZP2 vd.16b, vn.16b, vm.16b
        if (w & 0xFFE0FC00) == 0x4E005800:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            src = bytes(self.v[rn]) + bytes(self.v[rm])
            self.v[rd][:] = bytes(src[2 * i + 1] for i in range(16))
            return
        # SMAX / SMIN vd.4s, vn.4s, vm.4s
        if (w & 0xFFE0FC00) == 0x4EA06400:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = [s32(x) for x in self._vu32(rn)]
            b = [s32(x) for x in self._vu32(rm)]
            self._set_vu32(rd, [max(a[i], b[i]) & MASK32 for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4EA06C00:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = [s32(x) for x in self._vu32(rn)]
            b = [s32(x) for x in self._vu32(rm)]
            self._set_vu32(rd, [min(a[i], b[i]) & MASK32 for i in range(4)])
            return
        # ZIP1 vd.4h, vn.4h, vm.4h
        if (w & 0xFFE0FC00) == 0x0E403800:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = bytes(self.v[rn]), bytes(self.v[rm])
            out = bytearray(16)
            for i in range(2):
                out[4 * i:4 * i + 2] = a[2 * i:2 * i + 2]
                out[4 * i + 2:4 * i + 4] = b[2 * i:2 * i + 2]
            self.v[rd][:] = out
            return
        # LDR Ht, [xn, #imm12*2]
        if (w & 0xFFC00000) == 0x7D400000:
            rt, rn, imm12 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0xFFF
            addr = (self.x[rn] if rn == 31 else self._gx(rn)) + imm12 * 2
            self.v[rt][:] = self.mem.read_bytes(addr, 2) + bytes(14)
            return
        # LD1 {vt.16b}, [xn] / LD1 {vt..vt+3.16b}, [xn], #64 / LD1R
        if (w & 0xFFFFFC00) == 0x4C407000:
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rt][:] = self.mem.read_bytes(self._gx(rn), 16)
            return
        if (w & 0xFFFFFC00) == 0x4CDF2000:  # ld1x4 post #64
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            base = self._gx(rn)
            for k in range(4):
                self.v[(rt + k) & 31][:] = self.mem.read_bytes(base + 16 * k, 16)
            self._sx(rn, base + 64)
            return
        if (w & 0xFFFFFC00) == 0x4D40C800:  # ld1r {vt.4s}, [xn]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            val = self.mem.read_bytes(self._gx(rn), 4)
            self.v[rt][:] = val * 4
            return
        if (w & 0xFFFFFC00) == 0x4D40C400:  # ld1r {vt.8h}, [xn]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            val = self.mem.read_bytes(self._gx(rn), 2)
            self.v[rt][:] = val * 8
            return
        # Scalar FP f64 (double) ops
        if (w & 0xFFE0FC00) in (0x1E600800, 0x1E601800, 0x1E602800, 0x1E603800):
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<d", self.v[rn], 0)[0]
            b = struct.unpack_from("<d", self.v[rm], 0)[0]
            op = w & 0xFFE0FC00
            if op == 0x1E600800: r = a * b
            elif op == 0x1E601800:
                if b == 0.0:
                    r = math.copysign(math.inf, a) if a != 0.0 else math.nan
                else:
                    r = a / b
            elif op == 0x1E602800: r = a + b
            else: r = a - b
            self.v[rd][:] = struct.pack("<d", r) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x1E614000:  # fneg d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            u = struct.unpack_from("<Q", self.v[rn], 0)[0] ^ (1 << 63)
            self.v[rd][:] = struct.pack("<Q", u) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x1E60C000:  # fabs d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            u = struct.unpack_from("<Q", self.v[rn], 0)[0] & ((1 << 63) - 1)
            self.v[rd][:] = struct.pack("<Q", u) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x1E604000:  # fmov d, d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][:8]) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x9E670000:  # fmov d, x
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<Q", self._gx(rn)) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x9E660000:  # fmov x, d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, struct.unpack_from("<Q", self.v[rn], 0)[0])
            return
        if (w & 0xFFFFFC00) == 0x9E620000:  # scvtf d, x
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<d", float(s64(self._gx(rn)))) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x9E780000:  # fcvtzs x, d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            d = struct.unpack_from("<d", self.v[rn], 0)[0]
            if math.isnan(d): iv = 0
            elif d >= float(2**63 - 1): iv = 2**63 - 1
            elif d <= float(-(2**63)): iv = -(2**63)
            else: iv = int(d)
            self._sx(rd, iv & MASK64)
            return
        if (w & 0xFFFFFC00) == 0x9E600000:  # fcvtns x, d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            d = struct.unpack_from("<d", self.v[rn], 0)[0]
            if math.isnan(d): iv = 0
            elif d >= float(2**63 - 1): iv = 2**63 - 1
            elif d <= float(-(2**63)): iv = -(2**63)
            else: iv = round(d)
            self._sx(rd, iv & MASK64)
            return
        if (w & 0xFFE0FC00) == 0x1E602000 or (w & 0xFFFFFC00) == 0x1E602008:  # fcmp d, d / #0.0
            rn = (w >> 5) & 0x1F
            a = struct.unpack_from("<d", self.v[rn], 0)[0]
            b = 0.0 if (w & 8) else struct.unpack_from("<d", self.v[(w >> 16) & 0x1F], 0)[0]
            if math.isnan(a) or math.isnan(b):
                self.N, self.Z, self.C, self.V = 0, 0, 1, 1
            elif a == b:
                self.N, self.Z, self.C, self.V = 0, 1, 1, 0
            elif a < b:
                self.N, self.Z, self.C, self.V = 1, 0, 0, 0
            else:
                self.N, self.Z, self.C, self.V = 0, 0, 1, 0
            return
        # Scalar FP ops
        if (w & 0xFFE0FC00) in (0x1E200800, 0x1E201800, 0x1E202800, 0x1E203800, 0x1E204800, 0x1E205800):
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            op = w & 0xFFE0FC00
            if op == 0x1E200800: r = a * b
            elif op == 0x1E201800:
                if b == 0.0:
                    r = math.copysign(math.inf, a) if a != 0.0 else math.nan
                else:
                    r = a / b
            elif op == 0x1E202800: r = a + b
            elif op == 0x1E203800: r = a - b
            elif op == 0x1E204800: r = max(a, b) if (not math.isnan(a) and not math.isnan(b)) else (b if math.isnan(a) else a)
            else: r = min(a, b) if (not math.isnan(a) and not math.isnan(b)) else (b if math.isnan(a) else a)
            self.v[rd][:] = struct.pack("<f", r) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E20C000:  # fabs s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            u = struct.unpack_from("<I", self.v[rn], 0)[0] & 0x7FFFFFFF
            self.v[rd][:] = struct.pack("<I", u) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E204000:  # fmov s, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][:4]) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E270000:  # fmov s, w
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<I", self._gx(rn) & MASK32) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E260000:  # fmov w, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, struct.unpack_from("<I", self.v[rn], 0)[0])
            return
        if (w & 0xFFFFFC00) == 0x1E220000:  # scvtf s, w
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<f", float(s32(self._gx(rn)))) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E624000:  # fcvt s, d
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            d = struct.unpack_from("<d", self.v[rn], 0)[0]
            self.v[rd][:] = struct.pack("<f", d) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E22C000:  # fcvt d, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            s = struct.unpack_from("<f", self.v[rn], 0)[0]
            self.v[rd][:] = struct.pack("<d", float(s)) + bytes(8)
            return
        if (w & 0xFFFFFC00) == 0x1EE24000:  # fcvt s, h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            h = struct.unpack_from("<H", self.v[rn], 0)[0]
            self.v[rd][:] = struct.pack("<I", f16_to_f32_u32(h)) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E21C000:  # fsqrt s, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            s = struct.unpack_from("<f", self.v[rn], 0)[0]
            self.v[rd][:] = struct.pack("<f", math.sqrt(s) if s >= 0.0 else float("nan")) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E200000:  # fcvtns w, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            f = struct.unpack_from("<f", self.v[rn], 0)[0]
            self._sx(rd, round_half_even_i32(f) & MASK32)
            return
        if (w & 0xFFE0FC00) == 0x1E202000 or (w & 0xFFFFFC00) == 0x1E202008:  # fcmp s, s / #0.0
            rn = (w >> 5) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = 0.0 if (w & 8) else struct.unpack_from("<f", self.v[(w >> 16) & 0x1F], 0)[0]
            if math.isnan(a) or math.isnan(b):
                self.N, self.Z, self.C, self.V = 0, 0, 1, 1
            elif a == b:
                self.N, self.Z, self.C, self.V = 0, 1, 1, 0
            elif a < b:
                self.N, self.Z, self.C, self.V = 1, 0, 0, 0
            else:
                self.N, self.Z, self.C, self.V = 0, 0, 1, 0
            return
        # NEON ops
        if (w & 0xFFE0FC00) == 0x6E201C00:  # eor.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(a ^ b for a, b in zip(self.v[rn], self.v[rm]))
            return
        if (w & 0xFFE0FC00) == 0x4E201C00:  # and.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(a & b for a, b in zip(self.v[rn], self.v[rm]))
            return
        if (w & 0xFFFFFC00) == 0x6F0C0400:  # ushr.16b #4
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = bytes(b >> 4 for b in self.v[rn])
            return
        if (w & 0xFFF8FC00) == 0x4F00E400:  # movi.16b imm8
            rd = w & 0x1F
            imm = (((w >> 16) & 7) << 5) | ((w >> 5) & 31)
            self.v[rd][:] = bytes([imm]) * 16
            return
        if (w & 0xFFE0FC00) == 0x4E000000:  # tbl.16b {vn}, vm
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            tab = bytes(self.v[rn])
            self.v[rd][:] = bytes(tab[i] if i < 16 else 0 for i in self.v[rm])
            return
        if (w & 0xFFE0FC00) == 0x4E809400:  # sdot.4s vd, vn.16b, vm.16b
            if self.forbid_sdot:
                raise RuntimeError(f"SIGILL: SDOT.4s executed on ARMv8.0 CPU at pc=0x{pc:x}")
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            acc = self._vu32(rd)
            a, b = self.v[rn], self.v[rm]
            for i in range(4):
                s = sum(s8(a[4 * i + j]) * s8(b[4 * i + j]) for j in range(4))
                acc[i] = (s32(acc[i]) + s) & MASK32
            self._set_vu32(rd, acc)
            return
        if (w & 0xFFE0FC00) == 0x4EA09400:  # mla.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            d, a, b = self._vu32(rd), self._vu32(rn), self._vu32(rm)
            self._set_vu32(rd, [(d[i] + a[i] * b[i]) & MASK32 for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4EA09C00:  # mul.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vu32(rn), self._vu32(rm)
            self._set_vu32(rd, [(a[i] * b[i]) & MASK32 for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4EA0BC00:  # addp.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vu32(rn), self._vu32(rm)
            self._set_vu32(rd, [(a[0] + a[1]) & MASK32, (a[2] + a[3]) & MASK32, (b[0] + b[1]) & MASK32, (b[2] + b[3]) & MASK32])
            return
        if (w & 0xFFFFFC00) == 0x4E202800:  # saddlp vd.8h, vn.16b
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            bs = [b - 256 if b >= 128 else b for b in self.v[rn]]
            self.v[rd][:] = struct.pack("<8h", *[bs[2 * i] + bs[2 * i + 1] for i in range(8)])
            return
        if (w & 0xFFFFFC00) == 0x4E602800:  # saddlp vd.4s, vn.8h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            hs = struct.unpack_from("<8h", self.v[rn], 0)
            self.v[rd][:] = struct.pack("<4i", *[hs[2 * i] + hs[2 * i + 1] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x6E208400:  # sub vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes((self.v[rn][i] - self.v[rm][i]) & 0xFF for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x4EA0D400:  # fsub vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] - b[i] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x1E200800:  # fmul sd, sn, sm
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", a * b) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E220000:  # scvtf sd, wn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            val = float(s32(self._gx(rn) & MASK32))
            self.v[rd][:] = struct.pack("<f", val) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x4E040400:  # dup vd.4s, vn.s[0]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            val = self.v[rn][:4]
            self.v[rd][:] = val * 4
            return
        if (w & 0xFFFFFC00) == 0x4E040C00:  # dup vd.4s, wn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            val = struct.pack("<I", self._gx(rn) & MASK32)
            self.v[rd][:] = val * 4
            return
        if (w & 0xFFE0FC00) == 0x6E20FC00:  # fdiv vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] / b[i] if b[i] != 0.0 else math.copysign(float("inf"), a[i]) for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4E20CC00:  # fmla vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            d, a, b = self._vf32(rd), self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [d[i] + a[i] * b[i] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x6E20F400:  # fmax? skip; 0x4E20F400 = fmax.4s, 0x4EA0F400 = fmin.4s
            pass
        if (w & 0xFFE0FC00) == 0x4E20F400:  # fmax vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [max(a[i], b[i]) for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4EA0F400:  # fmin vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [min(a[i], b[i]) for i in range(4)])
            return
        if (w & 0xFFFFFC00) == 0x6EA0F800:  # fneg vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._set_vf32(rd, [-x for x in self._vf32(rn)])
            return
        if (w & 0xFFFFFC00) == 0x4EA0F800:  # fabs vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._set_vf32(rd, [abs(x) for x in self._vf32(rn)])
            return
        if (w & 0xFFFFFC00) == 0x4E218800:  # frintn vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._set_vf32(rd, [float(round(x)) if math.isfinite(x) else x for x in self._vf32(rn)])
            return
        if (w & 0xFFFFFC00) == 0x4EA1B800:  # fcvtzs vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            out = []
            for x in self._vf32(rn):
                if math.isnan(x): out.append(0)
                elif x >= 2147483647.0: out.append(2147483647)
                elif x <= -2147483648.0: out.append(-2147483648)
                else: out.append(int(x))
            self._set_vu32(rd, [v & MASK32 for v in out])
            return
        if (w & 0xFFE0FC00) == 0x4F205400 or (w & 0xFFFFFC00) == 0x4F375400:  # shl vd.4s, vn.4s, #imm
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            sh = ((w >> 16) & 0x7F) - 32
            self._set_vu32(rd, [(u << sh) & MASK32 for u in self._vu32(rn)])
            return
        if (w & 0xFFFFFC00) == 0x4E21A800:  # fcvtns vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._set_vu32(rd, [round_half_even_i32(x) & MASK32 for x in self._vf32(rn)])
            return
        if (w & 0xFFFFFC00) == 0x1E380000:  # fcvtzs w, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            f = struct.unpack_from("<f", self.v[rn], 0)[0]
            if math.isnan(f): iv = 0
            elif f >= 2147483647.0: iv = 2147483647
            elif f <= -2147483648.0: iv = -2147483648
            else: iv = int(f)
            self._sx(rd, iv & MASK32)
            return
        if (w & 0xFFFFFC00) == 0x1E260000:  # fmov w, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, struct.unpack_from("<I", self.v[rn], 0)[0])
            return
        if (w & 0xFFFFFC00) == 0x1E270000:  # fmov s, w
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<I", self._gx(rn) & MASK32) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E214000:  # fneg s, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<f", -struct.unpack_from("<f", self.v[rn], 0)[0]) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E204000:  # fmov s, s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = self.v[rn][:4] + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E202008:  # fcmp s, #0.0
            rn = (w >> 5) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            self._set_fcmp(a, 0.0)
            return
        if (w & 0xFFFFFC00) == 0x1E602008:  # fcmp d, #0.0
            rn = (w >> 5) & 0x1F
            a = struct.unpack_from("<d", self.v[rn], 0)[0]
            self._set_fcmp(a, 0.0)
            return
        if (w & 0xFFE0FC00) == 0x1E204800:  # fmax s, s, s? no 0x1E204800 is fmax, 0x1E205800 is fmin
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", max(a, b)) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x1E205800:  # fmin s, s, s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", min(a, b)) + bytes(12)
            return
        if (w & 0xFFC00000) == 0x53000000:  # UBFM W (lsl/lsr w)
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            immr, imms = (w >> 16) & 0x3F, (w >> 10) & 0x3F
            val = self._gx(rn) & MASK32
            if imms >= immr:
                res = (val >> immr) & ((1 << (imms - immr + 1)) - 1)
            else:
                res = ((val & ((1 << (imms + 1)) - 1)) << (32 - immr)) & MASK32
            self._sx(rd, res)
            return
        if (w & 0xFFC00000) == 0x13000000:  # SBFM W
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            immr, imms = (w >> 16) & 0x3F, (w >> 10) & 0x3F
            val = self._gx(rn) & MASK32
            if imms >= immr:
                width = imms - immr + 1
                res = (val >> immr) & ((1 << width) - 1)
                if res & (1 << (width - 1)): res -= (1 << width)
            else:
                res = (val & ((1 << (imms + 1)) - 1)) << (32 - immr)
                if res & (1 << 31): res -= (1 << 32)
            self._sx(rd, res & MASK64)
            return
        if (w & 0xFFE0FC00) == 0x1B000000:  # MADD W
            pass
        if (w & 0xFFE00000) == 0x1F000000:  # FMADD S
            rd, rn, rm, ra = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F, (w >> 10) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            c = struct.unpack_from("<f", self.v[ra], 0)[0]
            self.v[rd][:] = struct.pack("<f", a * b + c) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x1E201C00:  # invalid placeholder
            pass
        if (w & 0xFFE0FC00) == 0x0E040400:  # DUP Vd.2S, Vn.S[0]
            pass
        if (w & 0xFFFFFC00) == 0x4E040400:  # dup vd.4s, vn.s[0]
            pass
        if (w & 0xFFE0FC00) == 0x4E20DC00:  # FMUL Vd.4S, Vn.4S, Vm.4S
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] * b[i] for i in range(4)])
            return
        if (w & 0xFFE7FC00) == 0x4E041C00:  # ins vd.s[lane], wn (GP reg to vector lane!)
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            lane = (w >> 19) & 3
            self.v[rd][lane * 4 : lane * 4 + 4] = struct.pack("<I", self._gx(rn) & MASK32)
            return
        if (w & 0xFFFE0000) == 0x4E040000:
            pass
        if (w & 0xFF9F0000) == 0x6E040000:  # dup/ins other variants
            pass
        if (w & 0xFFE78400) == 0x6E040400:  # ins vd.s[dst], vn.s[src]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            dst = (w >> 19) & 3
            src = (w >> 13) & 3
            self.v[rd][dst * 4 : dst * 4 + 4] = self.v[rn][src * 4 : src * 4 + 4]
            return
        if (w & 0xFFE08400) == 0x6E080400:  # ins vd.d[dst], vn.d[src]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            dst = (w >> 20) & 1
            src = (w >> 14) & 1
            self.v[rd][dst * 8 : dst * 8 + 8] = self.v[rn][src * 8 : src * 8 + 8]
            return
        if (w & 0xFFFFFC00) == 0x4E081C00:  # ins vd.d[0], vn.d[0]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][0:8] = self.v[rn][0:8]
            return
        if (w & 0xFFE0FC00) == 0x4EA01C00:  # orr vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][i] | self.v[rm][i] for i in range(16))
            return
        if (w & 0x9F000000) == 0x10000000:  # ADR Xd, #imm21
            rd = w & 0x1F
            imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
            if imm & (1 << 20): imm -= (1 << 21)
            self._sx(rd, (pc + imm) & MASK64)
            return
        if (w & 0xFFFFFC00) == 0x6F0C0400:  # USHR Vd.16B, Vn.16B, #4
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = bytes((self.v[rn][i] >> 4) & 0xFF for i in range(16))
            return
        if (w & 0xFFF8FC00) == 0x4F00E400:  # MOVI Vd.16B, #imm8
            rd = w & 0x1F
            imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 0x1F)
            self.v[rd][:] = bytes([imm8] * 16)
            return
        if (w & 0xFFE0FC00) == 0x4E201C00:  # and vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][i] & self.v[rm][i] for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x6E201C00:  # eor vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][i] ^ self.v[rm][i] for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x4E20D400:  # FADD Vd.4S, Vn.4S, Vm.4S
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] + b[i] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x0E208400:  # ADD? no 0x4E20D400 covers fadd
            pass
        if (w & 0xFFFFFC00) == 0x5E200400:  # skip
            pass
        if (w & 0xFFE0FC00) == 0x1E202800:  # fadd s, s, s
            pass
        if (w & 0xFFFFFC00) == 0x1E602000:  # fcmp d, d
            pass
        if (w & 0xFFE00000) == 0x4F800000:  # FMUL Vd.4S, Vn.4S, Vm.S[idx]
            pass
        if (w & 0xFFFFFC00) == 0x1E204000:
            pass
        if (w & 0xFFE00000) == 0x4E809400:  # handled earlier
            pass
        if (w & 0xFFC00000) == 0xB9400000:  # LDR W [Xn|SP, #uimm*4]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 4
            base = (self.x[31] & MASK64) if rn == 31 else self._gx(rn)
            self._sx(rt, self.mem.read_u32(base + off))
            return
        if (w & 0xFFC00000) == 0xB9000000:  # STR W [Xn|SP, #uimm*4]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 4
            base = (self.x[31] & MASK64) if rn == 31 else self._gx(rn)
            self.mem.write_u32(base + off, self._gx(rt) & MASK32)
            return
        if (w & 0xFFE0FC00) == 0x1E201800:  # fdiv sd, sn, sm
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", a / b if b != 0.0 else math.copysign(float("inf"), a)) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x1E202800:  # fadd sd, sn, sm
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", a + b) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x1E203800:  # fsub sd, sn, sm
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            b = struct.unpack_from("<f", self.v[rm], 0)[0]
            self.v[rd][:] = struct.pack("<f", a - b) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x1E244000:  # frintn sd, sn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            a = struct.unpack_from("<f", self.v[rn], 0)[0]
            self.v[rd][:] = struct.pack("<f", float(round(a)) if math.isfinite(a) else a) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x4E21B800:  # faddp? wait 4E21B800 check; faddv ignored
            pass
        if (w & 0xFFFFFC00) == 0x6E30F800:  # fmaxv s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<f", max(self._vf32(rn))) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x4E208400:  # add vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes((self.v[rn][i] + self.v[rm][i]) & 0xFF for i in range(16))
            return
        if (w & 0xFF8003E0) == 0x0F00E400:  # movi? skip
            pass
        if (w & 0xFFFFFC00) == 0x4E040400:
            pass
        if (w & 0xFFE0FC00) == 0x6EA0E400:  # fcmgt vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vu32(rd, [0xFFFFFFFF if a[i] > b[i] else 0 for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x6E601C00:  # bsl vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes((self.v[rn][i] & self.v[rd][i]) | (self.v[rm][i] & (~self.v[rd][i] & 0xFF)) for i in range(16))
            return
        if (w & 0xFFC00000) == 0x7D400000:  # LDR H [xn, #off]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = ((w >> 10) & 0xFFF) * 2
            self.v[rt][:] = self.mem.read_bytes(self._gx(rn) + off, 2) + bytes(14)
            return
        if (w & 0xFFC00000) == 0xA9800000:  # STP Xt1, Xt2, [Xn, #simm7*8]! (pre-index)
            rt1, rn, rt2 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40: imm7 -= 0x80
            addr = ((self.x[rn] if rn == 31 else self._gx(rn)) + imm7 * 8) & MASK64
            self.mem.write_u64(addr, self._gx(rt1))
            self.mem.write_u64(addr + 8, self._gx(rt2))
            if rn == 31: self.x[31] = addr
            else: self._sx(rn, addr)
            return
        if (w & 0xFFC00000) == 0xA8C00000:  # LDP Xt1, Xt2, [Xn], #simm7*8 (post-index)
            rt1, rn, rt2 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40: imm7 -= 0x80
            base = self.x[rn] if rn == 31 else self._gx(rn)
            self._sx(rt1, self.mem.read_u64(base))
            self._sx(rt2, self.mem.read_u64(base + 8))
            addr = (base + imm7 * 8) & MASK64
            if rn == 31: self.x[31] = addr
            else: self._sx(rn, addr)
            return
        if (w & 0xFFC00000) in (0xA9000000, 0xA9400000):  # STP/LDP Xt1, Xt2, [Xn, #simm7*8]
            rt1, rn, rt2 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40: imm7 -= 0x80
            addr = ((self.x[rn] if rn == 31 else self._gx(rn)) + imm7 * 8) & MASK64
            if w & 0x00400000:
                self._sx(rt1, self.mem.read_u64(addr))
                self._sx(rt2, self.mem.read_u64(addr + 8))
            else:
                self.mem.write_u64(addr, self._gx(rt1))
                self.mem.write_u64(addr + 8, self._gx(rt2))
            return
        if (w & 0xFFFFFC00) == 0x1EE24000:  # fcvt s, h
            pass
        if (w & 0xFFC00000) == 0x39800000:  # LDRSB Xt, [Xn, #imm12]
            rt, rn = w & 0x1F, (w >> 5) & 0x1F
            off = (w >> 10) & 0xFFF
            val = s8(self.mem.read_u8(self._gx(rn) + off))
            self._sx(rt, val & MASK64)
            return
        if (w & 0xFF800000) == 0x9AC00800 or (w & 0xFFE0FC00) == 0x9AC00800:  # UDIV X
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            d = self._gx(rm)
            self._sx(rd, (self._gx(rn) // d) if d else 0)
            return
        if (w & 0xFFFFFC00) == 0x0E043C00:  # UMOV Wd, Vn.S[0]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, self._vu32(rn)[0] & MASK32)
            return
        if (w & 0xFFFFFC00) == 0x0E0C3C00:  # UMOV Wd, Vn.S[1]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, self._vu32(rn)[1] & MASK32)
            return
        if (w & 0xFFFFFC00) == 0x0E143C00:  # UMOV Wd, Vn.S[2]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, self._vu32(rn)[2] & MASK32)
            return
        if (w & 0xFFFFFC00) == 0x0E1C3C00:  # UMOV Wd, Vn.S[3]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, self._vu32(rn)[3] & MASK32)
            return
        if (w & 0xFFE0FC00) == 0x4E083C00:  # UMOV Xd, Vn.D[0]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self._sx(rd, struct.unpack_from("<Q", self.v[rn], 0)[0])
            return
        if (w & 0xFFE0FC00) == 0x0E217800:  # FCVTL Vd.4S, Vn.4H
            pass
        if (w & 0xFFFFFC00) == 0x4E217800:  # FCVTL2 Vd.4S, Vn.8H
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            hs = struct.unpack_from("<4H", self.v[rn], 8)
            self._set_vu32(rd, [f16_to_f32_u32(h) for h in hs])
            return
        if (w & 0xFFFFFC00) == 0x4E082C00:
            pass
        if (w & 0xFFC00000) == 0xAD400000:  # LDP Q1, Q2, [Xn, #imm7*16]
            rt1, rn, rt2 = w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F
            imm7 = (w >> 15) & 0x7F
            if imm7 & 0x40: imm7 -= 0x80
            addr = ((self.x[rn] if rn == 31 else self._gx(rn)) + imm7 * 16) & MASK64
            self.v[rt1][:] = self.mem.read_bytes(addr, 16)
            self.v[rt2][:] = self.mem.read_bytes(addr + 16, 16)
            return
        if (w & 0xFFFFFC00) == 0x0F08A400 or (w & 0xFFFFFC00) == 0x4F08A400:  # SXTL/SXTL2 .8H
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            off = 8 if (w & 0x40000000) else 0
            bs = [s8(self.v[rn][off + i]) for i in range(8)]
            self.v[rd][:] = struct.pack("<8h", *bs)
            return
        if (w & 0xFFC00000) == 0xF9400000:  # LDR Xt, [Xn, #uimm*8]
            pass
        if (w & 0xFFC00000) == 0xF9000000:  # STR Xt, [Xn, #uimm*8]
            pass
        if (w & 0xFFE0FC00) == 0x4EA08400:  # add.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vu32(rn), self._vu32(rm)
            self._set_vu32(rd, [(a[i] + b[i]) & MASK32 for i in range(4)])
            return
        if (w & 0xFFFFFC00) == 0x4EB1B800:  # addv s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            s = sum(s32(x) for x in self._vu32(rn)) & MASK32
            self.v[rd][:] = struct.pack("<I", s) + bytes(12)
            return
        if (w & 0xFFFFFC00) == 0x4E042C00:  # smov xd, vn.s[0]
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            val = struct.unpack_from("<i", self.v[rn], 0)[0]
            self._sx(rd, val & MASK64)
            return
        if (w & 0xFFFFFC00) == 0x0E217800:  # fcvtl vd.4s, vn.4h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            hs = struct.unpack_from("<4H", self.v[rn], 0)
            self._set_vu32(rd, [f16_to_f32_u32(h) for h in hs])
            return
        if (w & 0xFFFFFC00) == 0x4E217800:  # fcvtl2 vd.4s, vn.8h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            hs = struct.unpack_from("<4H", self.v[rn], 8)
            self._set_vu32(rd, [f16_to_f32_u32(h) for h in hs])
            return
        if (w & 0xFFE0FC00) == 0x0E20C000:  # smull vd.8h, vn.8b, vm.8b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            out = [(s8(self.v[rn][i]) * s8(self.v[rm][i])) & 0xFFFF for i in range(8)]
            self.v[rd][:] = struct.pack("<8H", *out)
            return
        if (w & 0xFFE0FC00) == 0x4E20C000:  # smull2 vd.8h, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            out = [(s8(self.v[rn][8 + i]) * s8(self.v[rm][8 + i])) & 0xFFFF for i in range(8)]
            self.v[rd][:] = struct.pack("<8H", *out)
            return
        if (w & 0xFFFFFC00) == 0x4E602800:  # saddlp vd.4s, vn.8h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            hs = struct.unpack_from("<8h", self.v[rn], 0)
            self._set_vu32(rd, [(hs[2 * i] + hs[2 * i + 1]) & MASK32 for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4E201C00:  # and vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][i] & self.v[rm][i] for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x4EA01C00:  # orr vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(self.v[rn][i] | self.v[rm][i] for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x6E208400:  # sub vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes((self.v[rn][i] - self.v[rm][i]) & 0xFF for i in range(16))
            return
        if (w & 0xFFE0FC00) == 0x4E208C00:  # cmtst vd.16b, vn.16b, vm.16b
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self.v[rd][:] = bytes(0xFF if (self.v[rn][i] & self.v[rm][i]) else 0x00 for i in range(16))
            return
        if (w & 0xFFF8FC00) == 0x6F080400:  # ushr vd.16b, vn.16b, #shift
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            shift = 16 - ((w >> 16) & 0x7F)
            self.v[rd][:] = bytes((self.v[rn][i] >> shift) & 0xFF for i in range(16))
            return
        if (w & 0xFFF8FC00) == 0x4F085400:  # shl vd.16b, vn.16b, #shift
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            shift = ((w >> 16) & 0x7F) - 8
            self.v[rd][:] = bytes((self.v[rn][i] << shift) & 0xFF for i in range(16))
            return
        if (w & 0xFFFFFC00) == 0x4E010C00:  # dup vd.16b, wn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            bval = self._gx(rn) & 0xFF
            self.v[rd][:] = bytes([bval] * 16)
            return
        if (w & 0xFFFFFC00) == 0x4E080C00:  # dup vd.2d, xn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = struct.pack("<2Q", self._gx(rn), self._gx(rn))
            return
        if (w & 0xFFF8FC00) == 0x4F00E400:  # movi vd.16b, #imm8
            rd = w & 0x1F
            imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31)
            self.v[rd][:] = bytes([imm8] * 16)
            return
        if (w & 0xFFE08400) == 0x6E000000:  # ext vd.16b, vn.16b, vm.16b, #imm4
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            imm4 = (w >> 11) & 15
            cat = bytes(self.v[rn]) + bytes(self.v[rm])
            self.v[rd][:] = cat[imm4:imm4 + 16]
            return
        if (w & 0xFFFFFC00) == 0x4E21D800:  # scvtf vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            vals = [float(s32(x)) for x in self._vu32(rn)]
            self._set_vf32(rd, vals)
            return
        if (w & 0xFFE0FC00) == 0x6E20DC00:  # fmul vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] * b[i] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x4E20D400:  # fadd vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[i] + b[i] for i in range(4)])
            return
        if (w & 0xFFE0FC00) == 0x6E20D400:  # faddp vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            a, b = self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]])
            return
        if (w & 0xFFFFFC00) == 0x7E30D800:  # faddp sd, vn.2s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            a = self._vf32(rn)
            self.v[rd][:] = struct.pack("<f", a[0] + a[1]) + bytes(12)
            return
        if (w & 0xFFE0FC00) == 0x4E20CC00:  # fmla vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            d, a, b = self._vf32(rd), self._vf32(rn), self._vf32(rm)
            self._set_vf32(rd, [math.fma(a[i], b[i], d[i]) if hasattr(math, "fma") else (d[i] + a[i] * b[i]) for i in range(4)])
            return
        if (w & 0xFFC0F400) == 0x4F801000:  # fmla vd.4s, vn.4s, vm.s[idx] (M=bit20 is Rm[4])
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            idx = (((w >> 11) & 1) << 1) | ((w >> 21) & 1)
            d, a = self._vf32(rd), self._vf32(rn)
            bv = self._vf32(rm)[idx]
            # Round each intermediate to float32 like IEEE f32 fused/sep via struct pack
            self._set_vf32(rd, [d[i] + a[i] * bv for i in range(4)])
            return
        if (w & 0xFFFFFC00) in (0x0F08A400, 0x4F08A400):  # sshll / sshll2 8b->8h
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            off = 8 if (w & 0x40000000) else 0
            vals = [s8(self.v[rn][off + i]) for i in range(8)]
            self.v[rd][:] = struct.pack("<8h", *vals)
            return
        if (w & 0xFFFFFC00) in (0x0F10A400, 0x4F10A400):  # sshll / sshll2 4h->4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            off = 8 if (w & 0x40000000) else 0
            hs = struct.unpack_from("<4h", self.v[rn], off)
            self.v[rd][:] = struct.pack("<4i", *hs)
            return
        # ARMv8 SHA-256 + mov16b + rev32 + rev64
        if (w & 0xFFFFFC00) == 0xDAC00C00:  # rev xd, xn
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            val = self._gx(rn).to_bytes(8, "little")[::-1]
            self._sx(rd, int.from_bytes(val, "little"))
            return
        if (w & 0xFFE0FC00) == 0x4EA01C00:  # mov.16b (orr vn, vn)
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            self.v[rd][:] = self.v[rn][:]
            return
        if (w & 0xFFFFFC00) == 0x6E200800:  # rev32.16b
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            src = self.v[rn]
            out = bytearray(16)
            for i in range(0, 16, 4):
                out[i:i + 4] = src[i:i + 4][::-1]
            self.v[rd][:] = out
            return
        if (w & 0xFFE0FC00) == 0x5E004000:  # sha256h qd, qn, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            x = self._vu32(rd)
            y = self._vu32(rn)
            wk = self._vu32(rm)
            for e in range(4):
                t = (_sha_choose(y[0], y[1], y[2]) + _sha_sigma1(y[0]) + wk[e] + x[3]) & MASK32
                x[3], x[2], x[1], x[0] = x[2], x[1], x[0], (x[3] + t) & MASK32
                # ARM SHA256H update order matches ARMv8 pseudocode
                t2 = (_sha_maj(x[1], x[2], x[3]) + _sha_sigma0(x[1])) & MASK32
                # Restore and compute cleanly via ARMv8 spec:
                break
            x = self._vu32(rd)
            y = self._vu32(rn)
            for e in range(4):
                chs = _sha_choose(y[0], y[1], y[2])
                maj = _sha_maj(x[0], x[1], x[2])
                t = (y[3] + _sha_sigma1(y[0]) + chs + wk[e]) & MASK32
                y3 = y[2]
                y2 = y[1]
                y1 = y[0]
                y0 = (x[3] + t) & MASK32
                x3 = x[2]
                x2 = x[1]
                x1 = x[0]
                x0 = (t + _sha_sigma0(x[0]) + maj) & MASK32
                x = [x0, x1, x2, x3]
                y = [y0, y1, y2, y3]
            self._set_vu32(rd, x)
            return
        if (w & 0xFFE0FC00) == 0x5E005000:  # sha256h2 qd, qn, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            x = self._vu32(rn)
            y = self._vu32(rd)
            wk = self._vu32(rm)
            for e in range(4):
                chs = _sha_choose(y[0], y[1], y[2])
                maj = _sha_maj(x[0], x[1], x[2])
                t = (y[3] + _sha_sigma1(y[0]) + chs + wk[e]) & MASK32
                y3 = y[2]
                y2 = y[1]
                y1 = y[0]
                y0 = (x[3] + t) & MASK32
                x3 = x[2]
                x2 = x[1]
                x1 = x[0]
                x0 = (t + _sha_sigma0(x[0]) + maj) & MASK32
                x = [x0, x1, x2, x3]
                y = [y0, y1, y2, y3]
            self._set_vu32(rd, y)
            return
        if (w & 0xFFFFFC00) == 0x5E282800:  # sha256su0 vd.4s, vn.4s
            rd, rn = w & 0x1F, (w >> 5) & 0x1F
            a = self._vu32(rd)
            b = self._vu32(rn)
            seq = a + b
            out = []
            for e in range(4):
                x = seq[e + 1]
                s0 = (ror32(x, 7) ^ ror32(x, 18) ^ (x >> 3)) & MASK32
                out.append((seq[e] + s0) & MASK32)
            self._set_vu32(rd, out)
            return
        if (w & 0xFFE0FC00) == 0x5E006000:  # sha256su1 vd.4s, vn.4s, vm.4s
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            d = self._vu32(rd)
            n = self._vu32(rn)
            m = self._vu32(rm)
            # ARMv8 SHA256SU1: T0 = concat(vm[1:0], vn[3:2]) -> actually T0 = {m[1], m[0], n[3], n[2]}
            t0 = [m[2], m[3], d[0], d[1]]
            tw = [n[1], n[2], n[3], m[0]]
            out = list(d)
            # First two lanes use m[2], m[3]
            for e in range(2):
                x = m[2 + e]
                s1 = (ror32(x, 17) ^ ror32(x, 19) ^ (x >> 10)) & MASK32
                out[e] = (out[e] + tw[e] + s1) & MASK32
            for e in range(2, 4):
                x = out[e - 2]
                s1 = (ror32(x, 17) ^ ror32(x, 19) ^ (x >> 10)) & MASK32
                out[e] = (out[e] + tw[e] + s1) & MASK32
            self._set_vu32(rd, out)
            return
        raise NotImplementedError(f"undecoded AArch64 insn 0x{w:08x} at pc=0x{pc:x}")


def main():
    if len(sys.argv) < 2:
        print("usage: arm64_emu.py <elf64> [cwd]")
        sys.exit(2)
    cwd = sys.argv[2] if len(sys.argv) > 2 else os.getcwd()
    emu = AArch64Emu(sys.argv[1], cwd=cwd)
    rc = emu.run()
    sys.stdout.buffer.write(emu.stdout)
    sys.exit(rc)


if __name__ == "__main__":
    main()
