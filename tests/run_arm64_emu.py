"""AArch64 ELF64 emulator wrapper extending jytron-pack-b/arac/arm64_emu.py.

Keeps jytron-pack-b/ completely unmodified while adding:
  - Standard Linux initial stack layout ([argc, argv[0], argv[1], ..., NULL])
  - Standard AArch64 integer encodings (AND/EOR register, ASRV, ANDS)
  - SYS_fchmodat (53) for chmod_exec()

Used solely for cross-verifying self-hosted ARM64 ELF64 binaries on x86-64 hosts;
on ARM64 Linux (Android/Termux, servers, Raspberry Pi), binaries execute natively.
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jytron-pack-b" / "arac"))
import arm64_emu  # type: ignore

MASK64 = arm64_emu.MASK64


class LinuxAArch64Emu(arm64_emu.AArch64Emu):
    def __init__(
        self,
        path: str,
        argv: list[str] | None = None,
        cwd: str | None = None,
        max_steps: int = 200_000_000,
    ):
        super().__init__(path, cwd=cwd, max_steps=max_steps)
        self._base_sp = self.x[31]
        self._args = list(argv) if argv is not None else [path]
        self._build_linux_stack(self._args, None)

    def _build_linux_stack(self, args: list[str], hwcap: int | None):
        sp = self._base_sp
        ptrs: list[int] = []
        for s in reversed(args):
            raw = s.encode("utf-8") + b"\x00"
            sp -= len(raw)
            self.mem.write_bytes(sp, raw)
            ptrs.append(sp)
        ptrs.reverse()
        sp &= ~0xF
        if hwcap is None:
            words = [len(args)] + ptrs + [0, 0]
        else:
            words = [len(args)] + ptrs + [0, 0, 16, hwcap & MASK64, 0, 0]
        frame_sz = len(words) * 8
        sp -= frame_sz
        sp &= ~0xF
        self.mem.write_bytes(sp, struct.pack(f"<{len(words)}Q", *words))
        self.x[31] = sp

    def set_auxv_hwcap(self, hwcap: int, forbid_sdot: bool = False):
        self.forbid_sdot = forbid_sdot
        self._build_linux_stack(self._args, hwcap)

    def _syscall(self) -> bool:
        nr = arm64_emu.s64(self._gx(8))
        if nr == 68:  # pwrite64(fd, buf, count, offset)
            fd = arm64_emu.s64(self._gx(0))
            buf = self._gx(1)
            cnt = arm64_emu.s64(self._gx(2))
            off = arm64_emu.s64(self._gx(3))
            if fd not in self.fds or cnt < 0 or off < 0:
                self._sx(0, (-9) & MASK64)
                return False
            try:
                data = self.mem.read_bytes(buf, cnt)
                n = os.pwrite(self.fds[fd], data, off)
                self._sx(0, n)
            except OSError:
                self._sx(0, (-5) & MASK64)
            return False
        if nr == 53:  # fchmodat(dirfd, pathname, mode, flags)
            name = self.mem.read_cstr(self._gx(1))
            mode = arm64_emu.s64(self._gx(2)) & 0o777
            full = name if os.path.isabs(name) else os.path.join(self.cwd, name)
            try:
                os.chmod(full, mode)
                self._sx(0, 0)
            except OSError:
                self._sx(0, (-2) & MASK64)
            return False
        if nr == 67:  # pread64(fd, buf, count, offset)
            fd = arm64_emu.s64(self._gx(0))
            buf = self._gx(1)
            cnt = self._gx(2)
            off = arm64_emu.s64(self._gx(3))
            host_fd = self.fds.get(fd)
            if host_fd is None:
                self._sx(0, (-9) & MASK64)
            elif off < 0:
                self._sx(0, (-22) & MASK64)
            else:
                try:
                    data = os.pread(host_fd, cnt, off)
                    self.mem.write_bytes(buf, data)
                    self._sx(0, len(data))
                except OSError:
                    self._sx(0, (-5) & MASK64)
            return False
        return super()._syscall()

    def _exec(self, w: int, pc: int) -> None:
        # AND (shifted register, 64-bit, shift=0): Xd = Xn & Xm
        if (w & 0xFFE0FC00) == 0x8A000000:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rd, self._gx(rn) & self._gx(rm))
            return
        # LDRH (unsigned offset): Wt = u16[Xn + imm12*2]
        if (w & 0xFFC00000) == 0x79400000:
            rt, rn, imm = w & 0x1F, (w >> 5) & 0x1F, ((w >> 10) & 0xFFF) * 2
            addr = self._gx(rn) + imm
            b0 = self.mem.read_u8(addr)
            b1 = self.mem.read_u8(addr + 1)
            self._sx(rt, b0 | (b1 << 8))
            return
        # CSEL 32-bit: Wd = cond ? Wn : Wm (zero-extended into Xd)
        if (w & 0xFFE00C00) == 0x1A800000:
            rd, rn, rm, cond = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F, (w >> 12) & 0xF
            val = self._gx(rn) if self._cond(cond) else self._gx(rm)
            self._sx(rd, val & 0xFFFFFFFF)
            return
        # EOR (shifted register, 64-bit, shift=0): Xd = Xn ^ Xm
        if (w & 0xFFE0FC00) == 0xCA000000:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rd, self._gx(rn) ^ self._gx(rm))
            return
        # ASRV 64-bit: Xd = s64(Xn) >> (Xm & 63)
        if (w & 0xFFE0FC00) == 0x9AC02800:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            self._sx(rd, (arm64_emu.s64(self._gx(rn)) >> (self._gx(rm) & 63)) & MASK64)
            return
        # MSUB 64-bit: Xd = Xa - Xn * Xm
        if (w & 0xFFE08000) == 0x9B008000:
            rd, rn, rm, ra = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F, (w >> 10) & 0x1F
            res = (self._gx(ra) - self._gx(rn) * self._gx(rm)) & MASK64
            self._sx(rd, res)
            return
        super()._exec(w, pc)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: run_arm64_emu.py <elf> [args...]", file=sys.stderr)
        return 1
    elf = sys.argv[1]
    emu = LinuxAArch64Emu(elf, argv=sys.argv[1:])
    rc = emu.run()
    sys.stdout.buffer.write(bytes(emu.stdout))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
