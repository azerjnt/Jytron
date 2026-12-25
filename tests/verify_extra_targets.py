#!/usr/bin/env python3
"""Deep structural verifiers for Jytron non-Linux/GPU targets:
  --target macho (arm64-darwin Mach-O 64-bit + __LINKEDIT + LC_CODE_SIGNATURE SHA-256)
  --target win64 (x86_64 PE32+ console executable + KERNEL32.dll IAT/ILT)
  --target spirv (Khronos SPIR-V 1.0 compute shader word stream)
  --target wgsl  (WebGPU WGSL shader structural syntax & entry-point check)

NOTE: These verify binary container headers, load commands, cryptographic code-signature
page hashes, PE32+ imports, SSA ID bounds, and shader grammar. They do NOT replace native
macOS/Darwin, Windows/Wine, or Vulkan/WebGPU execution (runtime_verified=no).
"""
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile

# Known valid SPIR-V 1.0 opcodes (subset used by Jytron emitter + standard headers)
SPIRV_OPCODES = {
    15: "OpEntryPoint", 16: "OpExecutionMode", 17: "OpCapability",
    11: "OpExtInstImport", 14: "OpMemoryModel", 5: "OpName", 6: "OpMemberName",
    71: "OpDecorate", 72: "OpMemberDecorate", 19: "OpTypeVoid", 20: "OpTypeBool",
    21: "OpTypeInt", 22: "OpTypeFloat", 23: "OpTypeVector", 28: "OpTypeArray",
    29: "OpTypeRuntimeArray", 30: "OpTypeStruct", 32: "OpTypePointer",
    33: "OpTypeFunction", 41: "OpConstantTrue", 42: "OpConstantFalse",
    43: "OpConstant", 44: "OpConstantComposite", 54: "OpFunction",
    56: "OpFunctionEnd", 59: "OpVariable", 61: "OpLoad", 62: "OpStore",
    65: "OpAccessChain", 124: "OpBitcast", 126: "OpSNegate", 128: "OpIAdd",
    129: "OpFAdd", 130: "OpISub", 131: "OpFSub", 132: "OpIMul", 133: "OpFMul",
    135: "OpSDiv", 136: "OpSRem", 139: "OpFDiv", 167: "OpSLessThan",
    168: "OpSGreaterThan", 170: "OpIEqual", 171: "OpINotEqual",
    248: "OpLabel", 249: "OpBranch", 250: "OpBranchConditional",
    247: "OpSelectionMerge", 246: "OpLoopMerge", 253: "OpReturn", 254: "OpReturnValue",
}


def verify_macho_bytes(data: bytes) -> dict:
    assert len(data) >= 32, f"Mach-O too short: {len(data)}"
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack_from("<IIIIIIII", data, 0)
    assert magic == 0xFEEDFACF, f"bad magic: 0x{magic:x}"
    assert cputype == 0x0100000C, f"expected CPU_TYPE_ARM64, got 0x{cputype:x}"
    assert filetype == 2, f"expected MH_EXECUTE (2), got {filetype}"
    assert 32 + sizeofcmds <= len(data), "sizeofcmds overflows file"
    assert ncmds >= 5, f"expected >= 5 load commands (incl __LINKEDIT + LC_CODE_SIGNATURE), got {ncmds}"

    off, end = 32, 32 + sizeofcmds
    segs, entryoff, has_uuid, text_seg, linkedit_seg, cs_info = [], None, False, None, None, None
    for idx in range(ncmds):
        assert off + 8 <= end, f"LC {idx} header truncated"
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        assert cmdsize >= 8 and (cmdsize % 8) == 0, f"bad cmdsize {cmdsize}"
        assert off + cmdsize <= end, f"LC {idx} overflows sizeofcmds"
        if cmd == 0x19:  # LC_SEGMENT_64
            assert cmdsize >= 72
            segname = data[off+8:off+24].split(b"\0", 1)[0].decode("ascii")
            vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, sflags = struct.unpack_from("<QQQQIIII", data, off+24)
            assert fileoff + filesize <= len(data), f"segment {segname} overflows file"
            assert cmdsize == 72 + nsects * 80, f"segment {segname} nsects mismatch"
            assert not ((initprot & 2) and (initprot & 4)), f"W^X violation in {segname}"
            sects = []
            for si in range(nsects):
                so = off + 72 + si * 80
                sname = data[so:so+16].split(b"\0", 1)[0].decode("ascii")
                sseg = data[so+16:so+32].split(b"\0", 1)[0].decode("ascii")
                addr, size, soff, align = struct.unpack_from("<QQII", data, so+32)
                assert sseg == segname
                assert soff + size <= len(data)
                assert vmaddr <= addr and addr + size <= vmaddr + vmsize
                sects.append((sname, addr, size, soff, align))
            segs.append((segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, sects))
            if segname == "__TEXT":
                text_seg = (vmaddr, vmsize, fileoff, filesize, sects)
            elif segname == "__LINKEDIT":
                linkedit_seg = (vmaddr, vmsize, fileoff, filesize, initprot)
        elif cmd == 0x80000028:  # LC_MAIN
            assert cmdsize == 24
            entryoff, _ = struct.unpack_from("<QQ", data, off+8)
        elif cmd == 0x1B:  # LC_UUID
            assert cmdsize == 24
            has_uuid = True
        elif cmd == 0x1D:  # LC_CODE_SIGNATURE
            assert cmdsize == 16
            cs_info = struct.unpack_from("<II", data, off+8)
        off += cmdsize
    assert off == end
    assert text_seg is not None and linkedit_seg is not None and entryoff is not None and cs_info is not None
    assert linkedit_seg[4] == 1, f"__LINKEDIT must be VM_PROT_READ, got {linkedit_seg[4]}"

    # Validate Apple CS_SuperBlob + ad-hoc SHA-256 CS_CodeDirectory (big-endian!)
    cs_off, cs_sz = cs_info
    assert cs_off >= linkedit_seg[2] and cs_off + cs_sz <= len(data)
    sb_magic, sb_len, sb_cnt = struct.unpack_from(">III", data, cs_off)
    assert sb_magic == 0xFADE0CC0, f"bad SuperBlob magic: 0x{sb_magic:x}"
    assert sb_len == cs_sz and sb_cnt == 1
    slot_type, slot_off = struct.unpack_from(">II", data, cs_off + 12)
    assert slot_type == 0
    cd = cs_off + slot_off
    (cd_magic, cd_len, cd_ver, cd_flags, hash_off, ident_off, n_spec, n_code, code_limit) = struct.unpack_from(">IIIIIIIII", data, cd)
    assert cd_magic == 0xFADE0C02, f"bad CodeDirectory magic: 0x{cd_magic:x}"
    assert cd_ver == 0x00020400 and cd_flags == 0x00000002  # CS_ADHOC
    hash_size, hash_type, platform, page_shift = struct.unpack_from(">BBBB", data, cd + 0x24)
    assert hash_size == 32 and hash_type == 2 and page_shift == 12
    page_sz = 1 << page_shift
    assert n_code * page_sz == code_limit
    for p in range(n_code):
        exp = hashlib.sha256(data[p * page_sz:(p + 1) * page_sz]).digest()
        got = data[cd + hash_off + p * 32:cd + hash_off + (p + 1) * 32]
        assert got == exp, f"CodeDirectory page {p} SHA-256 mismatch"
    ident = data[cd + ident_off:].split(b"\0", 1)[0].decode("ascii")

    t_vm, t_vmsz, t_fo, t_fsz, t_sects = text_seg
    text_sec = [s for s in t_sects if s[0] == "__text"][0]
    insns = struct.unpack_from(f"<{text_sec[2] // 4}I", data, text_sec[3])
    assert 0xD4001001 in insns, "missing Darwin svc #0x80"
    return {
        "bytes": len(data), "ncmds": ncmds, "segments": [s[0] for s in segs],
        "entryoff": entryoff, "has_uuid": has_uuid, "cs_ident": ident,
        "cs_pages_verified": n_code, "text_insns": len(insns), "runtime_verified": "no",
    }


def verify_win64_bytes(data: bytes) -> dict:
    assert len(data) >= 0x400 and data[:2] == b"MZ", "bad DOS MZ header"
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[e_lfanew:e_lfanew+4] == b"PE\0\0", "bad PE signature"
    machine, nsects, tstamp, symptr, nsyms, opt_sz, chars = struct.unpack_from("<HHIIIHH", data, e_lfanew + 4)
    assert machine == 0x8664, f"expected AMD64 (0x8664), got 0x{machine:x}"
    assert opt_sz == 0xF0 and (chars & 0x0002), "bad COFF optional header/chars"
    oh = e_lfanew + 24
    opt_magic = struct.unpack_from("<H", data, oh)[0]
    assert opt_magic == 0x020B, f"expected PE32+ (0x020B), got 0x{opt_magic:x}"
    entry_rva = struct.unpack_from("<I", data, oh + 16)[0]
    image_base = struct.unpack_from("<Q", data, oh + 24)[0]
    sect_align, file_align = struct.unpack_from("<II", data, oh + 32)
    size_of_image, size_of_hdrs = struct.unpack_from("<II", data, oh + 56)
    subsys, dll_chars = struct.unpack_from("<HH", data, oh + 68)
    assert subsys == 3 and (dll_chars & 0x0100), "expected CUI + NX_COMPAT"
    imp_rva, imp_sz = struct.unpack_from("<II", data, oh + 112 + 1 * 8)
    iat_rva, iat_sz = struct.unpack_from("<II", data, oh + 112 + 12 * 8)
    assert imp_rva > 0 and iat_rva > 0

    sh_base = oh + opt_sz
    sects = {}
    for i in range(nsects):
        so = sh_base + i * 40
        name = data[so:so+8].split(b"\0", 1)[0].decode("ascii")
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", data, so + 8)
        schar = struct.unpack_from("<I", data, so + 36)[0]
        assert rptr + rsz <= len(data)
        assert not ((schar & 0x20000000) and (schar & 0x80000000)), f"W^X violation in {name}"
        sects[name] = (va, vsz, rptr, rsz, schar)
    assert ".text" in sects and ".rdata" in sects and ".idata" in sects
    # Check import descriptor -> KERNEL32.dll + 3 Win32 APIs
    iva, _, irptr, _, _ = sects[".idata"]
    def rva_to_off(r):
        for va, vsz, rptr, rsz, _ in sects.values():
            if va <= r < va + max(vsz, rsz):
                return rptr + (r - va)
        raise AssertionError(f"RVA 0x{r:x} unmapped")
    ioff = rva_to_off(imp_rva)
    ilt_rva, _, _, name_rva, d_iat_rva = struct.unpack_from("<IIIII", data, ioff)
    dll_name = data[rva_to_off(name_rva):].split(b"\0", 1)[0].decode("ascii")
    assert dll_name == "KERNEL32.dll", dll_name
    assert d_iat_rva == iat_rva
    apis = []
    for k in range(3):
        thunk = struct.unpack_from("<Q", data, rva_to_off(ilt_rva + k * 8))[0]
        apis.append(data[rva_to_off(thunk) + 2:].split(b"\0", 1)[0].decode("ascii"))
    assert apis == ["GetStdHandle", "WriteFile", "ExitProcess"], apis
    tva, _, trptr, trsz, _ = sects[".text"]
    assert entry_rva == tva
    code = data[trptr:trptr + 64]
    assert code[:4] == b"\x48\x83\xEC\x38", f"missing sub rsp,0x38 prologue: {code[:4].hex()}"
    assert b"\xFF\x15" in code, "missing RIP-relative IAT call"
    return {
        "bytes": len(data), "machine": "AMD64", "image_base": hex(image_base),
        "sections": list(sects.keys()), "dll": dll_name, "imports": apis,
        "entry_rva": hex(entry_rva), "runtime_verified": "no",
    }


def verify_spirv_bytes(data: bytes) -> dict:
    assert len(data) >= 20 and (len(data) % 4) == 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    magic, version, generator, bound, schema = words[:5]
    assert magic == 0x07230203 and 0x00010000 <= version <= 0x00010600 and bound > 1 and schema == 0
    pos, seen_caps, mem_model, entry_points, exec_modes = 5, [], None, [], []
    in_fn, fn_count, def_ids, insts = False, 0, set(), 0
    while pos < len(words):
        hdr = words[pos]
        wcount, op = hdr >> 16, hdr & 0xFFFF
        assert wcount >= 1 and pos + wcount <= len(words) and op in SPIRV_OPCODES
        ops = words[pos+1:pos+wcount]
        if op == 17: seen_caps.append(ops[0])
        elif op == 14: mem_model = ops
        elif op == 15: entry_points.append((ops[0], ops[1]))
        elif op == 16: exec_modes.append(ops)
        elif op in (19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 248):
            assert 0 < ops[0] < bound and ops[0] not in def_ids
            def_ids.add(ops[0])
            if op == 248: assert in_fn
        elif op in (41, 42, 43, 44):
            assert 0 < ops[1] < bound and ops[1] not in def_ids
            def_ids.add(ops[1])
        elif op == 54:
            assert not in_fn and len(ops) == 4 and 0 < ops[1] < bound and ops[1] not in def_ids
            def_ids.add(ops[1]); in_fn = True; fn_count += 1
        elif op == 56:
            assert in_fn; in_fn = False
        elif op in (59, 61, 65, 124, 126, 128, 129, 130, 131, 132, 133, 135, 136, 139, 167, 168, 170, 171):
            assert 0 < ops[1] < bound and ops[1] not in def_ids
            def_ids.add(ops[1])
        pos += wcount; insts += 1
    assert not in_fn and 1 in seen_caps and mem_model == (0, 1)
    assert len(entry_points) >= 1 and entry_points[0][0] == 5 and any(em[1] == 17 for em in exec_modes)
    return {
        "bytes": len(data), "version": f"0x{version:06x}", "bound": bound,
        "instructions": insts, "ssa_defs": len(def_ids), "functions": fn_count, "runtime_verified": "no",
    }


def verify_wgsl_text(text: str) -> dict:
    assert len(text.strip()) > 0, "empty WGSL output"
    # Balanced delimiters outside comments
    no_comments = re.sub(r"//.*", "", text)
    for op_c, cl_c in [("{", "}"), ("(", ")"), ("[", "]")]:
        bal = 0
        for ch in no_comments:
            if ch == op_c: bal += 1
            elif ch == cl_c:
                bal -= 1
                assert bal >= 0, f"unmatched '{cl_c}' in WGSL"
        assert bal == 0, f"unclosed '{op_c}' in WGSL"
    stages = re.findall(r"@(compute|fragment|vertex)\b", no_comments)
    assert stages, "missing WGSL entry-point stage attribute (@compute/@fragment/@vertex)"
    fns = re.findall(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", no_comments)
    assert fns, "missing WGSL fn definitions"
    has_wg_size = "@workgroup_size" in no_comments
    assert ("compute" not in stages) or has_wg_size, "@compute missing @workgroup_size"
    return {
        "bytes": len(text.encode("utf-8")), "stages": stages, "fns": len(fns),
        "has_workgroup_size": has_wg_size, "runtime_verified": "no",
    }


def main():
    kc = sys.argv[1] if len(sys.argv) > 1 else os.path.join("jytron", "jytron-jyt")
    with tempfile.TemporaryDirectory() as td:
        mp = os.path.join(td, "hello.macho")
        subprocess.run([kc, "jytron/examples/hello.ktp", "--target", "macho", "-o", mp], check=True)
        print("MACHO_STRUCT_OK", verify_macho_bytes(open(mp, "rb").read()))

        wp = os.path.join(td, "hello.exe")
        subprocess.run([kc, "jytron/examples/hello.ktp", "--target", "win64", "-o", wp], check=True)
        print("WIN64_STRUCT_OK", verify_win64_bytes(open(wp, "rb").read()))

        sp = os.path.join(td, "gpu.spv")
        subprocess.run([kc, "jytron/examples/gpu_shader.ktp", "--target", "spirv", "-o", sp], check=True)
        print("SPIRV_STRUCT_OK", verify_spirv_bytes(open(sp, "rb").read()))

        gp = os.path.join(td, "gpu.wgsl")
        subprocess.run([kc, "jytron/examples/gpu_shader.ktp", "--target", "wgsl", "-o", gp], check=True)
        print("WGSL_STRUCT_OK", verify_wgsl_text(open(gp, "r", encoding="utf-8").read()))


if __name__ == "__main__":
    main()
