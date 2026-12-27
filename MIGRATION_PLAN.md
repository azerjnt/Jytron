# 236 foreign-source migration plan

## Scope and non-negotiables

This is the first-scope inventory of **236** `.c`, `.h`, `.py`, and `.sh` files, including
`jytron-pack-b/`, `native/`, `jytron/`, tests, packaging, and archive/backup files. The
separately mentioned MoE examples section is not an additional first-pass scope item.
The machine-readable ledger is `manifests/foreign_source_migration.csv`; it contains one
SHA-256-sized record for every candidate. A record is not a claim that the file has been
ported or deleted.

The work order is fixed:

1. measure the existing architecture and CPU/wall behavior;
2. identify actual defects and write this remediation plan;
3. write replacements from scratch in Jytron according to the plan.

A language-only substitution is not accepted. Every replacement must have behavioral
parity, a performance comparison on the same workload, and a fixed-point bootstrap gate
before its foreign source is retired. Archive, backup, and legacy files are included in
the inventory; they are not silently excluded from the cleanup.

## Measured baseline (2026-12-19, x86_64 sandbox)

Host: 2 vCPUs, Intel Xeon 2.60 GHz, GCC 12.2.0, Python 3.11.2. NumPy and Torch are not
installed. `make -C native test`, `make -C jytron test`, and `native/jquant/jquant
selftest` passed. The JTQ2 exporter completed two runs in 5.683 s and 5.772 s (median
5.727 s); this is an exporter/selftest measurement, not a claim about LLM inference on
physical ARM64 hardware.

The same valid loop program (`while i < 200000`, increment and sum) produced `200000` in
both implementations. Five process-wall measurements gave:

| path | median wall | observed range |
|---|---:|---:|
| `native/jytron` C VM | 0.024552 s | 0.024510–0.025351 s |
| `jytron-pack-b/jytron.py` legacy Python VM | 0.625264 s | 0.611458–0.654985 s |

The native process was about 25x faster for this small workload. This is a diagnostic
microbenchmark, not a universal speed claim. A separate `%` workload exposed a parser
parity defect: native C accepted it and printed `1599970`, while the legacy Python parser
rejected `%` with `')' bekleniyordu, '%' bulundu`; that failed run is not used as a speed
comparison.

`native/jytron --profile` reported `wall_ms=22.936`, `max_rss_kb=11260` for the compatible
loop. A 65,536-byte `dot_i8`/`dot_i8_mt` comparison did **not** show a consistent MT speedup
on this 2-vCPU host; thread creation must therefore be optimized based on measured thresholds,
not by assuming that more threads always help. ARM64 emulator timings are functional
verification only and are never reported as physical-device speed.

### SHA-256 file-I/O measurement (2026-12-19, x86_64 sandbox)

The pure-Jytron file hash path was compared with Python `hashlib` on the same
1,048,576-byte input (`bytes((i*37+11)&255)`), including process startup and file
reads. Each row below is a median of process wall time and child user+system CPU
time; these are host measurements, not ARM64 emulator timings.

| implementation | runs | median wall (s) | median CPU (s) |
|---|---:|---:|---:|
| pure Jytron, per-byte update call (before inline rotations) | 5 | 7.853361 | 7.836023 |
| pure Jytron, inline rotations | 3 | 5.332268 | 5.328818 |
| pure Jytron, block copies + `u32_read` loads (pre-Boolean historical) | 5 | 4.294816 | 4.286127 |
| Python `hashlib` reference (final paired run set) | 5 | 0.013220 | 0.013001 |

The optimizations reduced the pure-Jytron median wall time from 7.853 s to
4.295 s. That historical pair was approximately 325x slower in wall time and
330x slower in CPU time than the reference on this workload; it is not a
measurement of native C or legacy Python. **The CPU/wall retirement gate is
therefore not met.** The pure implementation remains a correctness increment,
not a performance-equivalent replacement for `native/sha256.h` or the legacy
ARM64 SHA code generator.

### SHA-256 Boolean/32-bit intermediate optimization (2026-12-19)

The latest pure-source increment keeps the SHA algorithm and file API unchanged.
It removes redundant masks from intermediate Sigma/T1/T2 values while retaining
32-bit masks at the schedule-word and `e`/`a` state boundaries, and uses the
equivalent lower-operation forms `Ch = g ^ (e & (f ^ g))` and
`Maj = (a & b) ^ (c & (a ^ b))`. These are source-level Jytron changes, not a
new builtin or a native/legacy substitution.

A controlled, same-driver 1 MiB run (CPU 0 affinity, five alternating pure
pairs and five control runs) gave these medians, including process startup and
file reads:

| implementation | median wall (s) | median CPU (s) | runs |
|---|---:|---:|---:|
| pure Jytron before Boolean/32-bit increment | 4.119758 | 4.117405 | 5 |
| pure Jytron after Boolean/32-bit increment | 3.711436 | 3.702437 | 5 |
| native C streaming control | 0.009962 | 0.009432 | 5 |
| Python `hashlib` reference | 0.015512 | 0.015102 | 5 |

The paired pure-source wall time fell by **9.91%** (1.11x speedup), and CPU by
**10.08%**. With the same CPU-0 affinity, the new pure source was approximately
**239.3x wall / 245.2x CPU** versus fresh `hashlib`; those ratios are
workload-specific and must not be generalized to native C or legacy Python.
For traceability, the earlier unpinned three-run control had pure current
4.156576 s wall / 4.146394 s CPU and `hashlib` 0.015305 s / 0.015055 s
(approximately 271.6x / 275.4x); it is historical and is not mixed into the
pinned table above. An isolated 10,000-block
`sh_transform` harness reduced median time from **2.663887 s to 2.298661 s**
(**13.7%**), with identical final state words. A 4 KiB ARM64 AOT/emulator
functional check reduced instruction steps from **7,816,833 to 7,088,833**
(**9.3%**) with identical digest words; emulator time is not a physical-device
performance claim.

The native file/FIPS/unified tests, ARM64 AOT/emulator tests, selfhosted-compiler
file test, installer verification, and legacy/parity vectors passed after this
change. A further 33 random/boundary lengths (0 through 1 MiB, including chunk and
padding boundaries) matched both the preceding source and `hashlib` (**33/33**).
The fixed-point bootstrap and CPU/wall retirement gates remain open.

## Defects found

1. **Parser/runtime divergence:** the legacy Python VM does not parse `%`, while native C
   and the language specification do. This is a correctness defect, not a cosmetic difference.
2. **Foreign runtime compiler/loader:** `jytron-pack-b/jy_rt.py` can invoke GCC to create a
   `.so` and load it through `ctypes`. The canonical path must not compile or load foreign
   runtime code at program execution time.
3. **Duplicate execution models:** legacy Python VM/compiler, native C VM/AOT, streaming
   `.jyt` compiler, and minimal pure-Jytron VM have separate interfaces. The canonical design
   must share one source/IR contract and explicit backend adapters.
4. **Fixed-capacity canonical VM:** `selfhost/jytron_vm.jy` currently has fixed 16K-code,
   4K-stack, 1K-global, and 16K-heap/byte arenas and only a subset of native builtins. Large
   legacy programs cannot simply be pointed at it without a dynamic/streaming design.
5. **Thread lifecycle:** native `dot_i8_mt` creates and joins threads per call for work above
   its threshold. The persistent-pool optimization must cover the actual VM path, retain a
   scalar fallback, and prove bitwise parity; the small benchmark above does not justify an
   unconditional MT claim.
6. **Non-portable legacy benchmark environment:** several legacy scripts assume NumPy,
   `/home/bridgeuser`, fixed CPU numbers, or direct ARM64 execution. Missing NumPy/Torch and
   `Exec format error` are environment facts, not reasons to substitute a different algorithm
   without a parity reference.
7. **Verification dependency:** Python test runners and the ARM64 emulator are useful for
   cross-verification, but they do not prove a zero-Python installed runtime. The final gate
   must include a clean bootstrap/install without Python or a C compiler.
8. **Duplicate and slow SHA paths:** the CLI, installer, package tools, native runtime, and
   legacy ARM64 generator had separate SHA implementations. The pure-Jytron streaming API
   now removes the duplicate CLI/installer loops, but its interpreted transform is still too
   slow for retirement. A block/vector builtin or a substantially faster pure-Jytron transform
   must be designed and measured rather than hiding this gap behind a language rewrite.

## Target architecture

### Canonical core

- One `.jy` source frontend and one versioned bytecode/IR contract shared by source VM, AOT,
  and self-hosted compiler. Backend-specific code is an adapter, not a second language
  implementation with different semantics.
- Explicit integer/float/vector value rules, comparison and modulo semantics, signed-int8
  dot semantics, deterministic traps, and checked offsets/lengths.
- Dynamic or streaming arenas for source, code, heap, and large model data; no hidden GC and
  no unbounded fixed buffers in the canonical path.
- No runtime GCC, `ctypes`, NumPy, Torch, or foreign shared-library loader. OS syscalls and
  instruction builtins are thin Jytron ABI operations, not foreign application code.
- Persistent worker pool with a measured small-work threshold, bounded workers, work
  distribution, clean shutdown, and scalar fallback. Repeated work must reuse workers rather
  than create/join them per call.

### Replacement order

| Phase | Files/groups in the ledger | Required replacement and gate |
|---|---|---|
| 1. Canonical VM/IR | `native/jytron.c`, `native/jytronc.h`, minimal `selfhost/jytron_vm.jy`, legacy VM | Complete opcode/value/bounds parity; source VM and AOT/selfhost AOT return identical results; fixed-point check. |
| 2. Frontend/compiler entry points | `jytron-pack-b/jytron.py`, `jyc.py`, `jyc2.py`, `jyrun.py`, related active tools | Pure-Jytron source frontend/compiler drivers; bytecode parity on positive and negative programs; no Python invocation in the replacement path. |
| 3. Runtime, quantization, model I/O | `native/*`, `native/jquant/*`, active `jytron-pack-b` runtime/benchmark helpers | Pure-Jytron runtime adapters and streaming model I/O; retain all supported formats and exact Q2_K rejection behavior. |
| 4. Tools and packaging | `jytron/*`, `jytron_pkg/*`, `setup.py`, `install.sh` | Pure-Jytron fmt/lsp/pkg/install replacements; clean install and manifest verification without Python/C. |
| 5. Test and emulator layer | `tests/*`, `tests_v20/*`, legacy test scripts | Pure-Jytron test runner plus explicitly marked host-only cross-checks; no test deleted merely to make the suite green. |
| 6. Archive and backup | all `arsiv`, `bak`, `.bakN`, and experimental records in the ledger | First classify references and preserve hashes; retire only after the corresponding active behavior has a Jytron replacement and parity evidence. |
| 7. Final cleanup | remaining ledger rows | Re-scan extensions/imports, run all parity suites, and prove `stage2.elf == stage3.elf` before deleting any foreign source. |

## Current increment

The first canonical-VM increment preserves opcodes 0–64 and adds:

- 65–68: integer `GT`, `LE`, `GE`, `NE`;
- 69–72: IEEE-754 `GT`, `LE`, `GE`, `NE`, including NaN behavior;
- 73–75: `DOT_I8`, `DOT_I8_MT`, and `DOT_I8_MT_REP` over the bytecode `pack8` memory.

The dot operations use the Jytron builtin ABI, which lowers to the native/selfhost ARM64
kernel in AOT and to the native VM kernel in source execution. Invalid ranges and stack
underflow trap with status 2. `selfhost/tests/test_jytron_vm_ops.jy` covers these operations
and passed in the native VM and ARM64 AOT emulator. This is a foundation, **not** a claim
that all 236 files have been ported. The ledger intentionally remains `pending` until each
file's own replacement and parity gate are complete.

### SHA-256 streaming increment and caller audit

`selfhost/sha256.jy` now provides `sh_update_buffer`, `sh_hash_file_chunk`, and
`sh_hash_file`. The file API uses a bounded 65,536-byte buffer, checked offset/length
arithmetic, and distinct open (`-1`), short-read (`-2`), and stat (`-3`) results.
`selfhost/cli.jy` and `selfhost/jy_install.jy` both call this API instead of maintaining
separate file-read/hash loops. Rotate expressions are inline, full blocks use `buf_copy`,
and the initial message words use `u32_read` plus an explicit big-endian byte swap. The
latest transform also uses the Boolean/32-bit intermediate optimization described above;
the SHA round algorithm and output representation are unchanged.

`selfhost/tests/test_sha256_file.jy` covers empty input, `abc`, 55/56/64/100/200-byte
padding and multi-block boundaries, a 70-byte input forced through 16-byte chunks, invalid
chunk caps, buffer range underflow/overflow, and a missing file. It passes in the native VM
and in ARM64 AOT/emulator runs.
The existing `test_sha256.jy` and `jy_test.jy` also pass (22/22 unified checks).
After the Boolean/32-bit increment, native `test_sha256_file.jy`, `test_sha256.jy`,
and `jy_test.jy` passed; ARM64 AOT/emulator runs printed `TEST SHA256 FILE ALL
PASSED`, `TEST SHA256 ALL PASSED (3/3 FIPS 180-4 vectors)`, and `JY_TEST PASSED:
22 / JY_TEST FAILED: 0`.

Caller audit results:

- `jytron-pack-b/jysha.py` is an **active native toolchain** dependency: `jyc2.py`,
  `jyyk.py`, `objk4.py`, and `sha_t.py` import it for ARM64 SHA instruction/code-generation
  support. The new general file hash does not replace that specialized generator or the
  packed-loader integrity path, so the row remains pending.
- `jytron-pack-b/sha_t.py` is a standalone vector generator/test, not a runtime caller. Its
  legacy generated ARM64 code was run through the emulator and its normalized 32-byte
  outputs were compared directly with the pure-Jytron CLI and Python `hashlib` for lengths
  0, 3, 55, 56, 64, 100, and 200: **7/7 exact matches**. It remains pending until the
  test-layer replacement and performance/fixed-point gates are complete.
- `native/sha256.h` remains used by the native runtime/model/AOT paths. The pure file API
  is not yet a performance-equivalent replacement, so its ledger row remains pending.

The release-manifest check through `jy_install.jy` verified 10 files with 0 missing and
**677,577 total bytes** after the Boolean/32-bit increment (the preceding increment was
677,688 bytes; the difference is the pure source edit). A separate native-VM comparison
of those 10 files against Python `hashlib` passed **10/10**. The direct legacy/pure vectors were:

| bytes | SHA-256 |
|---:|---|
| 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 3 | `a39d1085c09ba5dca97b0809a0d72b185766e3a6efec125fabab5b852615830c` |
| 55 | `f94bb5e0850105d2d57d0cfa9f52807a3ace2bf7a11be022e063bf18d4021142` |
| 56 | `dff90f6410d0b92c87c0affab28be9537039c0f3b232eba70a37189c24bd49e8` |
| 64 | `66a9fca46c4fafa9944525bd6479ca42694d332771ca159eddfae145bce677e4` |
| 100 | `e47a3f6bdb3f8a5d0914fbdd5fa2d2cd987d548bab41eeab1a47641cf14f97e0` |
| 200 | `ffbaa7086748ffdbd9458d2520d8f555f487542e18830052f560556118e9577f` |

The selfhosted compiler also compiled the new file test successfully. After the
Boolean/32-bit increment, stage1 compilation used **29,921,216** emulator steps and
produced a **62,666-byte** ELF; executing that ELF used **1,607,010** steps and printed
`TEST SHA256 FILE ALL PASSED`. The preceding pre-Boolean run used 30,240,097 compile
steps and 1,754,832 execution steps. These are functional emulator checks, not physical
ARM64 performance measurements.

A full fixed-point bootstrap was attempted with
`python3 tests/bootstrap_selfhost.py --dir /tmp/jytron_sha_bootstrap_final --phase all
--max-steps 2000000000`. It produced stage1 (1,323,664 bytes, SHA-256
`bae7b7dd34303f0f50e3e08ee2f13878cb41140b09e8ed6840824df08d42a6eb`) but timed out after
1,800 seconds during stage1-to-stage2 compilation. No stage2/stage3 comparison was
obtained. The Boolean/32-bit source edit was made after that attempt; no new stage2/stage3
comparison was obtained, so that run does not validate the latest source either. The
fixed-point gate for this increment therefore remains open; the earlier historical
fixed-point result is not counted as validation of these SHA edits.

No ledger row was marked ported or retired by this increment. The manifest dispositions
for these three SHA rows now record the caller audit and the remaining gate; all 236 rows
remain `pending`.

## Retirement gate for every ledger row

A row may change from `pending` only when all applicable items are true:

- the active behavior has a from-scratch Jytron replacement;
- positive and negative behavior parity passes on the same input;
- CPU and wall measurements are recorded for the same workload, with host/architecture;
- bounds and error behavior are preserved;
- the clean bootstrap and `stage2 == stage3` fixed-point check passes;
- archive/backup rows additionally have a reference/hash review before removal.

## Preserved Q2_K/JTQ invariants

This migration must not change the completed type-10 work: tensor type 10 is removed or
explicitly rejected consistently; the 1,000,000-entry row-offset array and maximum valid row
999,999 remain intact; supported-format parity, bounds hardening, and flattened MoE expert
dimensions remain intact. Metadata value-size `10`, `mv_mode == 10` (IQ4_XS), and
`ts_st[57]`/`st[57]` are separate concepts and must not be confused with tensor type 10.
