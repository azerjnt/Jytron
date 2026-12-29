# JTQ offload on device: old vs. Kusursuz vs. Daha da Kusursuz vs. Offload

Device: `bq-uni-termux` (aarch64 Android/Termux). Model: SmolLM2-135M-Instruct, JTQ8
(`SmolLM2-135M-Instruct-f16-PT.gguf`, 30 JTQ tensors). Protocol: 4 tokens, prompt token 1,
vocab 49152, runtime mmap ON (no `ts_st[25]=0` override), 2 interleaved speed repeats,
one quality run per variant (full logits). Job chain: `a6b2d913-...2411`, bundle
commit `f41ac67a82abe14e6c16243ad7da19dae6ef34c5`, bundle SHA-256 `f135c3a0...b7217`.

| Variant | Wall s (rep1 / rep2) | Mean wall s | Jytron CPU s | Worker CPU s | Total CPU s | Quality vs old |
|---|---|---|---|---|---|---|
| Old JTQ (`dfebdcd`) | 27.172 / 27.360 | 27.27 | 26.74 | 2.18 (idle, not used) | 26.74 (own process) | reference |
| Kusursuz (`e082b3e`) | 19.689 / 19.671 | 19.68 | 19.25 | 1.61 (idle, not used) | 19.25 (own process) | identical logits |
| Daha da Kusursuz (`e082b3e`) | 11.145 / 11.003 | 11.07 | 10.87 | 0.88 (idle, not used) | 10.87 (own process) | identical logits |
| Offload (worker, `f41ac67`) | 1.120 / 1.166 | 1.14 | 1.09 | 0.53 (matvec + idle poll) | 1.62 | identical logits |

Ratios (wall = old/new, CPU = old/new with Jytron + worker):

- Offload vs old: **~23.9× faster**, **~16.5× less CPU** (26.7 s vs 1.6 s).
- Offload vs Kusursuz: ~17.3× faster, ~12.8× less CPU.
- Offload vs Daha da Kusursuz: ~9.7× faster, ~6.8× less CPU.

Quality: all four variants produce identical quality output (full logits, `quality_equal`
old/kus/daha/off all true) and identical token checksum (1122) in every speed run.

Caveats (not yet closed):
- The "worker CPU" figure includes the worker's idle 20 µs polling loop; the idle part of
  it is an avoidable cost that the next round should remove (blocking wait).
- Only 4 tokens and one prompt; quality parity is shown for this run, not a broad evaluation.
- Energy and thermal behavior and calibrated repeats are not measured.
- The old and Kusursuz rows are measured in the same job as the offload row (same protocol).
- The worker must run alongside Jytron. If it dies or stalls, a bounded wait (5M polls)
  latches the offload off and the Jytron fast path takes over.
