# JTQ improvement rounds (synthetic d=576, d_ff=1536, 2 tokens, 3 pairs, mmap ON)

Champion for each round is the best passing version so far. A candidate wins only if
it is at least as good as the champion on quality and not worse on CPU and wall time.

| Round | Candidate | vs champion | wall champ/cand | CPU cand/champ | Quality | Verdict |
|---|---|---|---|---|---|---|
| 0 | Daha da Kusursuz (lib/jtq_daha_kusursuz.jy) | Kusursuz (lib/jtq.jy) | 1.044 | 0.958 | bit-exact | champion |
| 1 | unroll-by-4 of JTQ8 loop | Daha | 0.978 | 1.025 | bit-exact | rejected |
| 2 | algebraic block sums (mn*sum(x) + s*sum(q*x)) | Daha | 0.982 | 1.019 | logits bit-equal (f32 output) | rejected |

Notes:
- Rounds 1 and 2 were first run with mmap disabled by the default speed driver; that protocol was
  invalid and is not reported. Those runs were discarded and re-run with mmap on.
- Harness: tools/jtq_round_bench.py (wraps tools/jtq_kusursuz_bench.py, speed driver without ts_st[25]=0).
- The synthetic model's JTQ inner-loop share is not established; decisions need the real-model device runs.

## Cleanup note
The round candidate sources and the champion copy were removed from the tree after integration. Their history is kept in git (ecfeea4, e082b3e). The round JSON results are kept here as evidence.
