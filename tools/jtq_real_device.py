#!/usr/bin/env python3
"""Run the matched JTQ1 old/fixed probes on the Android device.

This file is copied to the device by the Supabase job runner.  It deliberately
uses only the Python standard library.  Model logits are redirected to files;
only compact hashes and comparisons are printed to the job output.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT = Path('/home/bridgeuser/jytron')
OUT = ROOT / 'arena_jtq_real_fixed'
SOURCE = ROOT / 'claude_work/v18/models/SmolLM2-135M-Instruct-f16.gguf'
CONVERTED = OUT / 'SmolLM2-135M-Instruct-f16-JTQ-auto.gguf'
CONVERTER = OUT / 'jtq_convert.elf'
COMPILER = ROOT / 'jytronc_s1.elf'
VOCAB = 49152
PROMPT = 19556
TOKENS = 4
SOURCE_SHA256 = 'f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57'
PAYLOAD_SHA256 = 'f4b08ca9679ab4ba35b0628d5fc86ab1909db2236a2dfd5c20efd15f0c0d8421'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compact_result(path: Path, value: dict, show: dict | None = None) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    print(json.dumps(value if show is None else show, sort_keys=True), flush=True)


def inspect_summary(value: dict) -> dict:
    return {k: value[k] for k in ('path', 'bytes', 'sha256', 'version',
            'tensor_count', 'type_counts', 'jtq_count')}


def run_elf(elf: Path, log: Path, timeout: int) -> dict:
    before = os.times()
    start = time.perf_counter()
    with log.open('wb') as stdout:
        try:
            p = subprocess.run([str(elf)], stdout=stdout, stderr=subprocess.STDOUT,
                               timeout=timeout, cwd=str(OUT))
            rc = p.returncode
            error = ''
        except subprocess.TimeoutExpired:
            rc = 124
            error = 'timeout'
    after = os.times()
    wall = time.perf_counter() - start
    cpu = ((after.children_user - before.children_user) +
           (after.children_system - before.children_system))
    return {'rc': rc, 'error': error, 'wall_seconds': wall,
            'cpu_seconds': cpu, 'log': str(log), 'log_bytes': log.stat().st_size,
            'log_sha256': sha256(log)}


def read_u32(f, n=4):
    b = f.read(n)
    if len(b) != n:
        raise ValueError('short GGUF read')
    return int.from_bytes(b, 'little')


def read_u64(f):
    return read_u32(f, 8)


def skip_value(f, typ: int) -> None:
    # This repository's GGUF writer/runtime uses the compact metadata mapping
    # also used by jtq_convert.jy: 8=string, 9=array, 6=float32, 7=bool.
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if typ == 8:
        f.seek(read_u64(f), 1)
        return
    if typ == 9:
        element_type = read_u32(f)
        count = read_u64(f)
        if element_type in sizes:
            f.seek(count * sizes[element_type], 1)
        else:
            for _ in range(count):
                skip_value(f, element_type)
        return
    if typ in sizes:
        f.seek(sizes[typ], 1)
        return
    raise ValueError(f'unsupported Jytron GGUF metadata type {typ}')


def inspect_gguf(path: Path) -> dict:
    with path.open('rb') as f:
        magic, version, nt, nkv = struct.unpack('<IIQQ', f.read(24))
        if magic != 0x46554747:
            raise ValueError('not GGUF')
        for _ in range(nkv):
            n = read_u64(f)
            f.seek(n, 1)
            skip_value(f, read_u32(f))
        tensors = []
        for _ in range(nt):
            n = read_u64(f)
            name = f.read(n).decode('utf-8', 'replace')
            nd = read_u32(f)
            dims = [read_u64(f) for _ in range(nd)]
            typ = read_u32(f)
            offset = read_u64(f)
            tensors.append({'name': name, 'dims': dims, 'type': typ, 'offset': offset})
    counts = collections.Counter(t['type'] for t in tensors)
    jtq = [t for t in tensors if 101 <= t['type'] <= 104]
    return {'path': str(path), 'bytes': path.stat().st_size,
            'sha256': sha256(path), 'version': version, 'tensor_count': nt,
            'type_counts': {str(k): v for k, v in sorted(counts.items())},
            'jtq_count': len(jtq), 'jtq_tensors': jtq}


def convert() -> None:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError('FP16 source hash mismatch; refusing conversion')
    if not CONVERTER.is_file():
        raise RuntimeError('converter payload is missing')
    log = OUT / 'convert.log'
    if CONVERTED.exists():
        CONVERTED.unlink()
    cmd = [str(CONVERTER), str(SOURCE), str(CONVERTED), '--preset', 'auto',
           '--yes', '--no-sqnr']
    start = time.perf_counter()
    with log.open('wb') as f:
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               cwd=str(OUT), timeout=480)
            rc = p.returncode
            error = ''
        except subprocess.TimeoutExpired:
            rc = 124
            error = 'timeout'
    result = {'rc': rc, 'error': error, 'seconds': time.perf_counter() - start,
              'command': cmd, 'log': str(log), 'log_tail': log.read_text(errors='replace')[-4000:]}
    if CONVERTED.exists():
        result['converted'] = inspect_gguf(CONVERTED)
    shown = dict(result)
    if 'converted' in result:
        shown['converted'] = inspect_summary(result['converted'])
    compact_result(OUT / 'convert_result.json', result, shown)
    if rc != 0:
        raise SystemExit(rc)


def parse_log(path: Path, with_logits: bool) -> dict:
    lines = path.read_text(errors='replace').splitlines()
    tokens = []
    logits = []
    walls = []
    checksums = []
    open_rc = None
    i = 0
    while i < len(lines):
        if lines[i] == 'OPEN_RC' and i + 1 < len(lines):
            open_rc = int(lines[i + 1])
            i += 2
            continue
        if lines[i] == 'TOKEN_INDEX' and i + 3 < len(lines):
            index = int(lines[i + 1])
            if lines[i + 2] != 'TOKEN_ID':
                raise ValueError(f'bad token record at line {i + 1}')
            tokens.append({'index': index, 'id': int(lines[i + 3])})
            i += 4
            if with_logits:
                values = [int(x) for x in lines[i:i + VOCAB]]
                if len(values) != VOCAB:
                    raise ValueError(f'short logit record at line {i + 1}')
                logits.extend(values)
                i += VOCAB
            continue
        if lines[i] == 'WALL_NS' and i + 1 < len(lines):
            walls.append(int(lines[i + 1]))
            i += 2
            continue
        if lines[i] == 'TOKEN_CHECKSUM' and i + 1 < len(lines):
            checksums.append(int(lines[i + 1]))
            i += 2
            continue
        i += 1
    return {'open_rc': open_rc, 'tokens': tokens, 'logits': logits,
            'wall_ns': walls, 'token_checksums': checksums}


def quality() -> None:
    results = {}
    for variant in ('old', 'fixed'):
        elf = OUT / f'{variant}_quality.elf'
        log = OUT / f'{variant}_quality.log'
        run = run_elf(elf, log, 240)
        parsed = parse_log(log, True)
        results[variant] = {'run': run, **parsed}
        print('QUALITY_RUN', variant, run['rc'], run['log_bytes'], run['log_sha256'],
              'tokens', [t['id'] for t in parsed['tokens']], flush=True)
    a, b = results['old'], results['fixed']
    common = min(len(a['logits']), len(b['logits']))
    mismatch = next((i for i in range(common) if a['logits'][i] != b['logits'][i]), None)
    exact = (a['run']['rc'] == 0 and b['run']['rc'] == 0 and
             a['tokens'] == b['tokens'] and a['logits'] == b['logits'] and
             a['run']['log_sha256'] == b['run']['log_sha256'])
    summary = {'exact': exact, 'token_equal': a['tokens'] == b['tokens'],
               'logits_equal': a['logits'] == b['logits'],
               'log_hash_equal': a['run']['log_sha256'] == b['run']['log_sha256'],
               'old_log_sha256': a['run']['log_sha256'],
               'fixed_log_sha256': b['run']['log_sha256'],
               'old_logits': len(a['logits']), 'fixed_logits': len(b['logits']),
               'first_mismatch': mismatch,
               'old_tokens': [t['id'] for t in a['tokens']],
               'fixed_tokens': [t['id'] for t in b['tokens']],
               'old_rc': a['run']['rc'], 'fixed_rc': b['run']['rc']}
    compact_result(OUT / 'quality_result.json', summary)
    if not exact:
        raise SystemExit(2)


def speed(pairs: int) -> None:
    results = []
    # Alternate order on each pair to reduce thermal/order bias.
    order = ['old', 'fixed'] if pairs % 2 else ['fixed', 'old']
    for pair in range(pairs):
        if pair % 2:
            order = ['fixed', 'old']
        else:
            order = ['old', 'fixed']
        for variant in order:
            elf = OUT / f'{variant}_speed.elf'
            log = OUT / f'{variant}_speed_{pair}.log'
            run = run_elf(elf, log, 180)
            parsed = parse_log(log, False)
            item = {'pair': pair, 'variant': variant, 'run': run, **parsed}
            results.append(item)
            print('SPEED_RUN', json.dumps({'pair': pair, 'variant': variant,
                  'rc': run['rc'], 'wall_ns': parsed['wall_ns'],
                  'cpu_seconds': run['cpu_seconds'],
                  'tokens': [t['id'] for t in parsed['tokens']],
                  'checksum': parsed['token_checksums']}), flush=True)
            (OUT / 'speed_partial.json').write_text(json.dumps({'runs': results}, sort_keys=True, indent=2) + '\n')
    by_variant = {}
    for variant in ('old', 'fixed'):
        runs = [r for r in results if r['variant'] == variant and r['run']['rc'] == 0]
        by_variant[variant] = {
            'count': len(runs),
            'wall_ns_mean': sum(r['wall_ns'][0] for r in runs) / len(runs) if runs else None,
            'cpu_seconds_mean': sum(r['run']['cpu_seconds'] for r in runs) / len(runs) if runs else None,
            'tokens': [[t['id'] for t in r['tokens']] for r in runs],
        }
    old = by_variant['old']
    fixed = by_variant['fixed']
    summary = {'pairs': pairs, 'runs': results, 'by_variant': by_variant,
               'wall_ratio_old_over_fixed': old['wall_ns_mean'] / fixed['wall_ns_mean'] if old['wall_ns_mean'] and fixed['wall_ns_mean'] else None,
               'cpu_ratio_old_over_fixed': old['cpu_seconds_mean'] / fixed['cpu_seconds_mean'] if old['cpu_seconds_mean'] and fixed['cpu_seconds_mean'] else None,
               'token_sequences_equal': all(r['tokens'] == results[0]['tokens'] for r in results)}
    compact_result(OUT / 'speed_result.json', summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['convert', 'inspect', 'quality', 'speed'])
    ap.add_argument('--pairs', type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == 'convert':
        convert()
    elif args.mode == 'inspect':
        value = inspect_gguf(CONVERTED)
        compact_result(OUT / 'inspect_result.json', value, inspect_summary(value))
    elif args.mode == 'quality':
        quality()
    else:
        if args.pairs < 1 or args.pairs > 3:
            raise ValueError('pairs must be 1..3')
        speed(args.pairs)


if __name__ == '__main__':
    main()
