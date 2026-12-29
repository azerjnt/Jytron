import base64, hashlib, io, json, lzma, shutil, tarfile, urllib.request
from pathlib import Path

ROOT=Path('/home/bridgeuser/jytron')
OUT=ROOT/'arena_jtq_real_fixed'
BASE='https://raw.githubusercontent.com/azerjnt/Jytron/dfebdcd6d40810a3ca6e3edbc064e214e6910ffb/'
MODEL='/home/bridgeuser/jytron/arena_jtq_real_fixed/SmolLM2-135M-Instruct-f16-JTQ-auto.gguf'
VOCAB=49152
PROMPT=19556
TOKENS=4
CODEC_B64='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'
EXPECTED_SOURCES={
 'old_quality':'f2ba4d60ed610b2d094743b6b2c326314b8f1a6e39a8fa30606ecdb298dc2235',
 'old_speed':'d8ee5c7d8edcfd62b2314479c8bef28e3dcdeab447a9693d1d4f5e2fe4d5e530',
 'fixed_quality':'39b33220114977a85786b5f41a3c2416f9f32ff5d83db402c0e21918e8e62ab6',
 'fixed_speed':'de3c8885070b44e7e452d33e35168100bcc3580d66562303b66108f5dbdbdabd',
}
COMMON={
 'lib/transformer_stream.jy':'3c86157b065dd1c7713adca2b25a5884e6d6420c825ff38b3c2dde28a58865fc',
 'lib/jtq_policy.jy':'dfa887a21f9fb11955def7aaec809a44318850696e6d906adbafc03f5a73e7e8',
 'lib/joe.jy':'6d83a02bb3f10b7b8f5ea7bc6a6693adb9a951100acb1cf83de3ffd3d2fe8361',
 'lib/sys_ram.jy':'5fe7633714f5a1801aad4f2d82852e351e76ea43e1a0688d1a29febda6c07476',
 'selfhost/jquant/jtq_convert.jy':'253a12d14c3d3a571c1463ed14c24e6c972af689242b1ea08a288e9dab891780',
 'lib/jtq.jy':'216b884765f4139a7349617c9ee99f1c22707687be9ea1ccf03feb5a6e0e4207',
}
CONVERTER_SOURCE_SHA='58d638d7c51023d19e2538741249c37d084766420fb0a680eabfc5b39d6c8f7d'
RUNTIME=None

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def inline_text(text: str, base: Path, seen: set[Path]) -> str:
    """Inline quoted include lines, preserving all other source text."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("include "):
            raw = stripped[len("include ") :].strip()
            if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
                inc = Path(raw[1:-1])
                if not inc.is_absolute():
                    inc = base / inc
                inc = inc.resolve()
                if inc in seen:
                    continue
                seen.add(inc)
                out.append(inline_text(inc.read_text(encoding="utf-8"), inc.parent, seen))
                continue
        out.append(line)
    return "\n".join(out) + "\n"

def make_runtime(jtq_text: str, vocab: int, capture_logits: bool) -> str:
    # Replace the include before recursively inlining it.  The old and new
    # sources therefore see exactly the same policy and Joe dependencies.
    text = RUNTIME.read_text(encoding="utf-8")
    anchor = 'include "jtq.jy"'
    if text.count(anchor) != 1:
        raise RuntimeError("streaming runtime JTQ include anchor changed")
    text = text.replace(anchor, jtq_text, 1)
    source = inline_text(text, RUNTIME.parent, set())
    if capture_logits:
        anchor = "f32 ts_top_val[64]"
        if source.count(anchor) != 1:
            raise RuntimeError("streaming runtime top-k declaration changed")
        source = source.replace(
            anchor, anchor + f"\nf32 ts_all_logits[{vocab}]", 1,
        )
        anchor = "      if v == target_id"
        if source.count(anchor) != 1:
            raise RuntimeError("streaming runtime logit anchor changed")
        source = source.replace(
            anchor, "      ts_all_logits[v] = lv\n" + anchor, 1,
        )
    return source

def driver(model: str, vocab: int, prompt: int, tokens: int, capture: bool) -> str:
    if capture:
        body = f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print("OPEN_RC")
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  tok = 0
  i = 0
  while i < {tokens}
    if i == 0
      tok = ts_forward_token({prompt}, 0, 0 - 1)
    else
      tok = ts_forward_token(tok, i, 0 - 1)
    end
    print("TOKEN_INDEX")
    print(i)
    print("TOKEN_ID")
    print(tok)
    v = 0
    while v < {vocab}
      print(f64_bits(ts_all_logits[v]))
      v = v + 1
    end
    i = i + 1
  end
  tmp = ts_close()
end
print("DONE")
'''
    else:
        body = f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print("OPEN_RC")
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  t0 = clock_ns()
  tok = 0
  checksum = 0
  i = 0
  while i < {tokens}
    if i == 0
      tok = ts_forward_token({prompt}, 0, 0 - 1)
    else
      tok = ts_forward_token(tok, i, 0 - 1)
    end
    print("TOKEN_INDEX")
    print(i)
    print("TOKEN_ID")
    print(tok)
    checksum = checksum + tok
    i = i + 1
  end
  t1 = clock_ns()
  print("WALL_NS")
  print(t1 - t0)
  print("TOKEN_CHECKSUM")
  print(checksum)
  tmp = ts_close()
end
print("DONE")
'''
    return body

def main():
 global RUNTIME
 OUT.mkdir(exist_ok=True)
 raw=base64.b64decode(CODEC_B64)
 assert hashlib.sha256(raw).hexdigest()=='8fa2bfc1b516512c2caf7d860dbca3f9f7dbb7d59e8161a393203f6cd7346969'
 codecs=OUT/'codecs'
 codecs.mkdir(exist_ok=True)
 with tarfile.open(fileobj=io.BytesIO(lzma.decompress(raw)),mode='r:') as t:
  for m in t.getmembers():
   assert m.isfile() and '/' not in m.name
   (codecs/m.name).write_bytes(t.extractfile(m).read())
 old=(codecs/'old_jtq.jy').read_bytes()
 fixed=(codecs/'fixed_jtq.jy').read_bytes()
 assert hashlib.sha256(old).hexdigest()=='216b884765f4139a7349617c9ee99f1c22707687be9ea1ccf03feb5a6e0e4207'
 assert hashlib.sha256(fixed).hexdigest()=='aa3c43d63cca291b258117012bd8a485704dcd792dc7cdd47d029d20de4635d3'
 common=OUT/'src_common'
 if common.exists(): shutil.rmtree(common)
 for rel,expected in COMMON.items():
  data=urllib.request.urlopen(BASE+rel,timeout=45).read()
  actual=hashlib.sha256(data).hexdigest()
  assert actual==expected,(rel,actual,expected)
  p=common/rel
  p.parent.mkdir(parents=True,exist_ok=True)
  p.write_bytes(data)
  print('DOWNLOAD_OK',rel,len(data),actual,flush=True)
 for variant in ('old','fixed'):
  dst=OUT/('src_'+variant)
  if dst.exists(): shutil.rmtree(dst)
  shutil.copytree(common,dst)
  (dst/'lib/jtq.jy').write_bytes(old if variant=='old' else fixed)
 for variant in ('old','fixed'):
  src=OUT/('src_'+variant)
  RUNTIME=src/'lib/transformer_stream.jy'
  jtq=(src/'lib/jtq.jy').read_text()
  for mode,capture in (('quality',True),('speed',False)):
   stem=variant+'_'+mode
   source=make_runtime(jtq,VOCAB,capture)+driver(MODEL,VOCAB,PROMPT,TOKENS,capture)
   actual=hashlib.sha256(source.encode()).hexdigest()
   assert actual==EXPECTED_SOURCES[stem],(stem,actual,EXPECTED_SOURCES[stem])
   p=OUT/(stem+'.jy')
   p.write_text(source)
   print('SOURCE_OK',stem,len(source.encode()),actual,flush=True)
 converter=inline_text((OUT/'src_fixed/selfhost/jquant/jtq_convert.jy').read_text(),OUT/'src_fixed/selfhost/jquant',set())
 actual=hashlib.sha256(converter.encode()).hexdigest()
 assert actual==CONVERTER_SOURCE_SHA,(actual,CONVERTER_SOURCE_SHA)
 (OUT/'jtq_convert.jy').write_text(converter)
 print('CONVERTER_SOURCE_OK',len(converter.encode()),actual,flush=True)
 print('PREPARE_OK',flush=True)

if __name__=='__main__':
 main()
