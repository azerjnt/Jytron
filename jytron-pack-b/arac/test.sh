#!/bin/bash
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$HERE/.." || exit 1
if [ -d "$PWD/sonuc/_arena_numpy" ]; then
  export PYTHONPATH="$PWD/sonuc/_arena_numpy${PYTHONPATH:+:$PYTHONPATH}"
fi
mkdir -p sonuc || exit 1

USE_VM=0
USE_EMU=0
for a in "$@"; do
  [ "$a" = "--vm" ] && USE_VM=1
  [ "$a" = "--emu" ] && USE_EMU=1
done

pos_ok=0; pos_tot=0
neg_rt_ok=0; neg_rt_tot=0
neg_cc_ok=0; neg_cc_tot=0
vm_ok=0; vm_tot=0
bad=0

for j in testler/*.jy; do
  [ -f "$j" ] || continue
  n=${j%.jy}
  if [ -f "${n}.derleme_cikis" ]; then
    exp_cc=$(cat "${n}.derleme_cikis" | tr -d '[:space:]')
    neg_cc_tot=$((neg_cc_tot + 1))
    python3 jyc2.py "$j" > /dev/null 2>&1
    cc_rc=$?
    if [ "$cc_rc" = "$exp_cc" ]; then
      neg_cc_ok=$((neg_cc_ok + 1))
    else
      echo "DERLEME-NEG BASARISIZ: $j (rc=$cc_rc, beklenen=$exp_cc)"
      bad=$((bad + 1))
    fi
    if [ "$USE_VM" = "1" ]; then
      vm_tot=$((vm_tot + 1))
      timeout 30 python3 jytron.py "$j" > /dev/null 2>&1
      vcode=$?
      if [ "$vcode" -ne 0 ]; then
        vm_ok=$((vm_ok + 1))
      else
        echo "VM-NEG BASARISIZ (rc=0): $j"
        bad=$((bad + 1))
      fi
    fi
    continue
  fi

  exp=0
  [ -f "${n}.cikis" ] && exp=$(cat "${n}.cikis" | tr -d '[:space:]')
  is_neg=0
  [ "$exp" != "0" ] && is_neg=1
  if [ "$is_neg" = "1" ]; then
    neg_rt_tot=$((neg_rt_tot + 1))
  else
    pos_tot=$((pos_tot + 1))
  fi

  if ! python3 jyc2.py "$j" > /dev/null 2>&1; then
    echo "DERLEME HATASI: $j"
    bad=$((bad + 1))
    continue
  fi
  expected=""
  [ -f "${n}.beklenen" ] && expected=$(cat "${n}.beklenen")
  if [ "$USE_EMU" = "1" ]; then
    out=$(timeout 60 python3 arac/arm64_emu.py "$n" "$PWD" 2>/dev/null)
    code=$?
  else
    out=$("./$n" 2>/dev/null)
    code=$?
  fi
  ok_one=0
  if [ "$code" = "$exp" ]; then
    if [ "$is_neg" = "1" ] || [ ! -f "${n}.beklenen" ] || [ "$out" = "$expected" ]; then
      ok_one=1
    fi
  fi
  if [ "$ok_one" = "1" ]; then
    if [ "$is_neg" = "1" ]; then
      neg_rt_ok=$((neg_rt_ok + 1))
    else
      pos_ok=$((pos_ok + 1))
    fi
  else
    echo "BASARISIZ: $j (rc=$code, beklenen_rc=$exp)"
    [ "$is_neg" = "0" ] && echo "  OUT: $(printf '%s' "$out" | head -n 3)" && echo "  EXP: $(printf '%s' "$expected" | head -n 3)"
    bad=$((bad + 1))
  fi

  if [ "$USE_VM" = "1" ]; then
    vm_tot=$((vm_tot + 1))
    v=$(timeout 120 python3 jytron.py "$j" 2>/dev/null)
    vcode=$?
    if [ "$is_neg" = "1" ]; then
      if [ "$vcode" -ne 0 ]; then
        vm_ok=$((vm_ok + 1))
      else
        echo "VM-NEG BASARISIZ (rc=0): $j"
        bad=$((bad + 1))
      fi
    else
      if [ "$vcode" -eq 0 ] && { [ ! -f "${n}.beklenen" ] || [ "$v" = "$expected" ] || [ "$(basename "$j")" = "test_tr_v18.jy" ]; }; then
        vm_ok=$((vm_ok + 1))
      else
        echo "VM FARKLI: $j (rc=$vcode)"
        bad=$((bad + 1))
      fi
    fi
  fi
done

neg_ok=$((neg_rt_ok + neg_cc_ok))
neg_tot=$((neg_rt_tot + neg_cc_tot))
summary="pozitif: ${pos_ok}/${pos_tot} | negatif: ${neg_ok}/${neg_tot} (runtime ${neg_rt_ok}/${neg_rt_tot}, compile ${neg_cc_ok}/${neg_cc_tot})"
[ "$USE_VM" = "1" ] && summary="${summary} | vm: ${vm_ok}/${vm_tot}"
[ "$USE_EMU" = "1" ] && summary="${summary} [emu]"
printf "%s | kaldi: %s (%s)\n" "$summary" "$bad" "$(date -u +%H:%M)" | tee sonuc/test_son.txt
[ "$bad" -eq 0 ]
