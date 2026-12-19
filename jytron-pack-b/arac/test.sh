#!/bin/bash
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$HERE/.." || exit 1
# Use the workcopy-local NumPy wheel when present; never install into system Python.
if [ -d "$PWD/sonuc/_arena_numpy" ]; then
  export PYTHONPATH="$PWD/sonuc/_arena_numpy${PYTHONPATH:+:$PYTHONPATH}"
fi
mkdir -p sonuc || exit 1
ok=0
kotu=0
for j in testler/*.jy; do
  [ -f "$j" ] || continue
  n=${j%.jy}
  if ! python3 jyc2.py "$j" > /dev/null 2>&1; then
    echo "DERLEME HATASI: $j"
    kotu=$((kotu+1))
    continue
  fi
  exp=0
  [ -f "${n}.cikis" ] && exp=$(cat "${n}.cikis")
  expected=""
  [ -f "${n}.beklenen" ] && expected=$(cat "${n}.beklenen")
  out=$(./"$n" 2>/dev/null); code=$?
  if [ "$out" = "$expected" ] && [ "$code" = "$exp" ]; then
    ok=$((ok+1))
  else
    echo "BASARISIZ: $j (cikis $code)"
    kotu=$((kotu+1))
  fi
  if [ "${1:-}" = "--vm" ] && [ "$exp" = "0" ]; then
    v=$(timeout 200 python3 jytron.py "$j" 2>&1); vcode=$?
    if [ "$v" != "$expected" ] || [ "$vcode" -ne 0 ]; then
      echo "VM FARKLI: $j (cikis $vcode)"
      kotu=$((kotu+1))
    fi
  fi
done
printf "test: %s gecti, %s kaldi %s\n" "$ok" "$kotu" "$(date +%H:%M)" | tee sonuc/test_son.txt
[ "$kotu" -eq 0 ]
