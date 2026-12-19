#!/bin/bash
# opb.sh N "govde": t25 hazirligi (satir 1-46) + govdeyi N kez tekrarlar, us/tekrar yazar
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$HERE/.." || exit 1
N=$1; body=$2
mk(){
  { head -46 testler/t25.jy; echo "rep = 0"; echo "while rep < $1"; printf "%b\n" "$body"; echo "rep = rep + 1"; echo "end"; echo "yaz(lg[0])"; } > "sonuc/o_$1.jy"
  python3 jyc2.py "sonuc/o_$1.jy" > /dev/null || exit 1
}
mk 1 || exit 1
mk "$N" || exit 1
s=$(date +%s.%N); ./sonuc/o_1 > /dev/null; m=$(date +%s.%N); ./sonuc/o_$N > /dev/null; e=$(date +%s.%N)
awk -v s="$s" -v m="$m" -v e="$e" -v n="$N" -v b="$body" 'BEGIN{printf "%8.1f us  %s\n", ((e-m)-(m-s))/(n-1)*1e6, b}'
