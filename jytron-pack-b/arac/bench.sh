#!/bin/bash
# model ileri gecisi (t25, 3 katman, 655360 agirlik): Jytron native ve numpy fp32 taban
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$HERE/.." || exit 1
N=${1:-20001}
mk(){
  { head -45 testler/t25.jy; echo "rep = 0"; echo "while rep < $1"; sed -n '46,52p' testler/t25.jy; echo "rep = rep + 1"; echo "end"; echo "yaz(lg[0])"; } > "sonuc/b_$1.jy"
  python3 jyc2.py "sonuc/b_$1.jy" > /dev/null
}
mk 1 || exit 1
mk "$N" || exit 1
s=$(date +%s.%N); ./sonuc/b_1 > /dev/null; m=$(date +%s.%N); ./sonuc/b_$N > /dev/null; e=$(date +%s.%N)
us=$(awk -v s="$s" -v m="$m" -v e="$e" -v n="$N" 'BEGIN{printf "%.1f", ((e-m)-(m-s))/(n-1)*1e6}')
np=$(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 arac/npbench.py 2>&1 | grep -o '[0-9.]* us/gecis' | head -1 | awk '{print $1}')
if [ -n "$np" ]; then
  oran=$(awk -v a="$np" -v b="$us" 'BEGIN{printf "%.2f", a/b}')
  np_label="${np}us"
  oran_label="${oran}x"
else
  np_label="unavailable"
  oran_label="NA"
  echo "numpy fp32 unavailable (NumPy missing in this runner)" >&2
fi
h=$(git rev-parse --short HEAD 2>/dev/null || true)
[ -n "$h" ] || h="unknown"
echo "$(date +%m-%d_%H:%M) git=$h jytron=${us}us numpy_fp32=${np_label} oran=${oran_label} $2" | tee -a sonuc/bench.log
