R=$1; K=$2; P=$3; OUT=$4; REF=$5
V=("0 - 127" "0 - 90" "0 - 62" "0 - 42" "0 - 27" "0 - 15" "0 - 6" 0 6 15 27 42 62 90 127 0)
{
  cat mm_a.tpl
  for k in $(seq 0 15); do echo "t[$k] = ${V[$k]}"; done
  cat mm_b.tpl
  if [ "$REF" = ref ]; then cat mm_r.tpl; fi
} | sed -e "s/@NB/$((K/32))/g" -e "s/@N/$((R*K))/g" -e "s/@R/$R/g" -e "s/@K/$K/g" -e "s/@P/$P/g" > $OUT
