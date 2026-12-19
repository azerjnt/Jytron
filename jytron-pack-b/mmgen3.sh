R=$1; K=$2; P=$3; OUT=$4; REF=$5; T=$6
V=("0 - 127" "0 - 98" "0 - 76" "0 - 58" "0 - 41" "0 - 26" "0 - 13" 0 13 26 41 58 76 98 127 0)
{
  cat mm_a.tpl
  for k in $(seq 0 15); do echo "t[$k] = ${V[$k]}"; done
  cat mm_f.tpl mm_u.tpl
  if [ "$REF" = ref ]; then cat mm_r.tpl; fi
} | sed -e "s/@NB/$((K/32))/g" -e "s/@N/$((R*K))/g" -e "s/@R/$R/g" -e "s/@K/$K/g" -e "s/@P/$P/g" -e "s/@T/$T/g" > $OUT
