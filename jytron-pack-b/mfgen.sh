R=$1; K=$2; B=$3; T=$4
sed "s/@R@/$R/g; s/@K@/$K/g; s/@B@/$B/g; s/@T@/$T/g; s/@NB@/$((K/32))/g; s/@RK@/$((R*K))/g" mf.tpl > $5
