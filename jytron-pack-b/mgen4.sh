R=$1; K=$2
sed "s/@R@/$R/g; s/@K@/$K/g; s/@N@/$3/g; s/@S0@/$4/g; s/@S1@/$5/g; s/@WM@/$6/g; s/@WA@/$7/g; s/@XM@/$8/g; s/@XA@/$9/g; s/@T@/${10}/g; s/@NB@/$((K/32))/g; s/@RK@/$((R*K))/g" mg.tpl > ${11}
