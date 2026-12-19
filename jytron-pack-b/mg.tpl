dizi sc[@NB@]
dizi y[@R@]
paket w[@RK@]
int8 x[@K@]
i = 0
pa = 0
pd = 0
tekrar i < @RK@
    w[i] = pa * @WM@ + @WA@ - 7
    pa = pa + 7
    pd = pd + 1
    eger pd == 5
        pd = 0
        pa = pa + 1
    son
    eger pa >= 15
        pa = pa - 15
    son
    i = i + 1
son
i = 0
ux = 0
tekrar i < @K@
    x[i] = (ux - 50) * @XM@ + @XA@
    ux = ux + 13
    eger ux >= 101
        ux = ux - 101
    son
    i = i + 1
son
i = 0
tekrar i < @NB@
    sc[i] = @N@
    i = i + 1
son
sc[0] = @S0@
sc[1] = @S1@
matvec4f(w, x, sc, y, @R@, @K@, @T@)
r = 0
tekrar r < @R@
    yaz(y[r])
    r = r + 1
son
