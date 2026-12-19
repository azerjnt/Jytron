dizi sc[@NB@]
dizi s1[@NB@]
dizi s2[@NB@]
dizi y[@R@]
dizi y1[@R@]
dizi y2[@R@]
paket w[@RK@]
int8 x[@K@]
i = 0
pa = 0
pd = 0
tekrar i < @RK@
    w[i] = pa - 7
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
    x[i] = ux - 50
    ux = ux + 13
    eger ux >= 101
        ux = ux - 101
    son
    i = i + 1
son
i = 0
sv = 0
so = 0
tekrar i < @NB@
    sc[i] = @B@ + sv + so
    s1[i] = 1
    s2[i] = 15360
    sv = sv + 37
    eger sv >= 2048
        sv = sv - 2048
    son
    so = 32768 - so
    i = i + 1
son
matvec4f(w, x, sc, y, @R@, @K@, @T@)
matvec4(w, x, s1, y1, @R@, @K@)
matvec4f(w, x, s2, y2, @R@, @K@)
bad = 0
r = 0
tekrar r < @R@
    yaz(y[r])
    eger y1[r] != y2[r]
        bad = bad + 1
    son
    r = r + 1
son
yaz(bad)
