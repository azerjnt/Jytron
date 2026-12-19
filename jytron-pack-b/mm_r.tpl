bad = 0
r = 0
tekrar r < @R
  acc = 0
  b = 0
  tekrar b < @NB
    q = 0
    k = 0
    tekrar k < 32
      q = q + t[w[r * @K + b * 32 + k] + 7] * x[b * 32 + k]
      k = k + 1
    son
    acc = acc + sc[b] * q
    b = b + 1
  son
  d = y[r] - acc
  bad = bad + d * d
  r = r + 1
son
yaz(bad)
