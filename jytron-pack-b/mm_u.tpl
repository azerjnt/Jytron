p = 0
tekrar p < @P
  matvec4(w, x, sc, y, @R, @K, @T)
  p = p + 1
son
s = 0
r = 0
tekrar r < @R
  s = s + y[r]
  r = r + 1
son
yaz(s)
