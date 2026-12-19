i = 0
c = 3
tekrar i < @N
  w[i] = c
  c = c + 7
  eger c > 15
    c = c - 16
  son
  i = i + 1
son
i = 0
j = 0
tekrar i < @K
  x[i] = j - 11
  j = j + 5
  eger j > 22
    j = j - 23
  son
  i = i + 1
son
b = 0
m = 1
tekrar b < @NB
  sc[b] = m
  m = m + 1
  eger m > 3
    m = 1
  son
  b = b + 1
son
p = 0
tekrar p < @P
  r = 0
  tekrar r < @R
    acc = 0
    ro = r * @K
    bo = 0
    b = 0
    tekrar b < @NB
      acc = acc + sc[b] * nokta4(w, x, 32, ro + bo, bo)
      bo = bo + 32
      b = b + 1
    son
    y[r] = acc
    r = r + 1
  son
  p = p + 1
son
s = 0
r = 0
tekrar r < @R
  s = s + y[r]
  r = r + 1
son
yaz(s)
