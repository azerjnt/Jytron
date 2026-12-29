#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
int jtqk_matvec_range(const uint8_t *file, uint64_t file_size, uint64_t base, uint32_t first_row, uint32_t rows, uint32_t cols, const double *x, double *out);
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *d = malloc(n); fread(d, 1, n, f); fclose(f);
    uint64_t base = strtoull(argv[2], 0, 10); uint32_t rows = atoi(argv[3]), cols = atoi(argv[4]);
    double *x = malloc(cols * 8), *o = malloc(rows * 8);
    for (uint32_t i = 0; i < cols; i++) x[i] = (double)((float)((int)(i % 17) - 8) / 8.0f);
    int rc = jtqk_matvec_range(d, n, base, 0, rows, cols, x, o);
    printf("%d\n", rc);
    for (uint32_t r = 0; r < rows; r++) { uint64_t b; memcpy(&b, &o[r], 8); printf("%llu\n", (unsigned long long)b); }
    return 0;
}
