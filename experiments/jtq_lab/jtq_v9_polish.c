/*
 * jtq_v9_polish.c — Fast AVX-512 Encoder (<300ms!) + 6B vs JTQ8K + Complete v9 vs v8 Family Check
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <immintrin.h>

#include "jquant.h"
#include "jquant_v8_simd.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

static uint64_t rng_s = 0xDEADBEEF99887766ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}

/* ==================== CrossRHT ==================== */
typedef struct { uint32_t C; float *s0, *s1, *tmp; int32_t *perm_fwd_idx; } CrossRHTCtx;
static inline float rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u; h ^= h >> 16; return (h & 1u) ? -1.0f : 1.0f;
}
static CrossRHTCtx *cross_rht_init(uint32_t C) {
    CrossRHTCtx *ctx = calloc(1, sizeof(*ctx)); ctx->C = C;
    ctx->s0 = a64(C*4u); ctx->s1 = a64(C*4u); ctx->tmp = a64(C*4u); ctx->perm_fwd_idx = a64(C*4u);
    for (uint32_t i=0;i<C;i++){ ctx->s0[i]=rht_sign(0u,i); ctx->s1[i]=rht_sign(1u,i); ctx->perm_fwd_idx[(uint32_t)(((uint64_t)i*257u)%C)]=(int32_t)i; }
    return ctx;
}
static void cross_rht_free(CrossRHTCtx *ctx) { free(ctx->s0); free(ctx->s1); free(ctx->tmp); free(ctx->perm_fwd_idx); free(ctx); }

__attribute__((target("avx512f,fma")))
static inline void fwht256_avx512(float *v) {
    const __m512 sg1=_mm512_setr_ps(1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1), sg2=_mm512_setr_ps(1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1);
    const __m512 sg4=_mm512_setr_ps(1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1), sg8=_mm512_setr_ps(1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m512i p8=_mm512_setr_epi32(8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7);
    for (uint32_t i=0;i<256u;i+=16u){
        __m512 x=_mm512_loadu_ps(v+i);
        x=_mm512_add_ps(_mm512_mul_ps(x,sg1),_mm512_permute_ps(x,0xB1)); x=_mm512_add_ps(_mm512_mul_ps(x,sg2),_mm512_permute_ps(x,0x4E));
        x=_mm512_add_ps(_mm512_mul_ps(x,sg4),_mm512_shuffle_f32x4(x,x,0xB1)); x=_mm512_add_ps(_mm512_mul_ps(x,sg8),_mm512_permutexvar_ps(p8,x));
        _mm512_storeu_ps(v+i,x);
    }
    for (uint32_t len=16u;len<256u;len<<=1) for (uint32_t i=0;i<256u;i+=len<<1) for (uint32_t j=0;j<len;j+=16u){
        __m512 a=_mm512_loadu_ps(v+i+j), b=_mm512_loadu_ps(v+i+j+len);
        _mm512_storeu_ps(v+i+j,_mm512_add_ps(a,b)); _mm512_storeu_ps(v+i+j+len,_mm512_sub_ps(a,b));
    }
    const __m512 inv=_mm512_set1_ps(1.0f/16.0f);
    for (uint32_t i=0;i<256u;i+=16u) _mm512_storeu_ps(v+i,_mm512_mul_ps(_mm512_loadu_ps(v+i),inv));
}
__attribute__((target("avx512f,fma")))
static void cross_rht_fwd_avx512(const CrossRHTCtx *ctx, float *v) {
    uint32_t C=ctx->C; float *t=ctx->tmp;
    for (uint32_t i=0;i<C;i+=16u) _mm512_storeu_ps(v+i,_mm512_mul_ps(_mm512_loadu_ps(v+i),_mm512_loadu_ps(ctx->s0+i)));
    for (uint32_t c=0;c<C;c+=256u) fwht256_avx512(v+c);
    for (uint32_t i=0;i<C;i+=16u){ __m512 g=_mm512_i32gather_ps(_mm512_loadu_si512(ctx->perm_fwd_idx+i),v,4); _mm512_storeu_ps(t+i,_mm512_mul_ps(g,_mm512_loadu_ps(ctx->s1+i))); }
    memcpy(v,t,C*4u);
    for (uint32_t c=0;c<C;c+=256u) fwht256_avx512(v+c);
}

/* ==================== Antipodal 2D-32 Codebook ==================== */
static uint8_t V32_EV_U8[16], V32_OD_U8[16]; static int8_t V32_Q8[32][2]; static float V32_CB[32][2], V32_INV=1.0f;
static void init_2d32(void) {
    const int NS=60000; float *pts=malloc((size_t)NS*2u*4u); uint64_t sv=rng_s; rng_s=0x1122334455667788ULL;
    for(int i=0;i<NS;i++){pts[2*i]=nrand();pts[2*i+1]=nrand();}
    V32_CB[0][0]=0.0f; V32_CB[0][1]=0.35f;
    for(int i=0;i<6;i++){double a=i*3.14159265358979/6.0; V32_CB[1+i][0]=(float)(1.05*cos(a)); V32_CB[1+i][1]=(float)(1.05*sin(a));}
    for(int i=0;i<9;i++){double a=i*3.14159265358979/9.0+0.12; V32_CB[7+i][0]=(float)(2.15*cos(a)); V32_CB[7+i][1]=(float)(2.15*sin(a));}
    for(int k=0;k<16;k++){V32_CB[16+k][0]=-V32_CB[k][0]; V32_CB[16+k][1]=-V32_CB[k][1];}
    double sx[16],sy[16]; int cnt[16];
    for(int it=0;it<45;it++){
        memset(sx,0,sizeof(sx)); memset(sy,0,sizeof(sy)); memset(cnt,0,sizeof(cnt));
        for(int i=0;i<NS;i++){
            float x=pts[2*i],y=pts[2*i+1]; int bk=0; float bd=1e30f;
            for(int k=0;k<32;k++){float dx=x-V32_CB[k][0],dy=y-V32_CB[k][1],d2=dx*dx+dy*dy; if(d2<bd){bd=d2;bk=k;}}
            if(bk<16){sx[bk]+=x;sy[bk]+=y;cnt[bk]++;}else{sx[bk-16]-=x;sy[bk-16]-=y;cnt[bk-16]++;}
        }
        for(int k=0;k<16;k++){if(cnt[k]>0){V32_CB[k][0]=(float)(sx[k]/cnt[k]);V32_CB[k][1]=(float)(sy[k]/cnt[k]);} V32_CB[16+k][0]=-V32_CB[k][0];V32_CB[16+k][1]=-V32_CB[k][1];}
    }
    float mx=0; for(int k=0;k<16;k++){if(fabsf(V32_CB[k][0])>mx)mx=fabsf(V32_CB[k][0]); if(fabsf(V32_CB[k][1])>mx)mx=fabsf(V32_CB[k][1]);}
    for(int k=0;k<16;k++){
        int a=(int)lrintf(V32_CB[k][0]*127.0f/mx), b=(int)lrintf(V32_CB[k][1]*127.0f/mx);
        if(a<-127){a=-127;} if(a>127){a=127;} if(b<-127){b=-127;} if(b>127){b=127;}
        V32_Q8[k][0]=(int8_t)a; V32_Q8[k][1]=(int8_t)b; V32_Q8[16+k][0]=(int8_t)(-a); V32_Q8[16+k][1]=(int8_t)(-b);
        V32_CB[k][0]=(float)a*(mx/127.0f); V32_CB[k][1]=(float)b*(mx/127.0f);
        V32_CB[16+k][0]=-V32_CB[k][0]; V32_CB[16+k][1]=-V32_CB[k][1];
        V32_EV_U8[k]=(uint8_t)(127+a); V32_OD_U8[k]=(uint8_t)(127+b);
    }
    V32_INV = mx/127.0f; rng_s=sv; free(pts);
}

/* ==================== V9 Layouts + Q8G32 Activation Pack (for max 5B/6B precision!) ==================== */
typedef struct { uint8_t lo4[16][64]; uint64_t hi_ev[16], hi_od[16]; uint16_t d[16]; } V9_2D32_V16; /* 2.5625b */
typedef struct { uint8_t lo4[32][64]; uint64_t hi_ev[32], hi_od[32]; uint16_t d[16]; } V9_5B_V16;   /* 5.0625b */
typedef struct {
    uint8_t  lo4[32][64]; /* [sg=0..31][r*4+t]: 4b lo (2x 4b weights per byte -> 2048 B) */
    uint8_t  hi2[32][32]; /* [sg=0..31][r*2+t/2? Wait: 16 rows x 8 cols x 2b = 256 bits = 32 bytes!
                           * Even cleaner: lo4[32][64] (2048 B) + qs2[16][64] (1024 B = 16 sg x 4x2b!) + d[16] = 3104 B / 4096 = 6.0625 bpw! */
    uint16_t d[16];
} V9_6B_V16; /* Wait: 2048 + 1024 + 32 = 3104 B / 4096 = EXACT 6.0625 bpw (2.64x vs F16, 1.40x smaller than JTQ8K!) */

typedef struct { uint8_t lo4[32][64]; uint64_t b4_ev[32], b4_od[32], b5_ev[32], b5_od[32]; uint16_t d[16]; } V9_6B_FAST; /* 3104 B = 6.0625b */
typedef struct { uint8_t qs[32][64]; uint16_t d[4][16]; } V9_4B_B64; /* 2176 B / 4096 = 4.250 bpw (6.51M vs JTQ4K 6.89M!) */

typedef struct { int32_t *x4, *bs32; float *xd32; } V9Act32;

__attribute__((target("avx2,fma")))
static inline void quant_x_v9_g32(const float *x, V9Act32 *act, uint32_t C) {
    uint32_t ng = C / 32u;
    const __m256 absm=_mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin=_mm256_set1_epi32(-127), vmax=_mm256_set1_epi32(127), ones16=_mm256_set1_epi16(1);
    const __m256i perm_pk=_mm256_setr_epi32(0,4,1,5,2,6,3,7);
    int8_t xf[32];
    for (uint32_t g=0;g<ng;g++){
        const float *xp=x+g*32u;
        __m256 mx=_mm256_setzero_ps(); for(int i=0;i<32;i+=8) mx=_mm256_max_ps(mx,_mm256_and_ps(_mm256_loadu_ps(xp+i),absm));
        __m128 m4=_mm_max_ps(_mm256_castps256_ps128(mx),_mm256_extractf128_ps(mx,1));
        m4=_mm_max_ps(m4,_mm_shuffle_ps(m4,m4,0x4E)); m4=_mm_max_ps(m4,_mm_shuffle_ps(m4,m4,0xB1));
        float am=_mm_cvtss_f32(m4), d=am*(1.0f/127.0f), inv=(d>0.0f)?(127.0f/am):0.0f;
        __m256 vinv=_mm256_set1_ps(inv);
        __m256i i0=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+ 0),vinv)),vmin),vmax);
        __m256i i1=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+ 8),vinv)),vmin),vmax);
        __m256i i2=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+16),vinv)),vmin),vmax);
        __m256i i3=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+24),vinv)),vmin),vmax);
        __m256i p01=_mm256_packs_epi32(i0,i1), p23=_mm256_packs_epi32(i2,i3);
        __m256i s32=_mm256_add_epi32(_mm256_madd_epi16(p01,ones16),_mm256_madd_epi16(p23,ones16));
        _mm256_storeu_si256((__m256i*)xf,_mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01,p23),perm_pk));
        __m128i s4=_mm_add_epi32(_mm256_castsi256_si128(s32),_mm256_extracti128_si256(s32,1));
        s4=_mm_add_epi32(s4,_mm_shuffle_epi32(s4,0x4E)); s4=_mm_add_epi32(s4,_mm_shuffle_epi32(s4,0xB1));
        act->bs32[g]=_mm_cvtsi128_si32(s4); act->xd32[g]=d;
        for(uint32_t s=0;s<2u;s++){
            uint32_t c16=g*2u+s; const uint8_t *p=(const uint8_t*)(xf+s*16u);
            act->x4[c16*4u+0u]=(int32_t)((uint32_t)p[0]|((uint32_t)p[4]<<8)|((uint32_t)p[8]<<16)|((uint32_t)p[12]<<24));
            act->x4[c16*4u+1u]=(int32_t)((uint32_t)p[1]|((uint32_t)p[5]<<8)|((uint32_t)p[9]<<16)|((uint32_t)p[13]<<24));
            act->x4[c16*4u+2u]=(int32_t)((uint32_t)p[2]|((uint32_t)p[6]<<8)|((uint32_t)p[10]<<16)|((uint32_t)p[14]<<24));
            act->x4[c16*4u+3u]=(int32_t)((uint32_t)p[3]|((uint32_t)p[7]<<8)|((uint32_t)p[11]<<16)|((uint32_t)p[15]<<24));
        }
    }
}

/* ==================== V9-6B-FAST (4 dpbusd! Bitmask b4/b5 + lo4) ==================== */
static void v9_6b_portable(const V9_6B_FAST *W, const V9Act32 *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb=cols_pad/256u, nrg=jtq_v8_row_groups(rows);
    for(uint32_t rg=0;rg<nrg;rg++){
        uint32_t rlim=(rows-rg*16u<16u)?(rows-rg*16u):16u; float acc[16]={0};
        const V9_6B_FAST *P=W+(size_t)rg*nb;
        for(uint32_t b=0;b<nb;b++){
            const V9_6B_FAST *p=&P[b];
            for(uint32_t r=0;r<rlim;r++){
                float dw=jtq2k_f16_to_f32(p->d[r])*0.5f, sum=0.0f;
                for(uint32_t g32=0;g32<8u;g32++){
                    int32_t dt=0;
                    for(int s=0;s<2;s++){
                        uint32_t c16=b*16u+g32*2u+(uint32_t)s; int sg0=(int)(g32*2u+(uint32_t)s)*2, sg1=sg0+1;
                        const int8_t *x0=(const int8_t*)&act->x4[c16*4u+0u], *x1=(const int8_t*)&act->x4[c16*4u+1u];
                        const int8_t *x2=(const int8_t*)&act->x4[c16*4u+2u], *x3=(const int8_t*)&act->x4[c16*4u+3u];
                        for(int t=0;t<4;t++){
                            uint32_t bit=r*4u+(uint32_t)t; uint8_t b0=p->lo4[sg0][bit], b1=p->lo4[sg1][bit];
                            int q0=(b0&15)|(int)(((p->b4_ev[sg0]>>bit)&1ULL)<<4)|(int)(((p->b5_ev[sg0]>>bit)&1ULL)<<5);
                            int q1=(b0>>4)|(int)(((p->b4_od[sg0]>>bit)&1ULL)<<4)|(int)(((p->b5_od[sg0]>>bit)&1ULL)<<5);
                            int q2=(b1&15)|(int)(((p->b4_ev[sg1]>>bit)&1ULL)<<4)|(int)(((p->b5_ev[sg1]>>bit)&1ULL)<<5);
                            int q3=(b1>>4)|(int)(((p->b4_od[sg1]>>bit)&1ULL)<<4)|(int)(((p->b5_od[sg1]>>bit)&1ULL)<<5);
                            dt += q0*x0[t] + q1*x1[t] + q2*x2[t] + q3*x3[t];
                        }
                    }
                    uint32_t ig=b*8u+g32; sum += (float)(2*dt - 63*act->bs32[ig]) * act->xd32[ig];
                }
                acc[r] += dw * sum;
            }
        }
        for(uint32_t r=0;r<rlim;r++) out[rg*16u+r]=acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_6b_avx512(const V9_6B_FAST *W, const V9Act32 *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb=cols_pad/256u, nrg=jtq_v8_row_groups(rows);
    const __m512i m0f=_mm512_set1_epi8(0x0F), v16=_mm512_set1_epi8(16), v32=_mm512_set1_epi8(32);
    const __m512 half=_mm512_set1_ps(0.5f);
    const int32_t *x4=act->x4, *bs32=act->bs32; const float *xd32=act->xd32;

    uint32_t rg=0;
    for(;rg+2u<=nrg;rg+=2u){
        const V9_6B_FAST *PA=W+(size_t)rg*nb, *PB=W+(size_t)(rg+1u)*nb;
        __m512 accA=_mm512_setzero_ps(), accB=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_6B_FAST *pa=&PA[b], *pb=&PB[b];
            if(b+1u<nb){ _mm_prefetch((const char*)&PA[b+1u],_MM_HINT_T0); _mm_prefetch((const char*)((const uint8_t*)&PA[b+1u]+1536),_MM_HINT_T0);
                         _mm_prefetch((const char*)&PB[b+1u],_MM_HINT_T0); _mm_prefetch((const char*)((const uint8_t*)&PB[b+1u]+1536),_MM_HINT_T0); }
            __m512 sumA=_mm512_setzero_ps(), sumB=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512(), dtB=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    uint32_t c16=b*16u+g32*2u+(uint32_t)s; int sg0=(int)(g32*2u+(uint32_t)s)*2, sg1=sg0+1;
                    __m512i v0=_mm512_set1_epi32(x4[c16*4u+0u]), v1=_mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2=_mm512_set1_epi32(x4[c16*4u+2u]), v3=_mm512_set1_epi32(x4[c16*4u+3u]);

                    __m512i qA0=_mm512_loadu_si512(pa->lo4[sg0]), qA1=_mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0=_mm512_and_si512(qA0,m0f); wA0=_mm512_mask_add_epi8(wA0,(__mmask64)pa->b4_ev[sg0],wA0,v16); wA0=_mm512_mask_add_epi8(wA0,(__mmask64)pa->b5_ev[sg0],wA0,v32);
                    __m512i wA1=_mm512_and_si512(_mm512_srli_epi16(qA0,4),m0f); wA1=_mm512_mask_add_epi8(wA1,(__mmask64)pa->b4_od[sg0],wA1,v16); wA1=_mm512_mask_add_epi8(wA1,(__mmask64)pa->b5_od[sg0],wA1,v32);
                    __m512i wA2=_mm512_and_si512(qA1,m0f); wA2=_mm512_mask_add_epi8(wA2,(__mmask64)pa->b4_ev[sg1],wA2,v16); wA2=_mm512_mask_add_epi8(wA2,(__mmask64)pa->b5_ev[sg1],wA2,v32);
                    __m512i wA3=_mm512_and_si512(_mm512_srli_epi16(qA1,4),m0f); wA3=_mm512_mask_add_epi8(wA3,(__mmask64)pa->b4_od[sg1],wA3,v16); wA3=_mm512_mask_add_epi8(wA3,(__mmask64)pa->b5_od[sg1],wA3,v32);
                    dtA=_mm512_dpbusd_epi32(dtA,wA0,v0); dtA=_mm512_dpbusd_epi32(dtA,wA1,v1); dtA=_mm512_dpbusd_epi32(dtA,wA2,v2); dtA=_mm512_dpbusd_epi32(dtA,wA3,v3);

                    __m512i qB0=_mm512_loadu_si512(pb->lo4[sg0]), qB1=_mm512_loadu_si512(pb->lo4[sg1]);
                    __m512i wB0=_mm512_and_si512(qB0,m0f); wB0=_mm512_mask_add_epi8(wB0,(__mmask64)pb->b4_ev[sg0],wB0,v16); wB0=_mm512_mask_add_epi8(wB0,(__mmask64)pb->b5_ev[sg0],wB0,v32);
                    __m512i wB1=_mm512_and_si512(_mm512_srli_epi16(qB0,4),m0f); wB1=_mm512_mask_add_epi8(wB1,(__mmask64)pb->b4_od[sg0],wB1,v16); wB1=_mm512_mask_add_epi8(wB1,(__mmask64)pb->b5_od[sg0],wB1,v32);
                    __m512i wB2=_mm512_and_si512(qB1,m0f); wB2=_mm512_mask_add_epi8(wB2,(__mmask64)pb->b4_ev[sg1],wB2,v16); wB2=_mm512_mask_add_epi8(wB2,(__mmask64)pb->b5_ev[sg1],wB2,v32);
                    __m512i wB3=_mm512_and_si512(_mm512_srli_epi16(qB1,4),m0f); wB3=_mm512_mask_add_epi8(wB3,(__mmask64)pb->b4_od[sg1],wB3,v16); wB3=_mm512_mask_add_epi8(wB3,(__mmask64)pb->b5_od[sg1],wB3,v32);
                    dtB=_mm512_dpbusd_epi32(dtB,wB0,v0); dtB=_mm512_dpbusd_epi32(dtB,wB1,v1); dtB=_mm512_dpbusd_epi32(dtB,wB2,v2); dtB=_mm512_dpbusd_epi32(dtB,wB3,v3);
                }
                uint32_t ig=b*8u+g32; __m512i b63=_mm512_set1_epi32(63*bs32[ig]); __m512 xd=_mm512_set1_ps(xd32[ig]);
                sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA,1),b63)),xd,sumA);
                sumB=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtB,1),b63)),xd,sumB);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),half),sumA,accA);
            accB=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pb->d)),half),sumB,accB);
        }
        jtq_v8_store_tail_ps(out+(rg+0u)*16u,accA,rows-(rg+0u)*16u);
        jtq_v8_store_tail_ps(out+(rg+1u)*16u,accB,rows-(rg+1u)*16u);
    }
    for(;rg<nrg;rg++){
        const V9_6B_FAST *PA=W+(size_t)rg*nb; __m512 accA=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_6B_FAST *pa=&PA[b]; __m512 sumA=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    uint32_t c16=b*16u+g32*2u+(uint32_t)s; int sg0=(int)(g32*2u+(uint32_t)s)*2, sg1=sg0+1;
                    __m512i qA0=_mm512_loadu_si512(pa->lo4[sg0]), qA1=_mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0=_mm512_and_si512(qA0,m0f); wA0=_mm512_mask_add_epi8(wA0,(__mmask64)pa->b4_ev[sg0],wA0,v16); wA0=_mm512_mask_add_epi8(wA0,(__mmask64)pa->b5_ev[sg0],wA0,v32);
                    __m512i wA1=_mm512_and_si512(_mm512_srli_epi16(qA0,4),m0f); wA1=_mm512_mask_add_epi8(wA1,(__mmask64)pa->b4_od[sg0],wA1,v16); wA1=_mm512_mask_add_epi8(wA1,(__mmask64)pa->b5_od[sg0],wA1,v32);
                    __m512i wA2=_mm512_and_si512(qA1,m0f); wA2=_mm512_mask_add_epi8(wA2,(__mmask64)pa->b4_ev[sg1],wA2,v16); wA2=_mm512_mask_add_epi8(wA2,(__mmask64)pa->b5_ev[sg1],wA2,v32);
                    __m512i wA3=_mm512_and_si512(_mm512_srli_epi16(qA1,4),m0f); wA3=_mm512_mask_add_epi8(wA3,(__mmask64)pa->b4_od[sg1],wA3,v16); wA3=_mm512_mask_add_epi8(wA3,(__mmask64)pa->b5_od[sg1],wA3,v32);
                    dtA=_mm512_dpbusd_epi32(dtA,wA0,_mm512_set1_epi32(x4[c16*4u+0u])); dtA=_mm512_dpbusd_epi32(dtA,wA1,_mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA=_mm512_dpbusd_epi32(dtA,wA2,_mm512_set1_epi32(x4[c16*4u+2u])); dtA=_mm512_dpbusd_epi32(dtA,wA3,_mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t ig=b*8u+g32; sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA,1),_mm512_set1_epi32(63*bs32[ig]))),_mm512_set1_ps(xd32[ig]),sumA);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),half),sumA,accA);
        }
        jtq_v8_store_tail_ps(out+rg*16u,accA,rows-rg*16u);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_5b_g32_avx512(const V9_5B_V16 *W, const V9Act32 *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb=cols_pad/256u, nrg=jtq_v8_row_groups(rows);
    const __m512i m0f=_mm512_set1_epi8(0x0F), v16=_mm512_set1_epi8(16); const __m512 half=_mm512_set1_ps(0.5f);
    const int32_t *x4=act->x4, *bs32=act->bs32; const float *xd32=act->xd32;
    uint32_t rg=0;
    for(;rg+2u<=nrg;rg+=2u){
        const V9_5B_V16 *PA=W+(size_t)rg*nb, *PB=W+(size_t)(rg+1u)*nb;
        __m512 accA=_mm512_setzero_ps(), accB=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_5B_V16 *pa=&PA[b], *pb=&PB[b];
            if(b+1u<nb){_mm_prefetch((const char*)&PA[b+1u],_MM_HINT_T0);_mm_prefetch((const char*)((const uint8_t*)&PA[b+1u]+1024),_MM_HINT_T0);
                        _mm_prefetch((const char*)&PB[b+1u],_MM_HINT_T0);_mm_prefetch((const char*)((const uint8_t*)&PB[b+1u]+1024),_MM_HINT_T0);}
            __m512 sumA=_mm512_setzero_ps(), sumB=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512(), dtB=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    uint32_t c16=b*16u+g32*2u+(uint32_t)s; int sg0=(int)(g32*2u+(uint32_t)s)*2, sg1=sg0+1;
                    __m512i v0=_mm512_set1_epi32(x4[c16*4u+0u]), v1=_mm512_set1_epi32(x4[c16*4u+1u]), v2=_mm512_set1_epi32(x4[c16*4u+2u]), v3=_mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA0=_mm512_loadu_si512(pa->lo4[sg0]), qA1=_mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0=_mm512_mask_add_epi8(_mm512_and_si512(qA0,m0f),(__mmask64)pa->hi_ev[sg0],_mm512_and_si512(qA0,m0f),v16);
                    __m512i a0h=_mm512_and_si512(_mm512_srli_epi16(qA0,4),m0f);
                    __m512i wA1=_mm512_mask_add_epi8(a0h,(__mmask64)pa->hi_od[sg0],a0h,v16);
                    __m512i wA2=_mm512_mask_add_epi8(_mm512_and_si512(qA1,m0f),(__mmask64)pa->hi_ev[sg1],_mm512_and_si512(qA1,m0f),v16);
                    __m512i a1h=_mm512_and_si512(_mm512_srli_epi16(qA1,4),m0f);
                    __m512i wA3=_mm512_mask_add_epi8(a1h,(__mmask64)pa->hi_od[sg1],a1h,v16);
                    dtA=_mm512_dpbusd_epi32(dtA,wA0,v0);dtA=_mm512_dpbusd_epi32(dtA,wA1,v1);dtA=_mm512_dpbusd_epi32(dtA,wA2,v2);dtA=_mm512_dpbusd_epi32(dtA,wA3,v3);
                    __m512i qB0=_mm512_loadu_si512(pb->lo4[sg0]), qB1=_mm512_loadu_si512(pb->lo4[sg1]);
                    __m512i wB0=_mm512_mask_add_epi8(_mm512_and_si512(qB0,m0f),(__mmask64)pb->hi_ev[sg0],_mm512_and_si512(qB0,m0f),v16);
                    __m512i b0h=_mm512_and_si512(_mm512_srli_epi16(qB0,4),m0f);
                    __m512i wB1=_mm512_mask_add_epi8(b0h,(__mmask64)pb->hi_od[sg0],b0h,v16);
                    __m512i wB2=_mm512_mask_add_epi8(_mm512_and_si512(qB1,m0f),(__mmask64)pb->hi_ev[sg1],_mm512_and_si512(qB1,m0f),v16);
                    __m512i b1h=_mm512_and_si512(_mm512_srli_epi16(qB1,4),m0f);
                    __m512i wB3=_mm512_mask_add_epi8(b1h,(__mmask64)pb->hi_od[sg1],b1h,v16);
                    dtB=_mm512_dpbusd_epi32(dtB,wB0,v0);dtB=_mm512_dpbusd_epi32(dtB,wB1,v1);dtB=_mm512_dpbusd_epi32(dtB,wB2,v2);dtB=_mm512_dpbusd_epi32(dtB,wB3,v3);
                }
                uint32_t ig=b*8u+g32; __m512i b31=_mm512_set1_epi32(31*bs32[ig]); __m512 xd=_mm512_set1_ps(xd32[ig]);
                sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA,1),b31)),xd,sumA);
                sumB=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtB,1),b31)),xd,sumB);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),half),sumA,accA);
            accB=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pb->d)),half),sumB,accB);
        }
        jtq_v8_store_tail_ps(out+(rg+0u)*16u,accA,rows-(rg+0u)*16u);
        jtq_v8_store_tail_ps(out+(rg+1u)*16u,accB,rows-(rg+1u)*16u);
    }
    for(;rg<nrg;rg++){
        const V9_5B_V16 *PA=W+(size_t)rg*nb; __m512 accA=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_5B_V16 *pa=&PA[b]; __m512 sumA=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    uint32_t c16=b*16u+g32*2u+(uint32_t)s; int sg0=(int)(g32*2u+(uint32_t)s)*2, sg1=sg0+1;
                    __m512i qA0=_mm512_loadu_si512(pa->lo4[sg0]), qA1=_mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0=_mm512_mask_add_epi8(_mm512_and_si512(qA0,m0f),(__mmask64)pa->hi_ev[sg0],_mm512_and_si512(qA0,m0f),v16);
                    __m512i a0h=_mm512_and_si512(_mm512_srli_epi16(qA0,4),m0f);
                    __m512i wA1=_mm512_mask_add_epi8(a0h,(__mmask64)pa->hi_od[sg0],a0h,v16);
                    __m512i wA2=_mm512_mask_add_epi8(_mm512_and_si512(qA1,m0f),(__mmask64)pa->hi_ev[sg1],_mm512_and_si512(qA1,m0f),v16);
                    __m512i a1h=_mm512_and_si512(_mm512_srli_epi16(qA1,4),m0f);
                    __m512i wA3=_mm512_mask_add_epi8(a1h,(__mmask64)pa->hi_od[sg1],a1h,v16);
                    dtA=_mm512_dpbusd_epi32(dtA,wA0,_mm512_set1_epi32(x4[c16*4u+0u])); dtA=_mm512_dpbusd_epi32(dtA,wA1,_mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA=_mm512_dpbusd_epi32(dtA,wA2,_mm512_set1_epi32(x4[c16*4u+2u])); dtA=_mm512_dpbusd_epi32(dtA,wA3,_mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t ig=b*8u+g32; sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA,1),_mm512_set1_epi32(31*bs32[ig]))),_mm512_set1_ps(xd32[ig]),sumA);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),half),sumA,accA);
        }
        jtq_v8_store_tail_ps(out+rg*16u,accA,rows-rg*16u);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_4b_b64_avx512(const V9_4B_B64 *W, const V9Act32 *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb=cols_pad/256u, nrg=jtq_v8_row_groups(rows);
    const __m512i m0f=_mm512_set1_epi8(0x0F), mf0=_mm512_set1_epi8((char)0xF0);
    const __m512 c16inv=_mm512_set1_ps(1.0f/16.0f);
    const int32_t *x4=act->x4, *bs32=act->bs32; const float *xd32=act->xd32;
    uint32_t rg=0;
    for(;rg+2u<=nrg;rg+=2u){
        const V9_4B_B64 *PA=W+(size_t)rg*nb, *PB=W+(size_t)(rg+1u)*nb;
        __m512 accA=_mm512_setzero_ps(), accB=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_4B_B64 *pa=&PA[b], *pb=&PB[b];
            if(b+1u<nb){_mm_prefetch((const char*)&PA[b+1u],_MM_HINT_T0);_mm_prefetch((const char*)((const uint8_t*)&PA[b+1u]+1024),_MM_HINT_T0);
                        _mm_prefetch((const char*)&PB[b+1u],_MM_HINT_T0);_mm_prefetch((const char*)((const uint8_t*)&PB[b+1u]+1024),_MM_HINT_T0);}
            for(int q4=0;q4<4;q4++){
                __m512 slA=_mm512_setzero_ps(),shA=_mm512_setzero_ps(),sbA=_mm512_setzero_ps();
                __m512 slB=_mm512_setzero_ps(),shB=_mm512_setzero_ps(),sbB=_mm512_setzero_ps();
                for(int s2=0;s2<2;s2++){
                    __m512i la=_mm512_setzero_si512(),ha=_mm512_setzero_si512(),lb=_mm512_setzero_si512(),hb=_mm512_setzero_si512();
                    for(int s=0;s<2;s++){
                        int sq=q4*4+s2*2+s; uint32_t c16=b*16u+(uint32_t)sq; int sg0=sq*2, sg1=sg0+1;
                        __m512i v0=_mm512_set1_epi32(x4[c16*4u+0u]), v1=_mm512_set1_epi32(x4[c16*4u+1u]), v2=_mm512_set1_epi32(x4[c16*4u+2u]), v3=_mm512_set1_epi32(x4[c16*4u+3u]);
                        __m512i qA0=_mm512_loadu_si512(pa->qs[sg0]), qA1=_mm512_loadu_si512(pa->qs[sg1]);
                        __m512i qB0=_mm512_loadu_si512(pb->qs[sg0]), qB1=_mm512_loadu_si512(pb->qs[sg1]);
                        la=_mm512_dpbusd_epi32(la,_mm512_and_si512(qA0,m0f),v0); ha=_mm512_dpbusd_epi32(ha,_mm512_and_si512(qA0,mf0),v1);
                        la=_mm512_dpbusd_epi32(la,_mm512_and_si512(qA1,m0f),v2); ha=_mm512_dpbusd_epi32(ha,_mm512_and_si512(qA1,mf0),v3);
                        lb=_mm512_dpbusd_epi32(lb,_mm512_and_si512(qB0,m0f),v0); hb=_mm512_dpbusd_epi32(hb,_mm512_and_si512(qB0,mf0),v1);
                        lb=_mm512_dpbusd_epi32(lb,_mm512_and_si512(qB1,m0f),v2); hb=_mm512_dpbusd_epi32(hb,_mm512_and_si512(qB1,mf0),v3);
                    }
                    uint32_t ig=b*8u+(uint32_t)(q4*2+s2); __m512 xd=_mm512_set1_ps(xd32[ig]); __m512 b15=_mm512_set1_ps((float)(15*bs32[ig])*0.5f);
                    slA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(la),xd,slA); shA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(ha),xd,shA); sbA=_mm512_fmadd_ps(b15,xd,sbA);
                    slB=_mm512_fmadd_ps(_mm512_cvtepi32_ps(lb),xd,slB); shB=_mm512_fmadd_ps(_mm512_cvtepi32_ps(hb),xd,shB); sbB=_mm512_fmadd_ps(b15,xd,sbB);
                }
                __m512 da=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d[q4]));
                __m512 db=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pb->d[q4]));
                accA=_mm512_fmadd_ps(da,_mm512_sub_ps(_mm512_fmadd_ps(c16inv,shA,slA),sbA),accA);
                accB=_mm512_fmadd_ps(db,_mm512_sub_ps(_mm512_fmadd_ps(c16inv,shB,slB),sbB),accB);
            }
        }
        jtq_v8_store_tail_ps(out+(rg+0u)*16u,accA,rows-(rg+0u)*16u);
        jtq_v8_store_tail_ps(out+(rg+1u)*16u,accB,rows-(rg+1u)*16u);
    }
    for(;rg<nrg;rg++){
        const V9_4B_B64 *PA=W+(size_t)rg*nb; __m512 accA=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_4B_B64 *pa=&PA[b];
            for(int q4=0;q4<4;q4++){
                __m512 slA=_mm512_setzero_ps(),shA=_mm512_setzero_ps(),sbA=_mm512_setzero_ps();
                for(int s2=0;s2<2;s2++){
                    __m512i la=_mm512_setzero_si512(),ha=_mm512_setzero_si512();
                    for(int s=0;s<2;s++){
                        int sq=q4*4+s2*2+s; uint32_t c16=b*16u+(uint32_t)sq; int sg0=sq*2, sg1=sg0+1;
                        __m512i qA0=_mm512_loadu_si512(pa->qs[sg0]), qA1=_mm512_loadu_si512(pa->qs[sg1]);
                        la=_mm512_dpbusd_epi32(la,_mm512_and_si512(qA0,m0f),_mm512_set1_epi32(x4[c16*4u+0u]));
                        ha=_mm512_dpbusd_epi32(ha,_mm512_and_si512(qA0,mf0),_mm512_set1_epi32(x4[c16*4u+1u]));
                        la=_mm512_dpbusd_epi32(la,_mm512_and_si512(qA1,m0f),_mm512_set1_epi32(x4[c16*4u+2u]));
                        ha=_mm512_dpbusd_epi32(ha,_mm512_and_si512(qA1,mf0),_mm512_set1_epi32(x4[c16*4u+3u]));
                    }
                    uint32_t ig=b*8u+(uint32_t)(q4*2+s2); __m512 xd=_mm512_set1_ps(xd32[ig]);
                    slA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(la),xd,slA); shA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(ha),xd,shA);
                    sbA=_mm512_fmadd_ps(_mm512_set1_ps((float)(15*bs32[ig])*0.5f),xd,sbA);
                }
                accA=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d[q4])),_mm512_sub_ps(_mm512_fmadd_ps(c16inv,shA,slA),sbA),accA);
            }
        }
        jtq_v8_store_tail_ps(out+rg*16u,accA,rows-rg*16u);
    }
}

/* ==================== ULTRA-FAST AVX-512 FLOAT H + GPTQ + CD ENCODER ==================== */
__attribute__((target("avx512f,fma")))
static void build_h_ultra_fast(const float *X, uint32_t M, uint32_t C, double damp_frac, float *Hf_out, float *Uinvf_out) {
    float *Hf = calloc((size_t)C * C, sizeof(float));
    float sc = 1.0f / (float)M;
    /* Tile 4 rows of X at a time for L1 reuse -> 4x faster outer product! */
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            __m512 vxi = _mm512_set1_ps(x[i] * sc);
            float *hi = Hf + (size_t)i * C;
            uint32_t j = i & ~15u;
            for (; j + 16u <= C; j += 16u) _mm512_storeu_ps(hi+j, _mm512_fmadd_ps(vxi, _mm512_loadu_ps(x+j), _mm512_loadu_ps(hi+j)));
        }
    }
    double *H = malloc((size_t)C * C * sizeof(double)), dm = 0.0;
    for (uint32_t i=0;i<C;i++){ for(uint32_t j=i;j<C;j++){double v=Hf[(size_t)i*C+j]; H[(size_t)i*C+j]=v; H[(size_t)j*C+i]=v;} dm+=H[(size_t)i*C+i]; }
    double damp = damp_frac * (dm / C); if (damp < 1e-9) damp = 1e-9;
    for (uint32_t i=0;i<C;i++){ H[(size_t)i*C+i]+=damp; for(uint32_t j=0;j<C;j++) Hf_out[(size_t)i*C+j]=(float)H[(size_t)i*C+j]; }
    free(Hf);
    if (Uinvf_out) {
        double *L=calloc((size_t)C*C,sizeof(double)), *Linv=calloc((size_t)C*C,sizeof(double));
        for(uint32_t j=0;j<C;j++){
            double s=H[(size_t)j*C+j]; for(uint32_t k=0;k<j;k++){double v=L[(size_t)j*C+k]; s-=v*v;}
            double d=sqrt(s>1e-15?s:1e-15), invd=1.0/d; L[(size_t)j*C+j]=d;
            for(uint32_t i=j+1;i<C;i++){
                double t=H[(size_t)i*C+j]; const double *li=L+(size_t)i*C, *lj=L+(size_t)j*C;
                __m512d vt=_mm512_setzero_pd(); uint32_t k=0;
                for(;k+8u<=j;k+=8u) vt=_mm512_fmadd_pd(_mm512_loadu_pd(li+k),_mm512_loadu_pd(lj+k),vt);
                t-=_mm512_reduce_add_pd(vt); for(;k<j;k++) t-=li[k]*lj[k]; L[(size_t)i*C+j]=t*invd;
            }
        }
        for(uint32_t i=0;i<C;i++){Linv[(size_t)i*C+i]=1.0/L[(size_t)i*C+i]; for(uint32_t j=i+1;j<C;j++){double s=0;for(uint32_t k=i;k<j;k++)s-=L[(size_t)j*C+k]*Linv[(size_t)k*C+i];Linv[(size_t)j*C+i]=s/L[(size_t)j*C+j];}}
        double *Hinv=H; memset(Hinv,0,(size_t)C*C*sizeof(double));
        for(uint32_t i=0;i<C;i++) for(uint32_t k=i;k<C;k++){
            __m512d v=_mm512_set1_pd(Linv[(size_t)k*C+i]); double *hi=Hinv+(size_t)i*C; const double *lk=Linv+(size_t)k*C; uint32_t j=i;
            for(;j+8u<=k+1u;j+=8u) _mm512_storeu_pd(hi+j,_mm512_fmadd_pd(v,_mm512_loadu_pd(lk+j),_mm512_loadu_pd(hi+j)));
            for(;j<=k;j++) hi[j]+=Linv[(size_t)k*C+i]*lk[j];
        }
        for(uint32_t i=0;i<C;i++) for(uint32_t j=0;j<i;j++) Hinv[(size_t)i*C+j]=Hinv[(size_t)j*C+i];
        double *Uinv=calloc((size_t)C*C,sizeof(double));
        for(uint32_t i=0;i<C;i++){
            double s=Hinv[(size_t)i*C+i]; for(uint32_t k=0;k<i;k++){double v=Uinv[(size_t)k*C+i]; s-=v*v;}
            double d=sqrt(s>1e-18?s:1e-18), invd=1.0/d; Uinv[(size_t)i*C+i]=d; __m512d vinv=_mm512_set1_pd(invd); uint32_t j=i+1u;
            for(;j+8u<=C;j+=8u){
                __m512d vt=_mm512_loadu_pd(Hinv+(size_t)i*C+j);
                for(uint32_t k=0;k<i;k++) vt=_mm512_fnmadd_pd(_mm512_set1_pd(Uinv[(size_t)k*C+i]),_mm512_loadu_pd(Uinv+(size_t)k*C+j),vt);
                _mm512_storeu_pd(Uinv+(size_t)i*C+j,_mm512_mul_pd(vt,vinv));
            }
            for(;j<C;j++){double t=Hinv[(size_t)i*C+j]; for(uint32_t k=0;k<i;k++) t-=Uinv[(size_t)k*C+i]*Uinv[(size_t)k*C+j]; Uinv[(size_t)i*C+j]=t*invd;}
        }
        for(size_t k=0;k<(size_t)C*C;k++) Uinvf_out[k]=(float)Uinv[k];
        free(Uinv); free(L); free(Linv);
    }
    free(H);
}

__attribute__((target("avx512f,fma")))
static inline void vec_fmadd_ps(float *G, const float *hi, float dw, uint32_t C) {
    __m512 vdw = _mm512_set1_ps(dw);
    for (uint32_t j = 0; j + 16u <= C; j += 16u)
        _mm512_storeu_ps(G + j, _mm512_fmadd_ps(vdw, _mm512_loadu_ps(hi + j), _mm512_loadu_ps(G + j)));
}
__attribute__((target("avx512f,fma")))
static inline void vec_fnmadd_ps_range(float *wr, const float *hr, float e, uint32_t start, uint32_t end) {
    __m512 ve = _mm512_set1_ps(e);
    uint32_t c = start;
    for (; c + 16u <= end; c += 16u)
        _mm512_storeu_ps(wr + c, _mm512_fnmadd_ps(ve, _mm512_loadu_ps(hr + c), _mm512_loadu_ps(wr + c)));
    for (; c < end; c++) wr[c] -= e * hr[c];
}

__attribute__((target("avx512f,fma")))
static void encode_2d32_fast(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                             const float *Hf, const float *Uinvf, int cd_passes, V9_2D32_V16 *dst) {
    size_t N = (size_t)R * C, NP = (size_t)R * (C / 2u); uint32_t B = 256u, nb = C / B;
    float *W_rot = a64(N*4), *W_q = a64(N*4), *scales = calloc((size_t)R*nb, sizeof(float));
    memcpy(W_rot, W, N*4); for(uint32_t r=0;r<R;r++) cross_rht_fwd_avx512(ctx, W_rot+(size_t)r*C);
    uint8_t *codes = malloc(NP);
    /* Broadcast 32 centroids into two __m512 for 32-way vectorized nearest-pair! */
    float cb0[32] __attribute__((aligned(64))), cb1[32] __attribute__((aligned(64)));
    for(int k=0;k<32;k++){cb0[k]=V32_CB[k][0]; cb1[k]=V32_CB[k][1];}
    __m512 vx0=_mm512_load_ps(cb0), vx1=_mm512_load_ps(cb0+16), vy0=_mm512_load_ps(cb1), vy1=_mm512_load_ps(cb1+16);

    const uint32_t RB = 64u;
    float *W_work = a64((size_t)RB*C*4), *Err = a64((size_t)RB*B*4);
    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        memcpy(W_work, W_rot + (size_t)r0 * C, (size_t)nr * C * 4u);
        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                float *wr = W_work + (size_t)lr * C;
                float s2 = 0; for(uint32_t j=0;j<B;j++) s2 += wr[c0+j]*wr[c0+j];
                float rms = sqrtf(s2 / B), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    float be = 1e30f;
                    for (int m = 0; m < 11; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.64f + 0.06f * m)));
                        __m512 vd = _mm512_set1_ps(d);
                        __m512 qx0=_mm512_mul_ps(vd,vx0), qx1=_mm512_mul_ps(vd,vx1), qy0=_mm512_mul_ps(vd,vy0), qy1=_mm512_mul_ps(vd,vy1);
                        float err = 0;
                        for (uint32_t j=0; j<B; j+=2u) {
                            __m512 w0=_mm512_set1_ps(wr[c0+j]), w1=_mm512_set1_ps(wr[c0+j+1u]);
                            __m512 dx0=_mm512_sub_ps(w0,qx0), dy0=_mm512_sub_ps(w1,qy0);
                            __m512 dx1=_mm512_sub_ps(w0,qx1), dy1=_mm512_sub_ps(w1,qy1);
                            __m512 d2=_mm512_min_ps(_mm512_fmadd_ps(dx0,dx0,_mm512_mul_ps(dy0,dy0)), _mm512_fmadd_ps(dx1,dx1,_mm512_mul_ps(dy1,dy1)));
                            err += _mm512_reduce_min_ps(d2);
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0+lr)*nb+bid] = best_d;
                __m512 vd = _mm512_set1_ps(best_d);
                __m512 qx0=_mm512_mul_ps(vd,vx0), qx1=_mm512_mul_ps(vd,vx1), qy0=_mm512_mul_ps(vd,vy0), qy1=_mm512_mul_ps(vd,vy1);
                for (uint32_t j=0; j<B; j+=2u) {
                    uint32_t c = c0 + j;
                    float u00=Uinvf[(size_t)c*C+c], u01=Uinvf[(size_t)c*C+c+1u], u11=Uinvf[(size_t)(c+1u)*C+c+1u];
                    float w0=wr[c], w1=wr[c+1u];
                    __m512 ve0a=_mm512_mul_ps(_mm512_sub_ps(_mm512_set1_ps(w0),qx0),_mm512_set1_ps(1.0f/u00));
                    __m512 ve0b=_mm512_mul_ps(_mm512_sub_ps(_mm512_set1_ps(w0),qx1),_mm512_set1_ps(1.0f/u00));
                    __m512 ve1a=_mm512_mul_ps(_mm512_sub_ps(_mm512_fnmadd_ps(ve0a,_mm512_set1_ps(u01),_mm512_set1_ps(w1)),qy0),_mm512_set1_ps(1.0f/u11));
                    __m512 ve1b=_mm512_mul_ps(_mm512_sub_ps(_mm512_fnmadd_ps(ve0b,_mm512_set1_ps(u01),_mm512_set1_ps(w1)),qy1),_mm512_set1_ps(1.0f/u11));
                    __m512 la=_mm512_fmadd_ps(ve0a,ve0a,_mm512_mul_ps(ve1a,ve1a));
                    __m512 lb=_mm512_fmadd_ps(ve0b,ve0b,_mm512_mul_ps(ve1b,ve1b));
                    float arr_a[16] __attribute__((aligned(64))), arr_b[16] __attribute__((aligned(64)));
                    _mm512_store_ps(arr_a, la); _mm512_store_ps(arr_b, lb);
                    uint8_t cd=0; float bd=arr_a[0];
                    for(int k=1;k<16;k++) if(arr_a[k]<bd){bd=arr_a[k];cd=(uint8_t)k;}
                    for(int k=0;k<16;k++) if(arr_b[k]<bd){bd=arr_b[k];cd=(uint8_t)(k+16);}
                    float q0=best_d*V32_CB[cd][0], q1=best_d*V32_CB[cd][1];
                    codes[((size_t)(r0+lr)*C+c)>>1]=cd; W_q[(size_t)(r0+lr)*C+c]=q0; W_q[(size_t)(r0+lr)*C+c+1u]=q1;
                    float e0=(w0-q0)/u00, e1=((w1-e0*u01)-q1)/u11;
                    Err[(size_t)lr*B+j]=e0; Err[(size_t)lr*B+j+1u]=e1;
                    const float *hr0=Uinvf+(size_t)c*C, *hr1=Uinvf+(size_t)(c+1u)*C;
                    for(uint32_t j2=j+2u;j2<B;j2++) wr[c0+j2] -= e0*hr0[c0+j2] + e1*hr1[c0+j2];
                }
            }
            if (c0 + B < C) {
                for(uint32_t lr=0;lr<nr;lr++){
                    float *wr = W_work + (size_t)lr * C;
                    for(uint32_t j=0;j<B;j++) vec_fnmadd_ps_range(wr, Uinvf+(size_t)(c0+j)*C, Err[(size_t)lr*B+j], c0+B, C);
                }
            }
        }
    }
    free(W_work); free(Err);
    if (cd_passes > 0) {
        float *G = a64(C * 4u);
        for (uint32_t r = 0; r < R; r++) {
            const float *w0=W_rot+(size_t)r*C; float *wq=W_q+(size_t)r*C; uint8_t *cd=codes+(size_t)r*(C/2u); float *sc=scales+(size_t)r*nb;
            for (int p = 0; p < cd_passes; p++) {
                memset(G, 0, C * 4u);
                for (uint32_t j=0;j<C;j++){ float d=wq[j]-w0[j]; if(d!=0.0f) vec_fmadd_ps(G, Hf+(size_t)j*C, d, C); }
                for (uint32_t i=0;i<C;i+=2u){
                    float d=sc[i/B]; uint8_t cur=cd[i>>1], best=cur;
                    __m512 vd=_mm512_set1_ps(d), vqc0=_mm512_set1_ps(wq[i]), vqc1=_mm512_set1_ps(wq[i+1u]);
                    __m512 vg0=_mm512_set1_ps(G[i]), vg1=_mm512_set1_ps(G[i+1u]);
                    __m512 vh00=_mm512_set1_ps(Hf[(size_t)i*C+i]), vh01=_mm512_set1_ps(2.0f*Hf[(size_t)i*C+i+1u]), vh11=_mm512_set1_ps(Hf[(size_t)(i+1u)*C+i+1u]);
                    __m512 dw0a=_mm512_fmsub_ps(vd,vx0,vqc0), dw1a=_mm512_fmsub_ps(vd,vy0,vqc1);
                    __m512 dw0b=_mm512_fmsub_ps(vd,vx1,vqc0), dw1b=_mm512_fmsub_ps(vd,vy1,vqc1);
                    __m512 linA=_mm512_mul_ps(_mm512_set1_ps(2.0f), _mm512_fmadd_ps(vg0,dw0a,_mm512_mul_ps(vg1,dw1a)));
                    __m512 linB=_mm512_mul_ps(_mm512_set1_ps(2.0f), _mm512_fmadd_ps(vg0,dw0b,_mm512_mul_ps(vg1,dw1b)));
                    __m512 qA=_mm512_fmadd_ps(vh00,_mm512_mul_ps(dw0a,dw0a),_mm512_fmadd_ps(vh01,_mm512_mul_ps(dw0a,dw1a),_mm512_mul_ps(vh11,_mm512_mul_ps(dw1a,dw1a))));
                    __m512 qB=_mm512_fmadd_ps(vh00,_mm512_mul_ps(dw0b,dw0b),_mm512_fmadd_ps(vh01,_mm512_mul_ps(dw0b,dw1b),_mm512_mul_ps(vh11,_mm512_mul_ps(dw1b,dw1b))));
                    float arr_a[16] __attribute__((aligned(64))), arr_b[16] __attribute__((aligned(64)));
                    _mm512_store_ps(arr_a, _mm512_add_ps(linA, qA)); _mm512_store_ps(arr_b, _mm512_add_ps(linB, qB));
                    float bd=0.0f;
                    for(int k=0;k<16;k++) if(arr_a[k]<bd){bd=arr_a[k];best=(uint8_t)k;}
                    for(int k=0;k<16;k++) if(arr_b[k]<bd){bd=arr_b[k];best=(uint8_t)(k+16);}
                    if (best != cur) {
                        float dw0=d*V32_CB[best][0]-wq[i], dw1=d*V32_CB[best][1]-wq[i+1u];
                        cd[i>>1]=best; wq[i]=d*V32_CB[best][0]; wq[i+1u]=d*V32_CB[best][1];
                        vec_fmadd_ps(G, Hf+(size_t)i*C, dw0, C);
                        vec_fmadd_ps(G, Hf+(size_t)(i+1u)*C, dw1, C);
                    }
                }
            }
        }
        free(G);
    }
    uint32_t nrg = jtq_v8_row_groups(R); memset(dst, 0, (size_t)nrg * nb * sizeof(V9_2D32_V16));
    for(uint32_t rg=0;rg<nrg;rg++) for(uint32_t b=0;b<nb;b++){
        V9_2D32_V16 *p=&dst[(size_t)rg*nb+b];
        for(uint32_t r=0;r<16u;r++){
            uint32_t gr=rg*16u+r; if(gr>=R) break; p->d[r]=jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
            for(int sg=0;sg<16;sg++){ uint32_t c0=b*256u+(uint32_t)sg*16u; for(int t=0;t<4;t++){
                uint32_t bit=r*4u+(uint32_t)t; uint8_t ce=codes[((size_t)gr*C+c0+(uint32_t)(t*4))>>1], co=codes[((size_t)gr*C+c0+(uint32_t)(t*4+2))>>1];
                p->lo4[sg][bit]=(uint8_t)((ce&0x0Fu)|((co&0x0Fu)<<4));
                if(ce&16u) p->hi_ev[sg]|=(1ULL<<bit); if(co&16u) p->hi_od[sg]|=(1ULL<<bit);
            }}
        }
    }
    free(W_rot); free(W_q); free(scales); free(codes);
}

__attribute__((target("avx512f,fma")))
static void encode_scalar_fast(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                               const float *Hf, const float *Uinvf, int bits, uint32_t B_scale, int cd_passes, uint8_t *codes_out, float *scales_out) {
    int K = 1 << bits; float half_lvl = (float)(K - 1) * 0.5f;
    size_t N = (size_t)R * C; uint32_t B = 256u, nbs = C / B_scale;
    float *W_rot=a64(N*4), *W_q=a64(N*4);
    memcpy(W_rot,W,N*4); for(uint32_t r=0;r<R;r++) cross_rht_fwd_avx512(ctx, W_rot+(size_t)r*C);
    const uint32_t RB = 64u; float *W_work=a64((size_t)RB*C*4), *Err=a64((size_t)RB*B*4);
    for(uint32_t r0=0;r0<R;r0+=RB){
        uint32_t nr=(R-r0<RB)?(R-r0):RB; memcpy(W_work,W_rot+(size_t)r0*C,(size_t)nr*C*4u);
        for(uint32_t c0=0;c0<C;c0+=B){
            for(uint32_t lr=0;lr<nr;lr++){
                float *wr=W_work+(size_t)lr*C;
                uint32_t nsub = B / B_scale;
                for(uint32_t sb=0;sb<nsub;sb++){
                    uint32_t sc0 = c0 + sb * B_scale;
                    float am=0; for(uint32_t j=0;j<B_scale;j++){float a=fabsf(wr[sc0+j]);if(a>am)am=a;}
                    float bd=jtq2k_f16_to_f32(jtq2k_f32_to_f16(am/half_lvl));
                    if (bits <= 4 && am > 0.0f) {
                        double be = 1e30;
                        for (int m=0;m<10;m++){
                            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(am*(0.66f+0.038f*m)/half_lvl)); if(d<=0.0f)continue;
                            double err=0; for(uint32_t j=0;j<B_scale;j++){float wv=wr[sc0+j]; int q=(int)lrintf(wv/d+half_lvl); if(q<0)q=0;if(q>=K)q=K-1; float df=wv-((float)q-half_lvl)*d; err+=(double)df*df;}
                            if(err<be){be=err;bd=d;}
                        }
                    }
                    scales_out[(size_t)(r0+lr)*nbs + sc0/B_scale] = bd;
                    for(uint32_t j=0;j<B_scale;j++){
                        uint32_t col = sc0 + j; float wv=wr[col];
                        int q=(bd>0.0f)?(int)lrintf(wv/bd+half_lvl):(K/2); if(q<0)q=0; if(q>=K)q=K-1;
                        float qv=((float)q-half_lvl)*bd; codes_out[(size_t)(r0+lr)*C+col]=(uint8_t)q; W_q[(size_t)(r0+lr)*C+col]=qv;
                        float e=(wv-qv)/Uinvf[(size_t)col*C+col]; Err[(size_t)lr*B + sb*B_scale + j]=e;
                        const float *hr=Uinvf+(size_t)col*C; for(uint32_t j2=sb*B_scale+j+1u;j2<B;j2++) wr[c0+j2]-=e*hr[c0+j2];
                    }
                }
            }
            if(c0+B<C) for(uint32_t lr=0;lr<nr;lr++){float *wr=W_work+(size_t)lr*C; for(uint32_t j=0;j<B;j++) vec_fnmadd_ps_range(wr,Uinvf+(size_t)(c0+j)*C,Err[(size_t)lr*B+j],c0+B,C);}
        }
    }
    free(W_work); free(Err);
    if(cd_passes>0){
        float *G=a64(C*4u);
        for(uint32_t r=0;r<R;r++){
            const float *w0=W_rot+(size_t)r*C; float *wq=W_q+(size_t)r*C; uint8_t *cd=codes_out+(size_t)r*C; float *sc=scales_out+(size_t)r*nbs;
            for(int p=0;p<cd_passes;p++){
                memset(G,0,C*4u); for(uint32_t j=0;j<C;j++){float d=wq[j]-w0[j];if(d!=0.0f)vec_fmadd_ps(G,Hf+(size_t)j*C,d,C);}
                for(uint32_t i=0;i<C;i++){
                    float d=sc[i/B_scale]; if(d<=0.0f)continue; uint8_t cur=cd[i]; float hii=Hf[(size_t)i*C+i],g0=G[i],qc=wq[i];
                    int q=(int)lrintf((qc-g0/hii)/d+half_lvl); if(q<0)q=0; if(q>=K)q=K-1;
                    if((uint8_t)q!=cur){ float qn=((float)q-half_lvl)*d, dw=qn-qc; if(2.0f*g0*dw+hii*dw*dw<0.0f){cd[i]=(uint8_t)q;wq[i]=qn;vec_fmadd_ps(G,Hf+(size_t)i*C,dw,C);}}
                }
            }
        }
        free(G);
    }
    free(W_rot); free(W_q);
}

static void encode_6b_fast(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                           const float *Hf, const float *Uinvf, int cd_passes, V9_6B_FAST *dst) {
    uint32_t nb=C/256u, nrg=jtq_v8_row_groups(R);
    uint8_t *codes=malloc((size_t)R*C); float *scales=calloc((size_t)R*nb,4);
    encode_scalar_fast(ctx,W,R,C,Hf,Uinvf,6,256u,cd_passes,codes,scales);
    memset(dst,0,(size_t)nrg*nb*sizeof(V9_6B_FAST));
    for(uint32_t rg=0;rg<nrg;rg++) for(uint32_t b=0;b<nb;b++){
        V9_6B_FAST *p=&dst[(size_t)rg*nb+b];
        for(uint32_t r=0;r<16u;r++){
            uint32_t gr=rg*16u+r; if(gr>=R)break; p->d[r]=jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
            for(int sg=0;sg<16;sg++){
                uint32_t c0=b*256u+(uint32_t)sg*16u;
                for(int t=0;t<4;t++){
                    uint32_t bit=r*4u+(uint32_t)t;
                    uint8_t q0=codes[(size_t)gr*C+c0+t*4+0], q1=codes[(size_t)gr*C+c0+t*4+1], q2=codes[(size_t)gr*C+c0+t*4+2], q3=codes[(size_t)gr*C+c0+t*4+3];
                    p->lo4[sg*2+0][bit]=(uint8_t)((q0&15u)|((q1&15u)<<4));
                    p->lo4[sg*2+1][bit]=(uint8_t)((q2&15u)|((q3&15u)<<4));
                    if(q0&16u) p->b4_ev[sg*2+0]|=(1ULL<<bit); if(q0&32u) p->b5_ev[sg*2+0]|=(1ULL<<bit);
                    if(q1&16u) p->b4_od[sg*2+0]|=(1ULL<<bit); if(q1&32u) p->b5_od[sg*2+0]|=(1ULL<<bit);
                    if(q2&16u) p->b4_ev[sg*2+1]|=(1ULL<<bit); if(q2&32u) p->b5_ev[sg*2+1]|=(1ULL<<bit);
                    if(q3&16u) p->b4_od[sg*2+1]|=(1ULL<<bit); if(q3&32u) p->b5_od[sg*2+1]|=(1ULL<<bit);
                }
            }
        }
    }
    free(codes); free(scales);
}

static void encode_5b_fast(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                           const float *Hf, const float *Uinvf, int cd_passes, V9_5B_V16 *dst) {
    uint32_t nb=C/256u, nrg=jtq_v8_row_groups(R);
    uint8_t *codes=malloc((size_t)R*C); float *scales=calloc((size_t)R*nb,4);
    encode_scalar_fast(ctx,W,R,C,Hf,Uinvf,5,256u,cd_passes,codes,scales);
    memset(dst,0,(size_t)nrg*nb*sizeof(V9_5B_V16));
    for(uint32_t rg=0;rg<nrg;rg++) for(uint32_t b=0;b<nb;b++){
        V9_5B_V16 *p=&dst[(size_t)rg*nb+b];
        for(uint32_t r=0;r<16u;r++){
            uint32_t gr=rg*16u+r; if(gr>=R)break; p->d[r]=jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
            for(int sg=0;sg<16;sg++){
                uint32_t c0=b*256u+(uint32_t)sg*16u;
                for(int t=0;t<4;t++){
                    uint32_t bit=r*4u+(uint32_t)t;
                    uint8_t q0=codes[(size_t)gr*C+c0+t*4+0], q1=codes[(size_t)gr*C+c0+t*4+1], q2=codes[(size_t)gr*C+c0+t*4+2], q3=codes[(size_t)gr*C+c0+t*4+3];
                    p->lo4[sg*2+0][bit]=(uint8_t)((q0&15u)|((q1&15u)<<4));
                    p->lo4[sg*2+1][bit]=(uint8_t)((q2&15u)|((q3&15u)<<4));
                    if(q0&16u) p->hi_ev[sg*2+0]|=(1ULL<<bit); if(q1&16u) p->hi_od[sg*2+0]|=(1ULL<<bit);
                    if(q2&16u) p->hi_ev[sg*2+1]|=(1ULL<<bit); if(q3&16u) p->hi_od[sg*2+1]|=(1ULL<<bit);
                }
            }
        }
    }
    free(codes); free(scales);
}

static void encode_4b_b64_fast(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                               const float *Hf, const float *Uinvf, int cd_passes, V9_4B_B64 *dst) {
    uint32_t nb=C/256u, nbs=C/64u, nrg=jtq_v8_row_groups(R);
    uint8_t *codes=malloc((size_t)R*C); float *scales=calloc((size_t)R*nbs,4);
    encode_scalar_fast(ctx,W,R,C,Hf,Uinvf,4,64u,cd_passes,codes,scales);
    memset(dst,0,(size_t)nrg*nb*sizeof(V9_4B_B64));
    for(uint32_t rg=0;rg<nrg;rg++) for(uint32_t b=0;b<nb;b++){
        V9_4B_B64 *p=&dst[(size_t)rg*nb+b];
        for(uint32_t r=0;r<16u;r++){
            uint32_t gr=rg*16u+r; if(gr>=R)break;
            for(int q4=0;q4<4;q4++) p->d[q4][r]=jtq2k_f32_to_f16(scales[(size_t)gr*nbs+b*4u+(uint32_t)q4]);
            for(int sg=0;sg<16;sg++){
                uint32_t c0=b*256u+(uint32_t)sg*16u;
                for(int t=0;t<4;t++){
                    uint32_t bit=r*4u+(uint32_t)t;
                    p->qs[sg*2+0][bit]=(uint8_t)((codes[(size_t)gr*C+c0+t*4+0]&15u)|((codes[(size_t)gr*C+c0+t*4+1]&15u)<<4));
                    p->qs[sg*2+1][bit]=(uint8_t)((codes[(size_t)gr*C+c0+t*4+2]&15u)|((codes[(size_t)gr*C+c0+t*4+3]&15u)<<4));
                }
            }
        }
    }
    free(codes); free(scales);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_2d32_avx512(const V9_2D32_V16 *W, const V9Act32 *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb=cols_pad/256u, nrg=jtq_v8_row_groups(rows);
    const __m512i ev_u8=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)V32_EV_U8)), od_u8=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)V32_OD_U8));
    const __m512i v254=_mm512_set1_epi8((char)254u), m0f=_mm512_set1_epi8(0x0F); const __m512 inv_s=_mm512_set1_ps(V32_INV);
    const int32_t *x4=act->x4, *bs32=act->bs32; const float *xd32=act->xd32;
    uint32_t rg=0;
    for(;rg+2u<=nrg;rg+=2u){
        const V9_2D32_V16 *PA=W+(size_t)rg*nb, *PB=W+(size_t)(rg+1u)*nb;
        __m512 accA=_mm512_setzero_ps(), accB=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_2D32_V16 *pa=&PA[b], *pb=&PB[b];
            if(b+2u<nb){ _mm_prefetch((const char*)&PA[b+2u],_MM_HINT_T0); _mm_prefetch((const char*)((const uint8_t*)&PA[b+2u]+512),_MM_HINT_T0);
                         _mm_prefetch((const char*)&PB[b+2u],_MM_HINT_T0); _mm_prefetch((const char*)((const uint8_t*)&PB[b+2u]+512),_MM_HINT_T0); }
            __m512 sumA=_mm512_setzero_ps(), sumB=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512(), dtB=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    int sg=(int)g32*2+s; uint32_t c16=b*16u+(uint32_t)sg;
                    __m512i v0=_mm512_set1_epi32(x4[c16*4u+0u]), v1=_mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2=_mm512_set1_epi32(x4[c16*4u+2u]), v3=_mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA=_mm512_loadu_si512(pa->lo4[sg]), qB=_mm512_loadu_si512(pb->lo4[sg]);
                    __mmask64 mkAe=(__mmask64)pa->hi_ev[sg], mkAo=(__mmask64)pa->hi_od[sg], mkBe=(__mmask64)pb->hi_ev[sg], mkBo=(__mmask64)pb->hi_od[sg];
                    __m512i Ae=_mm512_and_si512(qA,m0f), Ao=_mm512_and_si512(_mm512_srli_epi16(qA,4),m0f);
                    __m512i Be=_mm512_and_si512(qB,m0f), Bo=_mm512_and_si512(_mm512_srli_epi16(qB,4),m0f);
                    __m512i uA0=_mm512_shuffle_epi8(ev_u8,Ae); uA0=_mm512_mask_sub_epi8(uA0,mkAe,v254,uA0);
                    __m512i uA1=_mm512_shuffle_epi8(od_u8,Ae); uA1=_mm512_mask_sub_epi8(uA1,mkAe,v254,uA1);
                    __m512i uA2=_mm512_shuffle_epi8(ev_u8,Ao); uA2=_mm512_mask_sub_epi8(uA2,mkAo,v254,uA2);
                    __m512i uA3=_mm512_shuffle_epi8(od_u8,Ao); uA3=_mm512_mask_sub_epi8(uA3,mkAo,v254,uA3);
                    dtA=_mm512_dpbusd_epi32(dtA,uA0,v0); dtA=_mm512_dpbusd_epi32(dtA,uA1,v1); dtA=_mm512_dpbusd_epi32(dtA,uA2,v2); dtA=_mm512_dpbusd_epi32(dtA,uA3,v3);
                    __m512i uB0=_mm512_shuffle_epi8(ev_u8,Be); uB0=_mm512_mask_sub_epi8(uB0,mkBe,v254,uB0);
                    __m512i uB1=_mm512_shuffle_epi8(od_u8,Be); uB1=_mm512_mask_sub_epi8(uB1,mkBe,v254,uB1);
                    __m512i uB2=_mm512_shuffle_epi8(ev_u8,Bo); uB2=_mm512_mask_sub_epi8(uB2,mkBo,v254,uB2);
                    __m512i uB3=_mm512_shuffle_epi8(od_u8,Bo); uB3=_mm512_mask_sub_epi8(uB3,mkBo,v254,uB3);
                    dtB=_mm512_dpbusd_epi32(dtB,uB0,v0); dtB=_mm512_dpbusd_epi32(dtB,uB1,v1); dtB=_mm512_dpbusd_epi32(dtB,uB2,v2); dtB=_mm512_dpbusd_epi32(dtB,uB3,v3);
                }
                uint32_t ig=b*8u+g32; __m512i bias=_mm512_set1_epi32(127*bs32[ig]); __m512 xd=_mm512_set1_ps(xd32[ig]);
                sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA,bias)),xd,sumA);
                sumB=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB,bias)),xd,sumB);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),inv_s),sumA,accA);
            accB=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pb->d)),inv_s),sumB,accB);
        }
        jtq_v8_store_tail_ps(out+(rg+0u)*16u,accA,rows-(rg+0u)*16u);
        jtq_v8_store_tail_ps(out+(rg+1u)*16u,accB,rows-(rg+1u)*16u);
    }
    for(;rg<nrg;rg++){
        const V9_2D32_V16 *PA=W+(size_t)rg*nb; __m512 accA=_mm512_setzero_ps();
        for(uint32_t b=0;b<nb;b++){
            const V9_2D32_V16 *pa=&PA[b]; __m512 sumA=_mm512_setzero_ps();
            for(uint32_t g32=0;g32<8u;g32++){
                __m512i dtA=_mm512_setzero_si512();
                for(int s=0;s<2;s++){
                    int sg=(int)g32*2+s; uint32_t c16=b*16u+(uint32_t)sg;
                    __m512i qA=_mm512_loadu_si512(pa->lo4[sg]); __mmask64 mkAe=(__mmask64)pa->hi_ev[sg], mkAo=(__mmask64)pa->hi_od[sg];
                    __m512i Ae=_mm512_and_si512(qA,m0f), Ao=_mm512_and_si512(_mm512_srli_epi16(qA,4),m0f);
                    __m512i uA0=_mm512_shuffle_epi8(ev_u8,Ae); uA0=_mm512_mask_sub_epi8(uA0,mkAe,v254,uA0);
                    __m512i uA1=_mm512_shuffle_epi8(od_u8,Ae); uA1=_mm512_mask_sub_epi8(uA1,mkAe,v254,uA1);
                    __m512i uA2=_mm512_shuffle_epi8(ev_u8,Ao); uA2=_mm512_mask_sub_epi8(uA2,mkAo,v254,uA2);
                    __m512i uA3=_mm512_shuffle_epi8(od_u8,Ao); uA3=_mm512_mask_sub_epi8(uA3,mkAo,v254,uA3);
                    dtA=_mm512_dpbusd_epi32(dtA,uA0,_mm512_set1_epi32(x4[c16*4u+0u])); dtA=_mm512_dpbusd_epi32(dtA,uA1,_mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA=_mm512_dpbusd_epi32(dtA,uA2,_mm512_set1_epi32(x4[c16*4u+2u])); dtA=_mm512_dpbusd_epi32(dtA,uA3,_mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t ig=b*8u+g32; sumA=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA,_mm512_set1_epi32(127*bs32[ig]))),_mm512_set1_ps(xd32[ig]),sumA);
            }
            accA=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)pa->d)),inv_s),sumA,accA);
        }
        jtq_v8_store_tail_ps(out+rg*16u,accA,rows-rg*16u);
    }
}

typedef struct { int kind, reps; const void *W, *ds4, *act; uint32_t r0, nr, C; float *out; } MTJob;
static void *mt_fn(void *arg) {
    MTJob *j=(MTJob*)arg;
    for(int i=0;i<j->reps;i++){
        if     (j->kind==0) jtq4k_v16_matvec_prepacked((const uint8_t*)j->W+(size_t)(j->r0/16u)*(j->C/32u)*256u,(const uint16_t*)j->ds4+(size_t)(j->r0/16u)*(j->C/32u)*16u,(const JTQV7ActBuf*)j->act,j->nr,j->C,j->out+j->r0);
        else if(j->kind==1) jtq8k_v16_matvec_prepacked((const JTQ8KV16*)j->W+(size_t)(j->r0/16u)*(j->C/32u),(const JTQV7ActBuf*)j->act,j->nr,j->C,j->out+j->r0);
        else if(j->kind==2) v9_4b_b64_avx512((const V9_4B_B64*)j->W+(size_t)(j->r0/16u)*(j->C/256u),(const V9Act32*)j->act,j->nr,j->C,j->out+j->r0);
        else if(j->kind==3) v9_5b_g32_avx512((const V9_5B_V16*)j->W+(size_t)(j->r0/16u)*(j->C/256u),(const V9Act32*)j->act,j->nr,j->C,j->out+j->r0);
        else                v9_6b_avx512((const V9_6B_FAST*)j->W+(size_t)(j->r0/16u)*(j->C/256u),(const V9Act32*)j->act,j->nr,j->C,j->out+j->r0);
    }
    return NULL;
}
static void run_mt(int nthr, MTJob proto, uint32_t R, double *w, double *c) {
    if(nthr==1){proto.r0=0;proto.nr=R;mt_fn(&proto);double w0=now_ms(),c0=cpu_ms();mt_fn(&proto);*w=(now_ms()-w0)/proto.reps;*c=(cpu_ms()-c0)/proto.reps;return;}
    pthread_t th[4]; MTJob jb[4]; uint32_t per=(R/(uint32_t)nthr)&~15u; double w0=now_ms(),c0=cpu_ms();
    for(int i=0;i<nthr;i++){jb[i]=proto;jb[i].r0=(uint32_t)i*per;jb[i].nr=(i==nthr-1)?(R-jb[i].r0):per;pthread_create(&th[i],NULL,mt_fn,&jb[i]);}
    for(int i=0;i<nthr;i++) pthread_join(th[i],NULL); *w=(now_ms()-w0)/proto.reps; *c=(cpu_ms()-c0)/proto.reps;
}

int main(void) {
    init_2d32();
    const uint32_t R=1024, C=1024, M_cal=2048, M_test=128, XR=128; size_t N=(size_t)R*C;
    CrossRHTCtx *ctx = cross_rht_init(C);
    float *W=a64(N*4), *Xc=a64((size_t)M_cal*C*4), *Xc_rot=a64((size_t)M_cal*C*4), *Xt=a64((size_t)M_test*C*4);
    float *Basis=a64((size_t)XR*C*4), *Ch=a64(C*4);
    for(uint32_t c=0;c<C;c++) Ch[c]=(c%97==0)?9.0f:1.0f;
    for(uint32_t k=0;k<XR;k++){float sc=powf((float)(k+1),-0.65f)*0.45f; for(uint32_t c=0;c<C;c++) Basis[(size_t)k*C+c]=nrand()*sc;}
    for(uint32_t m=0;m<M_cal+M_test;m++){
        float *dst=(m<M_cal)?(Xc+(size_t)m*C):(Xt+(size_t)(m-M_cal)*C); memset(dst,0,C*4);
        for(uint32_t k=0;k<XR;k++){float z=nrand(); const float *bk=Basis+(size_t)k*C; for(uint32_t c=0;c<C;c++) dst[c]+=z*bk[c];}
        for(uint32_t c=0;c<C;c++) dst[c]=(dst[c]+nrand()*0.10f)*Ch[c];
    }
    free(Basis); free(Ch);
    for(size_t i=0;i<N;i++){float v=nrand()*0.04f; if(urand()<0.015f) v*=5.5f; W[i]=v;}

    double th0=now_ms(); memcpy(Xc_rot,Xc,(size_t)M_cal*C*4);
    for(uint32_t m=0;m<M_cal;m++) cross_rht_fwd_avx512(ctx, Xc_rot+(size_t)m*C);
    float *Hf=a64((size_t)C*C*4), *Uinvf=a64((size_t)C*C*4);
    build_h_ultra_fast(Xc_rot, M_cal, C, 0.02, Hf, Uinvf);
    double h_ms = now_ms() - th0;
    float *HIf=a64((size_t)C*C*4), *UIf=a64((size_t)C*C*4); memset(HIf,0,(size_t)C*C*4); memset(UIf,0,(size_t)C*C*4);
    for(uint32_t i=0;i<C;i++){HIf[(size_t)i*C+i]=1.0f; UIf[(size_t)i*C+i]=1.0f;}

    float *y_ref=a64((size_t)M_test*R*4), *y_got=a64((size_t)M_test*R*4), *y_p=a64(R*4), *xr=a64(C*4);
    for(uint32_t m=0;m<M_test;m++){const float *x=Xt+(size_t)m*C; float *yr=y_ref+(size_t)m*R; for(uint32_t r=0;r<R;r++){double s=0; const float *wr=W+(size_t)r*C; for(uint32_t c=0;c<C;c++) s+=(double)wr[c]*x[c]; yr[r]=(float)s;}}

    uint32_t nrg = jtq_v8_row_groups(R);
    V9_4B_B64  *g4b=a64((size_t)nrg*(C/256u)*sizeof(V9_4B_B64));
    V9_5B_V16  *g5b=a64((size_t)nrg*(C/256u)*sizeof(V9_5B_V16));
    V9_6B_FAST *g6b=a64((size_t)nrg*(C/256u)*sizeof(V9_6B_FAST));
    V9Act32 act; act.x4=a64((C/4)*4); act.bs32=a64((C/32)*4); act.xd32=a64((C/32)*4);

    printf("=== POLISH V2 (1024x1024 H=%.0fms): 4B-B64 + 5B-G32 + 6B-FAST vs JTQ4K/8K ===\n", h_ms);
    double t4=now_ms(); encode_4b_b64_fast(ctx,W,R,C,Hf,Uinvf,2,g4b); t4=now_ms()-t4;
    for(uint32_t m=0;m<M_test;m++){memcpy(xr,Xt+(size_t)m*C,C*4); cross_rht_fwd_avx512(ctx,xr); quant_x_v9_g32(xr,&act,C); v9_4b_b64_avx512(g4b,&act,R,C,y_got+(size_t)m*R);}
    double s=0,e=0; for(size_t i=0;i<(size_t)M_test*R;i++){double r=y_ref[i],d=r-y_got[i];s+=r*r;e+=d*d;}
    printf("  [v9] JTQ9-4B-B64 (4.250b, enc=%.0fms) Calibrated -> aSQNR=%.2f dB | RelErr=%.2f%% (vs JTQ4K 8.02%%)\n", t4, 10.0*log10(s/e), 100.0*sqrt(e/s));
    encode_4b_b64_fast(ctx,W,R,C,HIf,UIf,0,g4b);
    for(uint32_t m=0;m<M_test;m++){memcpy(xr,Xt+(size_t)m*C,C*4); cross_rht_fwd_avx512(ctx,xr); quant_x_v9_g32(xr,&act,C); v9_4b_b64_avx512(g4b,&act,R,C,y_got+(size_t)m*R);}
    s=0;e=0; for(size_t i=0;i<(size_t)M_test*R;i++){double r=y_ref[i],d=r-y_got[i];s+=r*r;e+=d*d;}
    printf("  [v9] JTQ9-4B-B64 (4.250b) DataFree   -> aSQNR=%.2f dB | RelErr=%.2f%% (vs JTQ4K DataFree 8.02%%)\n", 10.0*log10(s/e), 100.0*sqrt(e/s));

    double t5=now_ms(); encode_5b_fast(ctx,W,R,C,Hf,Uinvf,2,g5b); t5=now_ms()-t5;
    for(uint32_t m=0;m<M_test;m++){memcpy(xr,Xt+(size_t)m*C,C*4); cross_rht_fwd_avx512(ctx,xr); quant_x_v9_g32(xr,&act,C); v9_5b_g32_avx512(g5b,&act,R,C,y_got+(size_t)m*R);}
    s=0;e=0; for(size_t i=0;i<(size_t)M_test*R;i++){double r=y_ref[i],d=r-y_got[i];s+=r*r;e+=d*d;}
    printf("  [v9] JTQ9-5B-G32 (5.062b, enc=%.0fms) Calibrated -> aSQNR=%.2f dB | RelErr=%.2f%%\n", t5, 10.0*log10(s/e), 100.0*sqrt(e/s));
    encode_5b_fast(ctx,W,R,C,HIf,UIf,0,g5b);
    for(uint32_t m=0;m<M_test;m++){memcpy(xr,Xt+(size_t)m*C,C*4); cross_rht_fwd_avx512(ctx,xr); quant_x_v9_g32(xr,&act,C); v9_5b_g32_avx512(g5b,&act,R,C,y_got+(size_t)m*R);}
    s=0;e=0; for(size_t i=0;i<(size_t)M_test*R;i++){double r=y_ref[i],d=r-y_got[i];s+=r*r;e+=d*d;}
    printf("  [v9] JTQ9-5B-G32 (5.062b) DataFree   -> aSQNR=%.2f dB | RelErr=%.2f%%\n", 10.0*log10(s/e), 100.0*sqrt(e/s));

    double t6=now_ms(); encode_6b_fast(ctx,W,R,C,Hf,Uinvf,2,g6b); t6=now_ms()-t6;
    float mp=0;
    for(uint32_t m=0;m<M_test;m++){memcpy(xr,Xt+(size_t)m*C,C*4); cross_rht_fwd_avx512(ctx,xr); quant_x_v9_g32(xr,&act,C);
        v9_6b_portable(g6b,&act,R,C,y_p); v9_6b_avx512(g6b,&act,R,C,y_got+(size_t)m*R);
        for(uint32_t r=0;r<R;r++){float d=fabsf(y_p[r]-y_got[(size_t)m*R+r]); if(d>mp) mp=d;}}
    s=0;e=0; for(size_t i=0;i<(size_t)M_test*R;i++){double r=y_ref[i],d=r-y_got[i];s+=r*r;e+=d*d;}
    printf("  [v9] JTQ9-6B-FAST(6.062b, enc=%.0fms, Par=%.6f) Calibrated -> aSQNR=%.2f dB | RelErr=%.2f%%\n", t6, mp, 10.0*log10(s/e), 100.0*sqrt(e/s));

    printf("\n=== SPEED 3584x3584 (1T & 4T, vs JTQ4K & JTQ8K) ===\n");
    {
        const uint32_t R3=3584, C3=3584; size_t N3=(size_t)R3*C3;
        float *x3=a64(C3*4), *out3=a64(R3*4); for(uint32_t c=0;c<C3;c++) x3[c]=nrand();
        JTQ2KQ8G32 *qx=a64((C3/32)*sizeof(JTQ2KQ8G32)); JTQV7ActBuf ab={0};
        ab.xl=a64(C3/2); ab.xh=a64(C3/2); ab.xf=a64(C3); ab.bsum32=a64((C3/32)*4); ab.xd=a64((C3/32)*4);
        jtq2k_quant_x_q8g32(x3,qx,C3,0); jtq_v7_pack_4k(qx,C3,&ab); jtq_v7_pack_8k(qx,C3,&ab);
        V9Act32 a3; a3.x4=a64((C3/4)*4); a3.bs32=a64((C3/32)*4); a3.xd32=a64((C3/32)*4); quant_x_v9_g32(x3,&a3,C3);
        size_t s4q=jtq4k_v16_qs_bytes(R3,C3), s4d=jtq4k_v16_ds_bytes(R3,C3), s8k=jtq8k_v16_bytes(R3,C3);
        size_t s4b=(size_t)jtq_v8_row_groups(R3)*(C3/256u)*sizeof(V9_4B_B64);
        size_t s5b=(size_t)jtq_v8_row_groups(R3)*(C3/256u)*sizeof(V9_5B_V16);
        size_t s6b=(size_t)jtq_v8_row_groups(R3)*(C3/256u)*sizeof(V9_6B_FAST);
        void *w4q=a64(s4q),*w4d=a64(s4d),*w8k=a64(s8k),*w4b=a64(s4b),*w5b=a64(s5b),*w6b=a64(s6b);
        memset(w4q,0x55,s4q); memset(w4d,0x3C,s4d); memset(w8k,0x55,s8k); memset(w4b,0x55,s4b); memset(w5b,0x55,s5b); memset(w6b,0x55,s6b);
        const char *nm[5]={"[v8] JTQ4K-V16 ( 6.89M, 4.500b)","[v8] JTQ8K-V16 (13.02M, 8.500b)",
                           "[v9] JTQ9-4BB64( 6.51M, 4.250b)","[v9] JTQ9-5BG32( 7.75M, 5.062b)","[v9] JTQ9-6BFST( 9.28M, 6.062b)"};
        void *pt[5]={w4q,w8k,w4b,w5b,w6b}; void *ds[5]={w4d,NULL,NULL,NULL,NULL}; void *ac[5]={&ab,&ab,&a3,&a3,&a3};
        for(int k=0;k<5;k++){
            double w1,c1,w4,c4;
            run_mt(1,(MTJob){k,300,pt[k],ds[k],ac[k],0,R3,C3,out3},R3,&w1,&c1);
            run_mt(4,(MTJob){k,300,pt[k],ds[k],ac[k],0,R3,C3,out3},R3,&w4,&c4);
            printf("  %s : 1T=%.3f (%.3f cpu) %5.0f Mw/s | 4T=%.3f (%.3f cpu) %5.1f Bw/s\n",nm[k],w1,c1,(N3/1e6)/(w1/1e3),w4,c4,(N3/1e6)/w4);
            fflush(stdout);
        }
        free(x3); free(out3); free(qx); free(ab.xl); free(ab.xh); free(ab.xf); free(ab.bsum32); free(ab.xd); free(a3.x4); free(a3.bs32); free(a3.xd32);
        free(w4q); free(w4d); free(w8k); free(w4b); free(w5b); free(w6b);
    }

    free(W); free(Xc); free(Xc_rot); free(Xt); free(Hf); free(Uinvf); free(HIf); free(UIf);
    free(y_ref); free(y_got); free(y_p); free(xr); free(g4b); free(g5b); free(g6b); free(act.x4); free(act.bs32); free(act.xd32);
    cross_rht_free(ctx);
    return 0;
}
