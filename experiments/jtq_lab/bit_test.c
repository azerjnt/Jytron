/* Bit-exact check: HEAD worker (old exact kernel, renamed) vs new exact path (JTQK_EXACT).
 * Old file exports jtqk_matvec_range; new exports jtqk_matvec_range_exact. Both linked into one binary
 * after renaming the old worker's main. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int jtqk_matvec_range(const uint8_t*, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, const double*, double*);
int jtqk_matvec_range_exact(const uint8_t*, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, const double*, double*);
int old_matvec_range(const uint8_t*, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, const double*, double*);
static uint32_t rs = 4242;
static uint32_t rnd(void){ rs ^= rs<<13; rs ^= rs>>17; rs ^= rs<<5; return rs; }
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=(int)((x>>23)&0xff)-127+15; uint32_t m=x&0x7fffff;
  if(e<=0) return (uint16_t)s; if(e>=31) return (uint16_t)(s|0x7c00); return (uint16_t)(s|((uint32_t)e<<10)|(m>>13)); }
int main(void){
  int profs[4]={2,4,8,16}; int rows=257, cols=1024, nb=cols/256; int bad=0;
  for (int pi=0; pi<4; pi++){
    int prof=profs[pi]; int QB = prof==2?64: prof==4?128: prof==8?256:0;
    size_t cap = 40+(size_t)(rows+1)*8+(size_t)rows*nb*600+64; uint8_t *f=calloc(1,cap);
    memcpy(f,"JTQ1",4); f[4]=1; f[6]=prof; f[8]=rows&255; f[9]=rows>>8; f[12]=cols&255; f[13]=cols>>8;
    size_t pos=40+(size_t)(rows+1)*8; uint64_t *offs=(uint64_t*)(f+40);
    for (int r=0;r<rows;r++){ offs[r]=pos; for(int b=0;b<nb;b++){
      int fp=(QB==0)||(rnd()%8==0);
      if(fp){ f[pos]=1; f[pos+1]=0; for(int i=0;i<256;i++){ float v=((float)(rnd()%2001)-1000)*1e-3f; uint16_t h=f2h(v); f[pos+2+2*i]=h&255; f[pos+3+2*i]=h>>8;} pos+=514; }
      else { f[pos]=0; f[pos+1]=0; float mn=((float)(rnd()%2001)-1000)*1e-3f, sc=((float)(rnd()%1000)+1)*1e-5f;
        uint16_t hm=f2h(mn), hs=f2h(sc); f[pos+2]=hm&255; f[pos+3]=hm>>8; f[pos+4]=hs&255; f[pos+5]=hs>>8;
        for(int i=0;i<QB;i++) f[pos+6+i]=(uint8_t)rnd(); pos+=6+QB; } } }
    offs[rows]=pos; size_t fsz=pos+16;
    double *x=malloc(sizeof(double)*cols), *yo=malloc(sizeof(double)*rows), *yn=malloc(sizeof(double)*rows);
    for(int i=0;i<cols;i++) x[i]=((double)(rnd()%2001)-1000)*1e-3;
    int ro=old_matvec_range(f,fsz,0,0,rows,cols,x,yo);
    int rn=jtqk_matvec_range_exact(f,fsz,0,0,rows,cols,x,yn);
    int same = (ro==rows && rn==rows) && memcmp(yo,yn,sizeof(double)*rows)==0;
    printf("p=%2d old_rc=%d new_rc=%d bit_identical=%s\n", prof, ro, rn, same?"YES":"NO");
    if(!same) bad++;
  }
  return bad;
}
