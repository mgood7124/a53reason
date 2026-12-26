#define _POSIX_C_SOURCE 200809L
#include "a53r.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static void matvec(const int8_t *w, const float *x, float *y,
                   unsigned rows, unsigned cols, float scale) {
    for(unsigned r=0;r<rows;r++) {
        const int8_t *wr=w+(size_t)r*cols;
        float sum=0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t acc=vdupq_n_f32(0.0f);
        unsigned c=0;
        for(;c+8<=cols;c+=8) {
            int8x8_t q=vld1_s8(wr+c);
            int16x8_t q16=vmovl_s8(q);
            int32x4_t qlo=vmovl_s16(vget_low_s16(q16));
            int32x4_t qhi=vmovl_s16(vget_high_s16(q16));
            float32x4_t vlo=vcvtq_f32_s32(qlo),vhi=vcvtq_f32_s32(qhi);
            acc=vmlaq_f32(acc,vlo,vld1q_f32(x+c));
            acc=vmlaq_f32(acc,vhi,vld1q_f32(x+c+4));
        }
        sum=vaddvq_f32(acc);
        for(;c<cols;c++)sum+=(float)wr[c]*x[c];
#else
        for(unsigned c=0;c<cols;c++)sum+=(float)wr[c]*x[c];
#endif
        y[r]=sum*scale;
    }
}
static uint32_t sample_rng=0xA53B91E7u;
static unsigned choose_token(const float *logits,unsigned n,float temperature) {
    if(temperature<=0.0001f) { unsigned best=0; for(unsigned i=1;i<n;i++) if(logits[i]>logits[best]) best=i; return best; }
    float mx=logits[0]; for(unsigned i=1;i<n;i++) if(logits[i]>mx) mx=logits[i];
    double total=0.0; for(unsigned i=0;i<n;i++) total+=exp((double)((logits[i]-mx)/temperature));
    sample_rng^=sample_rng<<13; sample_rng^=sample_rng>>17; sample_rng^=sample_rng<<5;
    double pick=((double)sample_rng/4294967296.0)*total;
    for(unsigned i=0;i<n;i++){ pick-=exp((double)((logits[i]-mx)/temperature)); if(pick<=0.0)return i; }
    return n-1;
}

int a53r_run(const A53RModel *m, const char *prompt, unsigned steps,
             float temperature, char *output, size_t cap) {
    if(!m || !m->header || !output || cap==0) return -1;
    unsigned h=m->header->hidden, v=m->header->vocab;
    float *state=calloc(h*3u+v,sizeof(float));
    if(!state) return -1;
    float *next=state+h, *tmp=next+h, *logits=tmp+h;
    size_t used=0;
    const unsigned char *p=(const unsigned char *)(prompt?prompt:"");
    while(*p) {
        unsigned t=*p++;
        const int8_t *e=m->emb+(size_t)t*h;
        for(unsigned i=0;i<h;i++) tmp[i]=(float)e[i]*m->header->emb_scale;
        matvec(m->wx,tmp,next,h,h,m->header->wx_scale);
        matvec(m->wh,state,logits,h,h,m->header->wh_scale);
        for(unsigned i=0;i<h;i++) state[i]=tanhf(next[i]+logits[i]+m->bh[i]);
    }
    for(unsigned step=0;step<steps && used+1<cap;step++) {
        matvec(m->wo,state,logits,v,h,m->header->out_scale);
        for(unsigned i=0;i<v;i++) logits[i]+=m->bo[i];
        unsigned token=choose_token(logits,v,temperature);
        output[used++]=(char)token;
        const int8_t *e=m->emb+(size_t)token*h;
        for(unsigned i=0;i<h;i++) tmp[i]=(float)e[i]*m->header->emb_scale;
        matvec(m->wx,tmp,next,h,h,m->header->wx_scale);
        matvec(m->wh,state,logits,h,h,m->header->wh_scale);
        for(unsigned i=0;i<h;i++) state[i]=tanhf(next[i]+logits[i]+m->bh[i]);
        (void)temperature;
    }
    output[used]='\0'; free(state); return (int)used;
}

int a53r_bench(unsigned hidden, unsigned steps) {
    if(!hidden || hidden>A53R_MAX_HIDDEN || !steps) return -1;
    size_t n=hidden;
    int8_t *w=calloc(n*n,sizeof(int8_t));
    float *x=calloc(n,sizeof(float)), *y=calloc(n,sizeof(float));
    if(!w||!x||!y){free(w);free(x);free(y);return -1;}
    for(size_t i=0;i<n*n;i++) w[i]=(int8_t)((int)((i*13u)%31u)-15);
    for(size_t i=0;i<n;i++) x[i]=0.01f*(float)i;
    struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
    for(unsigned s=0;s<steps;s++) { matvec(w,x,y,hidden,hidden,0.02f); memcpy(x,y,n*sizeof(float)); }
    clock_gettime(CLOCK_MONOTONIC,&b);
    double sec=(double)(b.tv_sec-a.tv_sec)+(double)(b.tv_nsec-a.tv_nsec)/1e9;
    printf("hidden=%u steps=%u elapsed=%.3f s rate=%.2f recurrent-steps/s\\n",
           hidden,steps,sec,sec>0?(double)steps/sec:0.0);
    free(w);free(x);free(y);return 0;
}
