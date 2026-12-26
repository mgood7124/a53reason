#define _POSIX_C_SOURCE 200809L
#include "a53r.h"
#include <curses.h>
#include <locale.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>

#define V 256
#define MAX_H 128
#define MAX_SEQ 32
#define FPS_NS 16666667L

typedef struct {
    unsigned h, seq;
    float lr;
    float *E,*Wx,*Wh,*Wo,*bh,*bo;
    float *gE,*gWx,*gWh,*gWo,*gbh,*gbo;
    float *state,*pre,*prob,*dh,*dhprev,*dpre;
    uint64_t tokens,updates;
    double loss,loss_ema,grad_norm,forward_s,backward_s;
} Net;
static volatile sig_atomic_t stop_requested=0;
static void on_signal(int sig){(void)sig;stop_requested=1;}
static uint32_t rng=0xA53A11u;
static float rnd(void){rng=rng*1664525u+1013904223u;return ((float)((rng>>8)&0xffffffu)/8388608.0f)-1.0f;}
static float clampf(float x,float a,float b){return x<a?a:(x>b?b:x);}
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static size_t params_count(unsigned h){return (size_t)2*V*h+(size_t)2*h*h+h+V;}
static int resize_seq(Net*n,unsigned seq){
    if(!seq||seq>MAX_SEQ)return -1;
    float *a=calloc((size_t)(seq+1)*n->h,sizeof(float));
    float *b=calloc((size_t)(seq+1)*n->h,sizeof(float));
    float *c=calloc((size_t)seq*V,sizeof(float));
    float *d=calloc((size_t)(seq+1)*n->h,sizeof(float));
    if(!a||!b||!c||!d){free(a);free(b);free(c);free(d);return -1;}
    free(n->state);free(n->pre);free(n->prob);free(n->dh);
    n->state=a;n->pre=b;n->prob=c;n->dh=d;n->seq=seq;return 0;
}
static int alloc_net(Net*n,unsigned h,unsigned seq){
    memset(n,0,sizeof(*n));if(!h||h>MAX_H||!seq||seq>MAX_SEQ)return -1;
    n->h=h;n->lr=0.003f;
    size_t hh=(size_t)h*h,vh=(size_t)V*h;
#define A(x,c) n->x=calloc((c),sizeof(float));if(!n->x)return -1
    A(E,vh);A(Wx,hh);A(Wh,hh);A(Wo,vh);A(bh,h);A(bo,V);
    A(gE,vh);A(gWx,hh);A(gWh,hh);A(gWo,vh);A(gbh,h);A(gbo,V);
    A(dhprev,h);A(dpre,h);
#undef A
    if(resize_seq(n,seq))return -1;
    for(size_t i=0;i<vh;i++){n->E[i]=rnd()*0.06f;n->Wo[i]=rnd()*0.04f;}
    for(size_t i=0;i<hh;i++){n->Wx[i]=rnd()*0.06f;n->Wh[i]=rnd()*0.04f;}
    return 0;
}
static void free_net(Net*n){
#define F(x) free(n->x)
    F(E);F(Wx);F(Wh);F(Wo);F(bh);F(bo);F(gE);F(gWx);F(gWh);F(gWo);F(gbh);F(gbo);F(state);F(pre);F(prob);F(dh);F(dhprev);F(dpre);
#undef F
}
static void zero_grads(Net*n){size_t h=n->h,vh=(size_t)V*h,hh=h*h;
#define Z(x,c) memset(n->x,0,(c)*sizeof(float))
    Z(gE,vh);Z(gWx,hh);Z(gWh,hh);Z(gWo,vh);Z(gbh,h);Z(gbo,V);
#undef Z
}
static void train_chunk(Net*n,const unsigned char*data,size_t len,size_t start){
    unsigned h=n->h,steps=n->seq;if(start+steps>=len)return;zero_grads(n);
    memset(n->state,0,(size_t)(steps+1)*h*sizeof(float));memset(n->dh,0,(size_t)(steps+1)*h*sizeof(float));
    double loss=0.0,tf=now_s();
    for(unsigned t=0;t<steps;t++){
        unsigned x=data[start+t],target=data[start+t+1];float*s=n->state+(size_t)t*h,*sn=n->state+(size_t)(t+1)*h,*p=n->pre+(size_t)(t+1)*h,*pr=n->prob+(size_t)t*V;const float*e=n->E+(size_t)x*h;
        for(unsigned i=0;i<h;i++){float z=n->bh[i];for(unsigned j=0;j<h;j++)z+=n->Wh[(size_t)i*h+j]*s[j];for(unsigned j=0;j<h;j++)z+=n->Wx[(size_t)i*h+j]*e[j];p[i]=z;sn[i]=tanhf(z);}
        float mx=-1e30f;for(unsigned k=0;k<V;k++){float z=n->bo[k];const float*w=n->Wo+(size_t)k*h;for(unsigned j=0;j<h;j++)z+=w[j]*sn[j];pr[k]=z;if(z>mx)mx=z;}
        double sum=0;for(unsigned k=0;k<V;k++){pr[k]=expf(clampf(pr[k]-mx,-40,0));sum+=pr[k];}for(unsigned k=0;k<V;k++)pr[k]=(float)(pr[k]/sum);
        loss-=log((double)pr[target]+1e-12);
        for(unsigned k=0;k<V;k++){float dz=pr[k]-(k==target?1.0f:0.0f);n->gbo[k]+=dz;float*gw=n->gWo+(size_t)k*h;for(unsigned j=0;j<h;j++)gw[j]+=dz*sn[j];float*dh=n->dh+(size_t)(t+1)*h;for(unsigned j=0;j<h;j++)dh[j]+=n->Wo[(size_t)k*h+j]*dz;}
    }
    n->forward_s+=now_s()-tf;double tb=now_s();
    for(int ti=(int)steps-1;ti>=0;ti--){unsigned t=(unsigned)ti,x=data[start+t];float*s=n->state+(size_t)t*h,*sn=n->state+(size_t)(t+1)*h,*dh=n->dh+(size_t)(t+1)*h;
        for(unsigned j=0;j<h;j++)n->dpre[j]=dh[j]*(1.0f-sn[j]*sn[j]);float*ge=n->gE+(size_t)x*h;
        for(unsigned i=0;i<h;i++){float dz=n->dpre[i];n->gbh[i]+=dz;for(unsigned j=0;j<h;j++){n->gWh[(size_t)i*h+j]+=dz*s[j];n->gWx[(size_t)i*h+j]+=dz*n->E[(size_t)x*h+j];ge[j]+=n->Wx[(size_t)i*h+j]*dz;n->dhprev[j]+=n->Wh[(size_t)i*h+j]*dz;}}
        float*prev=n->dh+(size_t)t*h;for(unsigned j=0;j<h;j++){prev[j]+=n->dhprev[j];n->dhprev[j]=0;}
    }
    n->backward_s+=now_s()-tb;double norm2=0;size_t hh=(size_t)h*h,vh=(size_t)V*h;
#define CL(g,c) for(size_t q=0;q<(c);q++)norm2+=(double)n->g[q]*n->g[q]
    CL(gE,vh);CL(gWx,hh);CL(gWh,hh);CL(gWo,vh);CL(gbh,h);CL(gbo,V);
#undef CL
    n->grad_norm=sqrt(norm2);float scale=n->grad_norm>5?5.0f/(float)n->grad_norm:1.0f,lr=n->lr*scale/(float)steps;
#define UP(w,g,c) for(size_t q=0;q<(c);q++)n->w[q]-=lr*n->g[q]
    UP(E,gE,vh);UP(Wx,gWx,hh);UP(Wh,gWh,hh);UP(Wo,gWo,vh);UP(bh,gbh,h);UP(bo,gbo,V);
#undef UP
    n->loss=loss/(double)steps;n->loss_ema=n->updates?0.96*n->loss_ema+0.04*n->loss:n->loss;n->tokens+=steps;n->updates++;
}

typedef struct {char magic[8];uint32_t version,h,vocab;uint64_t tokens,updates;float lr;double loss_ema;} CheckHeader;
static int atomic_write(const char*path,const void*data,size_t bytes){char tmp[1024];if(snprintf(tmp,sizeof tmp,"%s.tmp.%ld",path,(long)getpid())>=(int)sizeof tmp)return -1;int fd=open(tmp,O_WRONLY|O_CREAT|O_TRUNC,0600);if(fd<0)return -1;const char*p=data;size_t left=bytes;while(left){ssize_t n=write(fd,p,left);if(n<=0){close(fd);unlink(tmp);return -1;}p+=n;left-=(size_t)n;}int ok=fsync(fd)==0&&close(fd)==0&&rename(tmp,path)==0;if(!ok)unlink(tmp);return ok?0:-1;}
static int save_checkpoint(Net*n,const char*path){size_t count=params_count(n->h),bytes=sizeof(CheckHeader)+count*sizeof(float);unsigned char*buf=malloc(bytes);if(!buf)return -1;CheckHeader h={{0},1,n->h,V,n->tokens,n->updates,n->lr,n->loss_ema};memcpy(h.magic,"A53CKP1",7);memcpy(buf,&h,sizeof h);float*dst=(float*)(buf+sizeof h);size_t vh=(size_t)V*n->h,hh=(size_t)n->h*n->h;const float*src[]={n->E,n->Wx,n->Wh,n->Wo,n->bh,n->bo};size_t cnt[]={vh,hh,hh,vh,n->h,V};for(int i=0;i<6;i++){memcpy(dst,src[i],cnt[i]*sizeof(float));dst+=cnt[i];}int r=atomic_write(path,buf,bytes);free(buf);return r;}
static int load_checkpoint(Net*n,const char*path){FILE*f=fopen(path,"rb");if(!f)return -1;CheckHeader h;if(fread(&h,sizeof h,1,f)!=1||memcmp(h.magic,"A53CKP1",7)||h.version!=1||h.h!=n->h||h.vocab!=V){fclose(f);return -1;}size_t vh=(size_t)V*n->h,hh=(size_t)n->h*n->h;float*dst[]={n->E,n->Wx,n->Wh,n->Wo,n->bh,n->bo};size_t cnt[]={vh,hh,hh,vh,n->h,V};for(int i=0;i<6;i++)if(fread(dst[i],sizeof(float),cnt[i],f)!=cnt[i]){fclose(f);return -1;}int extra=fgetc(f);fclose(f);if(extra!=EOF)return -1;n->tokens=h.tokens;n->updates=h.updates;n->lr=h.lr;n->loss_ema=h.loss_ema;return 0;}
static int export_model(Net*n,const char*path){size_t h=n->h,v=V,mat=v*h+h*h+h*h+v*h,bytes=sizeof(A53RHeader)+mat+(h+v)*sizeof(float);unsigned char*buf=calloc(1,bytes);if(!buf)return -1;A53RHeader hd={{0},A53R_VERSION,n->h,V,0,1,1,1,1};memcpy(hd.magic,A53R_MAGIC,7);memcpy(buf,&hd,sizeof hd);int8_t*q=(int8_t*)(buf+sizeof hd);const float*src[]={n->E,n->Wx,n->Wh,n->Wo};size_t cnt[]={v*h,h*h,h*h,v*h};float*scales[]={&hd.emb_scale,&hd.wx_scale,&hd.wh_scale,&hd.out_scale};for(int m=0;m<4;m++){float mx=0;for(size_t i=0;i<cnt[m];i++)if(fabsf(src[m][i])>mx)mx=fabsf(src[m][i]);*scales[m]=mx>0?mx/127.0f:1.0f/127.0f;for(size_t i=0;i<cnt[m];i++){long z=lroundf(src[m][i]/(*scales[m]));if(z>127)z=127;if(z< -127)z=-127;q[i]=(int8_t)z;}q+=cnt[m];}memcpy(buf,&hd,sizeof hd);float*b=(float*)q;memcpy(b,n->bh,h*sizeof(float));memcpy(b+h,n->bo,v*sizeof(float));int r=atomic_write(path,buf,bytes);free(buf);return r;}
static double read_mem_kb(const char*key){FILE*f=fopen("/proc/self/status","r");if(!f)return 0;char line[256],name[64];double val=0;while(fgets(line,sizeof line,f)){if(sscanf(line,"%63s %lf",name,&val)==2&&strcmp(name,key)==0){fclose(f);return val;}}fclose(f);return 0;}
static double available_mem_mb(void){FILE*f=fopen("/proc/meminfo","r");if(!f)return -1;char line[256];double v=-1;while(fgets(line,sizeof line,f))if(sscanf(line,"MemAvailable: %lf",&v)==1)break;fclose(f);return v<0?-1:v/1024.0;}
static double meminfo_mb(const char*key){FILE*f=fopen("/proc/meminfo","r");if(!f)return -1;char line[256],name[64];double v=-1;while(fgets(line,sizeof line,f)){if(sscanf(line,"%63s %lf",name,&v)==2&&strcmp(name,key)==0){fclose(f);return v/1024.0;}}fclose(f);return -1;}
static double available_swap_mb(void){return meminfo_mb("SwapFree:");}
static double total_ram_mb(void){return meminfo_mb("MemTotal:");}
static double total_swap_mb(void){return meminfo_mb("SwapTotal:");}
static double used_ram_mb(void){double t=total_ram_mb(),a=available_mem_mb();return t>=0&&a>=0?t-a:-1;}
static double used_swap_mb(void){double t=total_swap_mb(),f=available_swap_mb();return t>=0&&f>=0?t-f:-1;}
static double cpu_pressure(void){FILE*f=fopen("/proc/pressure/cpu","r");if(!f)return -1;char line[256];double v=-1;while(fgets(line,sizeof line,f))if(sscanf(line,"some avg10=%lf",&v)==1)break;fclose(f);return v;}

static double eval_loss(Net*n,const unsigned char*data,size_t len){
    if(!n||!data||len<2)return -1.0;
    unsigned h=n->h;
    float*mem=calloc((size_t)2*h+V,sizeof(float));
    if(!mem)return -1.0;
    float*state=mem,*next=state+h,*logits=next+h;
    double loss=0.0;size_t count=0;
    for(size_t t=0;t+1<len;t++){
        if(t%(size_t)n->seq==0)memset(state,0,(size_t)h*sizeof(float));
        unsigned x=data[t],target=data[t+1];
        const float*e=n->E+(size_t)x*h;
        for(unsigned i=0;i<h;i++){
            float z=n->bh[i];
            for(unsigned j=0;j<h;j++)z+=n->Wx[(size_t)i*h+j]*e[j]+n->Wh[(size_t)i*h+j]*state[j];
            next[i]=tanhf(z);
        }
        float mx=-1.0e30f;
        for(unsigned k=0;k<V;k++){float z=n->bo[k];for(unsigned j=0;j<h;j++)z+=n->Wo[(size_t)k*h+j]*next[j];logits[k]=z;if(z>mx)mx=z;}
        double sum=0.0;for(unsigned k=0;k<V;k++)sum+=exp((double)(logits[k]-mx));
        loss+=(double)(mx-logits[target])+log(sum);
        memcpy(state,next,(size_t)h*sizeof(float));count++;
    }
    free(mem);return count?loss/(double)count:-1.0;
}
static uint32_t infer_rng=0x91A53B7Du;
static unsigned infer_sample(const float *logits,unsigned n,float temperature){
    float mx=logits[0];
    for(unsigned i=1;i<n;i++)if(logits[i]>mx)mx=logits[i];
    double total=0.0;
    for(unsigned i=0;i<n;i++)total+=exp((double)(logits[i]-mx)/temperature);
    infer_rng^=infer_rng<<13;infer_rng^=infer_rng>>17;infer_rng^=infer_rng<<5;
    double pick=((double)infer_rng/4294967296.0)*total;
    for(unsigned i=0;i<n;i++){
        pick-=exp((double)(logits[i]-mx)/temperature);
        if(pick<=0.0)return i;
    }
    return n-1;
}
static int infer_live(Net*n,const char*prompt,unsigned steps,float temperature,
                      unsigned char*out,size_t cap,int greedy){
    if(!n||!prompt||!out||cap<2||temperature<=0.0f)return -1;
    unsigned h=n->h;
    float*mem=calloc((size_t)h*3u+V,sizeof(float));
    if(!mem)return -1;
    float*state=mem,*next=state+h,*tmp=next+h,*logits=tmp+h;
    const unsigned char*p=(const unsigned char*)prompt;
    while(*p){
        unsigned token=*p++;
        const float*e=n->E+(size_t)token*h;
        for(unsigned i=0;i<h;i++)tmp[i]=e[i];
        for(unsigned i=0;i<h;i++){
            float a=0.0f,b=0.0f;
            for(unsigned j=0;j<h;j++){
                a+=n->Wx[(size_t)i*h+j]*tmp[j];
                b+=n->Wh[(size_t)i*h+j]*state[j];
            }
            next[i]=tanhf(a+b+n->bh[i]);
        }
        memcpy(state,next,(size_t)h*sizeof(float));
    }
    size_t used=0;
    for(unsigned step=0;step<steps&&used+1<cap;step++){
        for(unsigned k=0;k<V;k++){
            float z=n->bo[k];
            for(unsigned j=0;j<h;j++)z+=n->Wo[(size_t)k*h+j]*state[j];
            logits[k]=z;
        }
        unsigned token=greedy?0u:infer_sample(logits,V,temperature);\n        if(greedy){for(unsigned k=1;k<V;k++)if(logits[k]>logits[token])token=k;}
        out[used++]=(unsigned char)token;
        const float*e=n->E+(size_t)token*h;
        for(unsigned i=0;i<h;i++)tmp[i]=e[i];
        for(unsigned i=0;i<h;i++){
            float a=0.0f,b=0.0f;
            for(unsigned j=0;j<h;j++){
                a+=n->Wx[(size_t)i*h+j]*tmp[j];
                b+=n->Wh[(size_t)i*h+j]*state[j];
            }
            next[i]=tanhf(a+b+n->bh[i]);
        }
        memcpy(state,next,(size_t)h*sizeof(float));
    }
    out[used]=0;
    free(mem);
    return (int)used;
}
static int draw_wrapped(int y,int x,int width,int max_lines,const char *text);
static void next_logits(Net*n,const char*prompt,float*out){
    unsigned h=n->h;
    float*mem=calloc((size_t)3*h,sizeof(float));
    if(!mem){for(unsigned k=0;k<V;k++)out[k]=0.0f;return;}
    float*state=mem,*next=state+h,*emb=next+h;
    const unsigned char*p=(const unsigned char*)prompt;
    while(*p){unsigned x=*p++;const float*e=n->E+(size_t)x*h;memcpy(emb,e,(size_t)h*sizeof(float));
        for(unsigned i=0;i<h;i++){float z=n->bh[i];for(unsigned j=0;j<h;j++)z+=n->Wx[(size_t)i*h+j]*emb[j]+n->Wh[(size_t)i*h+j]*state[j];next[i]=tanhf(z);}
        memcpy(state,next,(size_t)h*sizeof(float));
    }
    float mx=-1.0e30f;for(unsigned k=0;k<V;k++){float z=n->bo[k];for(unsigned j=0;j<h;j++)z+=n->Wo[(size_t)k*h+j]*state[j];out[k]=z;if(z>mx)mx=z;}
    double sum=0.0;for(unsigned k=0;k<V;k++)sum+=exp((double)(out[k]-mx));
    for(unsigned k=0;k<V;k++)out[k]=(float)(exp((double)(out[k]-mx))/sum);
    free(mem);
}
static void show_inference_diagnostics(Net*n,const unsigned char*corpus,size_t len,double val_loss){
    char prompt[256]={0},safe[256],greedy_text[257],sample_text[257];
    unsigned char greedy[257],sampled[257];float probs[V];unsigned freq[V]={0};
    int rows,cols; nodelay(stdscr,FALSE);echo();curs_set(1);erase();getmaxyx(stdscr,rows,cols);
    if(rows>0)mvaddnstr(0,2,"A53Reason :: INFERENCE DIAGNOSTICS",cols>4?cols-4:1);
    if(rows>2)mvaddnstr(2,2,"Prompt: 1=computer, 2=reasoning, 3=network, 4=learning; or custom text",cols>4?cols-4:1);
    if(rows>3){move(3,2);addstr("> ");(void)getnstr(prompt,(int)sizeof(prompt)-1);}
    noecho();curs_set(0);
    if(prompt[0]&&prompt[1]=='\\0'){const char*presets[]={ "","A computer follows instructions","A useful explanation begins","A network sends data","Learning improves when" };if(prompt[0]>='1'&&prompt[0]<='4')snprintf(prompt,sizeof prompt,"%s",presets[(unsigned)(prompt[0]-'0')]);}
    if(!prompt[0])snprintf(prompt,sizeof prompt,"A computer follows instructions");
    int gn=infer_live(n,prompt,120u,0.8f,greedy,sizeof greedy,1);
    int sn=infer_live(n,prompt,120u,0.8f,sampled,sizeof sampled,0);
    next_logits(n,prompt,probs);
    for(size_t i=0;i<len;i++)freq[corpus[i]]++;
    unsigned order[8];for(unsigned i=0;i<8;i++){order[i]=i;for(unsigned j=i;j>0&&probs[order[j]]>probs[order[j-1]];j--){unsigned t=order[j];order[j]=order[j-1];order[j-1]=t;}}
    /* Insertion-sort the actual top eight indices without allocating. */
    for(unsigned i=0;i<V;i++){for(unsigned j=0;j<8;j++)if(probs[i]>probs[order[j]]){for(unsigned k=7;k>j;k--)order[k]=order[k-1];order[j]=i;break;}}
    safe_display((const unsigned char*)prompt,strlen(prompt),safe,sizeof safe);
    safe_display(greedy,gn>0?(size_t)gn:0,greedy_text,sizeof greedy_text);
    safe_display(sampled,sn>0?(size_t)sn:0,sample_text,sizeof sample_text);
    erase();getmaxyx(stdscr,rows,cols);int w=cols>4?cols-4:1;
    if(rows>0)mvaddnstr(0,2,"A53Reason :: INFERENCE DIAGNOSTICS",w);
    if(rows>2){mvprintw(2,2,"Prompt: %.220s",safe);if(val_loss>=0)mvprintw(3,2,"Validation loss: %.4f | perplexity: %.2f",val_loss,exp(fmin(val_loss,20.0)));else mvaddnstr(3,2,"Validation loss: unavailable",w);}
    if(rows>5){mvaddnstr(5,2,"Greedy (120 bytes):",w);draw_wrapped(6,2,w,rows>8?2:1,greedy_text);}
    if(rows>9){mvaddnstr(9,2,"Sampled (120 bytes, T=0.8):",w);draw_wrapped(10,2,w,rows>12?2:1,sample_text);}
    if(rows>13){mvaddnstr(13,2,"Top next-byte predictions:",w);for(unsigned i=0;i<8&&14+(int)i<rows-2;i++){unsigned k=order[i];char label[80];if(k>=32&&k<127)snprintf(label,sizeof label,"  '%c'  %.2f%%",k,100.0f*probs[k]);else snprintf(label,sizeof label,"  0x%02X  %.2f%%",k,100.0f*probs[k]);mvaddnstr(14+(int)i,2,label,w);}}
    if(rows>23){unsigned top=0;for(unsigned k=1;k<V;k++)if(freq[k]>freq[top])top=k;char fline[100];if(top>=32&&top<127)snprintf(fline,sizeof fline,"Most common corpus byte: '%c' (%u / %zu)",top,freq[top],len);else snprintf(fline,sizeof fline,"Most common corpus byte: 0x%02X (%u / %zu)",top,freq[top],len);mvaddnstr(rows-3,2,fline,w);}
    if(rows>1)mvaddnstr(rows-2,2,"Press any key to return.",w);
    refresh();(void)getch();nodelay(stdscr,TRUE);
}
/* Draw prose across terminal rows without writing past the available area.
 * Long words are split only when they exceed the full line width. */
static int draw_wrapped(int y,int x,int width,int max_lines,const char *text){
    if(!text||width<1||max_lines<1)return 0;
    char line[1024];
    if(width>(int)sizeof(line)-1)width=(int)sizeof(line)-1;
    const char *p=text;
    int used=0;
    while(*p&&used<max_lines){
        while(*p==' '||*p=='\t')p++;
        if(*p=='\n'){p++;used++;continue;}
        if(!*p)break;
        int n=0,last_space=-1;
        while(p[n]&&p[n]!='\n'&&n<width){
            if(p[n]==' ')last_space=n;
            n++;
        }
        if(p[n]&&p[n]!='\n'&&n==width&&last_space>0)n=last_space;
        if(n<=0)break;
        memcpy(line,p,(size_t)n);line[n]='\0';
        mvaddnstr(y+used,x,line,n);
        used++;
        p+=n;
        while(*p==' '||*p=='\t')p++;
        if(*p=='\n')p++;
    }
    return used;
}
static void safe_display(const unsigned char*src,size_t len,char*dst,size_t cap){
    size_t used=0;
    for(size_t i=0;i<len&&used+1<cap;i++){
        unsigned char c=src[i];
        if(c=='\n'||c=='\r'||c=='\t'||(c>=32&&c<127))dst[used++]=(char)c;
        else if(c>=128)dst[used++]=(char)c;
        else dst[used++]='.';
    }
    dst[used]='\0';
}
static void inference_ui(Net*n){
    char prompt[256]={0},shown_prompt[256],shown_output[512];
    unsigned char generated[257];
    int rows,cols;
    nodelay(stdscr,FALSE);echo();curs_set(1);
    erase();getmaxyx(stdscr,rows,cols);
    if(rows>0)mvaddnstr(0,2,"A53Reason :: LIVE INFERENCE (current training weights)",cols>4?cols-4:1);
    if(rows>2)mvaddnstr(2,2,"Enter prompt (max 255 bytes), then press Enter:",cols>4?cols-4:1);
    if(rows>3){move(3,2);clrtoeol();addstr("> ");(void)getnstr(prompt,(int)sizeof(prompt)-1);}
    noecho();curs_set(0);
    int count=infer_live(n,prompt,256u,0.8f,generated,sizeof generated,0);
    safe_display((const unsigned char*)prompt,strlen(prompt),shown_prompt,sizeof shown_prompt);
    if(count>=0)safe_display(generated,(size_t)count,shown_output,sizeof shown_output);
    else (void)snprintf(shown_output,sizeof shown_output,"Inference failed: unable to allocate working memory.");
    erase();getmaxyx(stdscr,rows,cols);
    if(rows>0)mvaddnstr(0,2,"A53Reason :: LIVE INFERENCE",cols>4?cols-4:1);
    if(rows>2){mvaddnstr(2,2,"Prompt:",cols>4?cols-4:1);draw_wrapped(3,2,cols>4?cols-4:1,rows>5?2:1,shown_prompt);}
    if(rows>5){mvaddnstr(5,2,"Completion (256 tokens max, temperature 0.8):",cols>4?cols-4:1);draw_wrapped(6,2,cols>4?cols-4:1,rows>8?rows-8:1,shown_output);}
    if(rows>1)mvaddnstr(rows-2,2,"Press any key to return to training.",cols>4?cols-4:1);
    refresh();(void)getch();nodelay(stdscr,TRUE);
}

static void draw(Net*n,double elapsed,double tps,double best,double val_loss,double progress,int paused,int overfit_state,unsigned rising,double gap,double val_delta,double train_delta,int auto_lr_active,float old_lr,unsigned auto_lr_count,const char*file,const char*ckpt,const char*out){int rows,cols;getmaxyx(stdscr,rows,cols);erase();attron(A_BOLD);mvaddnstr(0,0," A53Reason :: TINY-RNN TRAINER ",cols-1);attroff(A_BOLD);mvhline(1,0,ACS_HLINE,cols);mvprintw(2,2,"Corpus: %.100s",file);mvprintw(3,2,"%s [q]uit [space]pause [up/down] LR [i]nfer [s]ave [e]xport",paused?"PAUSED":"TRAINING");mvprintw(5,2,"Elapsed       %9.1f s",elapsed);mvprintw(6,2,"Tokens        %llu",(unsigned long long)n->tokens);mvprintw(7,2,"Updates       %llu",(unsigned long long)n->updates);mvprintw(8,2,"Throughput    %9.1f tokens/s",tps);mvprintw(9,2,"Loss / EMA    %.4f / %.4f",n->loss,n->loss_ema);mvprintw(10,2,"Best EMA      %.4f",best);if(val_loss>=0)mvprintw(11,2,"Validation    %.4f (ppl %.2f)",val_loss,exp(fmin(val_loss,20.0)));else mvprintw(11,2,"Validation    unavailable (corpus too short)");mvprintw(12,2,"Gradient L2   %.3f (clip 5)",n->grad_norm);mvprintw(13,2,"LR / shape    %.6f  hidden=%u BPTT=%u",n->lr,n->h,n->seq);double mt=total_ram_mb(),mu=used_ram_mb(),ma=available_mem_mb(),st=total_swap_mb(),su=used_swap_mb(),sf=available_swap_mb();if(mt>=0&&ma>=0)mvprintw(14,2,"RAM used/avail %.0f / %.0f of %.0f MiB",mu,ma,mt);else mvprintw(14,2,"RAM RSS/avail  %.1f / unavailable MiB",read_mem_kb("VmRSS:")/1024.0);if(st>=0&&sf>=0)mvprintw(15,2,"Swap used/free %.0f / %.0f of %.0f MiB",su,sf,st);else mvprintw(15,2,"Swap           unavailable");double cp=cpu_pressure();if(cp>=0)mvprintw(16,2,"CPU pressure   %.1f%% avg10",cp);else mvprintw(16,2,"CPU pressure   unavailable (kernel interface)");mvprintw(17,2,"Compute        fwd %.1fs / bwd %.1fs",n->forward_s,n->backward_s);int bw=cols>12?cols-12:1,fill=(int)(progress*bw);mvprintw(18,2,"Corpus pass");mvaddch(19,2,'[');for(int i=0;i<bw-2;i++)addch(i<fill?'#':'-');addch(']');if(rows>21){mvhline(20,0,ACS_HLINE,cols);mvprintw(21,2,"Checkpoint: %.45s  Export: %.45s",ckpt,out);mvaddnstr(22,2,"60 Hz display cap; training runs continuously between refreshes.",cols-4);}if(rows>24){const char*status=overfit_state==3?"OVERFIT RISK":overfit_state==2?"WATCH VALIDATION":overfit_state==1?"HEALTHY TREND":"CALIBRATING";if(val_loss>=0)mvprintw(23,2,"Overfit: %s | gap %+.3f | val %+.3f | train %+.3f",status,gap,val_delta,train_delta);else mvprintw(23,2,"Overfit: CALIBRATING | waiting for validation split");}if(rows>25&&auto_lr_active)mvprintw(24,2,"AUTO LR: REDUCED %.6f -> %.6f (total reductions: %u)",old_lr,n->lr,auto_lr_count);if(rows>26){const char*tip=overfit_state==3?"Action: LR auto-reduced. Keep validation fixed; add varied text; watch recovery.":overfit_state==2?"Action: monitor next check; persistent divergence triggers automatic LR reduction.":overfit_state==1?"Good: no sustained divergence. Keep validation fixed and continue varied training.":"Tip: validation is needed to detect overfitting; use a fixed held-out split.";char help[320];(void)snprintf(help,sizeof help,"%s\nSignal: validation rising while training EMA falls; a positive gap alone is not proof.",tip);draw_wrapped(26,2,cols>4?cols-4:1,rows-26,help);}refresh();}
int main(int argc,char**argv){const char*path=NULL,*ckpt="a53reason.ckpt",*out="model.a53r",*resume=NULL;unsigned hidden=32,seq=16;uint64_t max_updates=0,save_every=500;int autosize=0,profile=0;double memory_budget_mb=256.0;for(int i=1;i<argc;i++){if(!strcmp(argv[i],"--data")&&i+1<argc)path=argv[++i];else if(!strcmp(argv[i],"--hidden")&&i+1<argc)hidden=(unsigned)atoi(argv[++i]);else if(!strcmp(argv[i],"--seq")&&i+1<argc)seq=(unsigned)atoi(argv[++i]);else if(!strcmp(argv[i],"--updates")&&i+1<argc)max_updates=strtoull(argv[++i],NULL,10);else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc)ckpt=argv[++i];else if(!strcmp(argv[i],"--output")&&i+1<argc)out=argv[++i];else if(!strcmp(argv[i],"--resume")&&i+1<argc)resume=argv[++i];else if(!strcmp(argv[i],"--save-every")&&i+1<argc)save_every=strtoull(argv[++i],NULL,10);else if(!strcmp(argv[i],"--auto-seq"))autosize=1;else if(!strcmp(argv[i],"--memory-budget")&&i+1<argc)memory_budget_mb=strtod(argv[++i],NULL);else if(!strcmp(argv[i],"--profile"))profile=1;else if(argv[i][0]!='-'&&!path)path=argv[i];else{fprintf(stderr,"Usage: %s [corpus-file] [--data corpus] [--hidden N] [--seq N] [--auto-seq] [--memory-budget MiB] [--updates N] [--checkpoint file] [--resume file] [--save-every N] [--output model.a53r] [--profile]\n",argv[0]);return 2;}}
 if(!path){fprintf(stderr,"--data corpus.txt is required\n");return 2;}if(memory_budget_mb<64.0||memory_budget_mb>1048576.0){fprintf(stderr,"--memory-budget must be between 64 and 1048576 MiB\\n");return 2;}if(autosize){double mb=available_mem_mb(),sw=available_swap_mb();double headroom=mb-memory_budget_mb;seq=(headroom>256.0&&(sw<0||sw>128.0))?32:headroom>96.0?16:8;}FILE*f=fopen(path,"rb");if(!f){perror(path);return 1;}if(fseek(f,0,SEEK_END)){fclose(f);return 1;}long sz=ftell(f);rewind(f);if(sz<2||sz>64*1024*1024){fprintf(stderr,"Corpus must be 2 bytes to 64 MiB\n");fclose(f);return 1;}unsigned char*data=malloc((size_t)sz);if(!data){fclose(f);return 1;}size_t len=fread(data,1,(size_t)sz,f);fclose(f);size_t train_len=len,validation_len=0;const unsigned char*validation=NULL;if(len>=2u*((size_t)seq+2u)){train_len=(len*9u)/10u;if(train_len<=(size_t)seq+1u||len-train_len<=(size_t)seq){train_len=len;}else{validation=data+train_len;validation_len=len-train_len;}}if(len<=(size_t)seq){fprintf(stderr,"Corpus too short: need at least %u bytes for BPTT=%u (got %zu). Lower --seq or provide a longer corpus.\n",seq+1,seq,len);free(data);return 2;}Net net;if(alloc_net(&net,hidden,seq)){fprintf(stderr,"allocation failed\n");free(data);return 1;}if(resume&&load_checkpoint(&net,resume)){fprintf(stderr,"Cannot load checkpoint (hidden size must match)\n");free_net(&net);free(data);return 1;}double val_loss=validation?eval_loss(&net,validation,validation_len):-1.0;
 setlocale(LC_ALL,"");initscr();cbreak();noecho();keypad(stdscr,TRUE);nodelay(stdscr,TRUE);curs_set(0);signal(SIGINT,on_signal);signal(SIGTERM,on_signal);double begin=now_s(),last_draw=begin,last_adapt=begin;uint64_t last_tokens=net.tokens,adapt_tokens=net.tokens,last_adapt_update=net.updates;double tps=0,best=net.loss_ema>0?net.loss_ema:1e30,previous_tps=0,previous_val=val_loss,previous_train=net.loss_ema,val_delta=0.0,train_delta=0.0,gap=val_loss>=0?val_loss-net.loss_ema:0.0;unsigned val_rises=0,divergent_checks=0,auto_lr_count=0;int overfit_state=0,paused=0,auto_lr_active=0;float auto_lr_old=0.0f;uint64_t last_auto_lr_update=0;size_t cursor=0;uint64_t last_saved=net.updates;while(!stop_requested&&(!max_updates||net.updates<max_updates)){int key=getch();if(key=='q'||key=='Q')break;if(key==' ')paused=!paused;if(key=='i'||key=='I'){int was_paused=paused;paused=1;show_inference_diagnostics(&net,data,len,val_loss);paused=was_paused;last_draw=now_s();}if(key==KEY_UP)net.lr=fminf(net.lr*1.15f,0.05f);if(key==KEY_DOWN)net.lr=fmaxf(net.lr/1.15f,0.000001f);if(key=='s'||key=='S'){if(save_checkpoint(&net,ckpt))beep();else last_saved=net.updates;}if(key=='e'||key=='E'){if(export_model(&net,out))beep();}
  if(!paused){if(cursor+net.seq+1>=train_len)cursor=0;train_chunk(&net,data,train_len,cursor);cursor+=net.seq;if(net.loss_ema<best)best=net.loss_ema;if(validation&&net.updates%500u==0){double next_val=eval_loss(&net,validation,validation_len);if(next_val>=0){val_delta=previous_val>=0?next_val-previous_val:0.0;train_delta=net.loss_ema-previous_train;gap=next_val-net.loss_ema;if(val_delta>0.015)val_rises++;else if(val_delta< -0.015)val_rises=0;if(val_delta>0.015&&train_delta< -0.005)divergent_checks++;else if(val_delta< -0.015||train_delta>0.005)divergent_checks=0;previous_val=next_val;previous_train=net.loss_ema;val_loss=next_val;if(divergent_checks>=3&&gap>0.10)overfit_state=3;else if(divergent_checks>=1&&gap>0.03)overfit_state=2;else overfit_state=1;if(overfit_state==3&&net.updates-last_auto_lr_update>=2000u&&net.lr>0.000001f){auto_lr_old=net.lr;net.lr=fmaxf(net.lr*0.5f,0.000001f);auto_lr_count++;auto_lr_active=1;last_auto_lr_update=net.updates;divergent_checks=0;}}}if(save_every&&net.updates-last_saved>=save_every){(void)save_checkpoint(&net,ckpt);last_saved=net.updates;}}
  double now=now_s();if(now-last_adapt>2.0){double current=(double)(net.tokens-adapt_tokens)/(now-last_adapt);if(autosize&&net.updates-last_adapt_update>=256){unsigned next=net.seq;if(previous_tps>0&&current<previous_tps*0.90&&next>8)next=next>16?16:8;else if((previous_tps==0||current>previous_tps*1.05)&&next<MAX_SEQ&&available_mem_mb()>memory_budget_mb+96.0&&(available_swap_mb()<0||available_swap_mb()>128.0))next=next<16?16:32;if(next!=net.seq)(void)resize_seq(&net,next);}previous_tps=current;adapt_tokens=net.tokens;last_adapt_update=net.updates;last_adapt=now;}
  if(now-last_draw>=1.0/60.0){tps=(double)(net.tokens-last_tokens)/(now-last_draw);draw(&net,now-begin,tps,best,val_loss,(double)cursor/(double)train_len,paused,overfit_state,val_rises,gap,val_delta,train_delta,auto_lr_active,auto_lr_old,auto_lr_count,path,ckpt,out);last_tokens=net.tokens;last_draw=now;}}
 endwin();(void)save_checkpoint(&net,ckpt);(void)export_model(&net,out);fprintf(stderr,"Stopped updates=%llu tokens=%llu loss=%.5f ema=%.5f lr=%.6f seq=%u\n",(unsigned long long)net.updates,(unsigned long long)net.tokens,net.loss,net.loss_ema,net.lr,net.seq);if(profile){double total=net.forward_s+net.backward_s;fprintf(stderr,"profile: forward %.3fs (%.1f%%), backward %.3fs (%.1f%%), train-core %.3fs\n",net.forward_s,total>0?100*net.forward_s/total:0.0,net.backward_s,total>0?100*net.backward_s/total:0.0,total);}free_net(&net);free(data);return 0;}
