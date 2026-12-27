#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef A53_DIFFUSION
#define A53_DIFFUSION 0
#endif
#define V 256
#define D 32
#define CTX 48
#define LOOPS 3
#define MAGIC "A53X1"
typedef struct {char magic[8];uint32_t version,diffusion,dim,vocab;uint64_t updates;} Header;
static float E[V][D],W[V][D],B[V],mW[V][D],mB[V];
static uint32_t rng=0xA53A91u;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static float uni(void){return(float)(rnd()&0xffffffu)/16777216.0f;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec/1e9;}
static double duration_value(const char*s){char*e=NULL;double v=strtod(s,&e);if(e==s||v<0)return-1;double k=1;if(*e=='s'||*e=='S')e++;else if(*e=='m'||*e=='M'){k=60;e++;}else if(*e=='h'||*e=='H'){k=3600;e++;}if(*e||v>604800/k)return-1;return v*k;}
static void init(void){for(int i=0;i<V;i++)for(int j=0;j<D;j++){E[i][j]=(uni()-.5f)*.12f;W[i][j]=(uni()-.5f)*.08f;}}
static int save(const char*p,uint64_t u){FILE*f=fopen(p,"wb");if(!f)return-1;Header h={{0},1,A53_DIFFUSION,D,V,u};memcpy(h.magic,MAGIC,5);int ok=fwrite(&h,sizeof h,1,f)==1&&fwrite(E,sizeof E,1,f)==1&&fwrite(W,sizeof W,1,f)==1&&fwrite(B,sizeof B,1,f)==1;return fclose(f)||!ok?-1:0;}
static int load(const char*p,uint64_t*u){FILE*f=fopen(p,"rb");if(!f)return-1;Header h;int ok=fread(&h,sizeof h,1,f)==1&&!memcmp(h.magic,MAGIC,5)&&h.version==1&&h.diffusion==A53_DIFFUSION&&h.dim==D&&h.vocab==V&&fread(E,sizeof E,1,f)==1&&fread(W,sizeof W,1,f)==1&&fread(B,sizeof B,1,f)==1;fclose(f);if(ok)*u=h.updates;return ok?0:-1;}
static void softmax(float*z,float*p){float mx=z[0];for(int i=1;i<V;i++)if(z[i]>mx)mx=z[i];double s=0;for(int i=0;i<V;i++){p[i]=expf(fmaxf(-30,z[i]-mx));s+=p[i];}for(int i=0;i<V;i++)p[i]/=(float)s;}
/* Shared-weight iterative dot-product attention across a 48-byte window. */
static void encode(const unsigned char*x,int n,float*h){float q[D]={0},a[CTX];int start=n>CTX?n-CTX:0;for(int loop=0;loop<LOOPS;loop++){float scores[CTX],mx=-1e30f;int count=n-start;for(int t=0;t<count;t++){float dot=0;for(int j=0;j<D;j++)dot+=q[j]*E[x[start+t]][j];scores[t]=dot*.18f-(float)(count-1-t)*.025f;if(scores[t]>mx)mx=scores[t];}double sum=0;for(int t=0;t<count;t++){a[t]=expf(fmaxf(-20,scores[t]-mx));sum+=a[t];}for(int j=0;j<D;j++){float c=0;for(int t=0;t<count;t++)c+=a[t]*E[x[start+t]][j]/(float)sum;q[j]=tanhf(q[j]+c);}}memcpy(h,q,D*sizeof(float));}
static void masked_encode(const unsigned char*x,int n,int masked,float*h){float z[D]={0};int count=0;for(int t=0;t<n;t++)if(t!=masked){for(int j=0;j<D;j++)z[j]+=E[x[t]][j];count++;}for(int j=0;j<D;j++)h[j]=count?tanhf(z[j]/(float)count):0;}
static double train_one(const unsigned char*data,size_t len,float lr){float h[D],z[V],p[V],g[V];unsigned char ctx[CTX];int pos=(int)(rnd()%(uint32_t)(len-CTX-1))+CTX,target=data[pos];for(int i=0;i<CTX;i++)ctx[i]=data[pos-CTX+i];
#if A53_DIFFUSION
 int masked=(int)(rnd()%CTX);target=ctx[masked];ctx[masked]=0;masked_encode(ctx,CTX,masked,h);
#else
 encode(ctx,CTX,h);
#endif
 for(int v=0;v<V;v++){z[v]=B[v];for(int j=0;j<D;j++)z[v]+=W[v][j]*h[j];}softmax(z,p);double loss=-log((double)p[target]+1e-12);for(int v=0;v<V;v++){g[v]=p[v]-(v==target?1.0f:0.0f);mB[v]=.9f*mB[v]+.1f*g[v];B[v]-=lr*mB[v];for(int j=0;j<D;j++){mW[v][j]=.9f*mW[v][j]+.1f*g[v]*h[j];W[v][j]-=lr*mW[v][j];}}return loss;}
static int read_data(const char*p,unsigned char**out,size_t*n){FILE*f=fopen(p,"rb");if(!f)return-1;if(fseek(f,0,SEEK_END)){fclose(f);return-1;}long z=ftell(f);if(z<CTX+2||fseek(f,0,SEEK_SET)){fclose(f);return-1;}*out=malloc((size_t)z);if(!*out){fclose(f);return-1;}*n=fread(*out,1,(size_t)z,f);fclose(f);return*n>=CTX+2?0:-1;}
static int infer(const char*prompt,unsigned count){unsigned char ctx[CTX]={0};size_t n=strlen(prompt);if(n>CTX)n=CTX;memcpy(ctx+CTX-n,prompt+strlen(prompt)-n,n);for(unsigned s=0;s<count;s++){float h[D],z[V],p[V];if(A53_DIFFUSION)masked_encode(ctx,CTX,CTX-1,h);else encode(ctx,CTX,h);for(int v=0;v<V;v++){z[v]=B[v];for(int j=0;j<D;j++)z[v]+=W[v][j]*h[j];}softmax(z,p);float r=uni(),c=0;int pick=0;for(;pick<V-1;pick++){c+=p[pick];if(r<=c)break;}unsigned char ch=(unsigned char)pick;putchar(isprint(ch)||ch=='\n'||ch=='\t'?ch:'.');memmove(ctx,ctx+1,CTX-1);ctx[CTX-1]=ch;}putchar('\n');return 0;}
int main(int argc,char**argv){const char*data="corpus-replacement.txt",*ckpt=A53_DIFFUSION?"diffusion.a53x":"looped.a53x",*prompt="The model";uint64_t steps=20000,updates=0;double duration=0;int mode=1;for(int i=1;i<argc;i++){if(!strcmp(argv[i],"train"))mode=1;else if(!strcmp(argv[i],"infer"))mode=2;else if(!strcmp(argv[i],"bench"))mode=3;else if(!strcmp(argv[i],"--data")&&i+1<argc)data=argv[++i];else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc)ckpt=argv[++i];else if(!strcmp(argv[i],"--prompt")&&i+1<argc)prompt=argv[++i];else if(!strcmp(argv[i],"--steps")&&i+1<argc)steps=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--duration")&&i+1<argc){duration=duration_value(argv[++i]);if(duration<0){fprintf(stderr,"invalid duration (use 30s, 20m, or 2h)\\n");return 2;}}else if(!strcmp(argv[i],"--help")){puts("train|infer|bench [--data FILE] [--checkpoint FILE] [--steps N] [--duration SECONDS] [--prompt TEXT]");return 0;}else return 2;}init();if(load(ckpt,&updates))updates=0;if(mode==2)return infer(prompt,120);unsigned char*d;size_t n;if(read_data(data,&d,&n)){fprintf(stderr,"cannot read corpus %s (need >49 bytes)\n",data);return 1;}double start=now(),loss=0;uint64_t done=0;while(done<steps&&(duration==0.0||now()-start<duration)){loss+=train_one(d,n,.002f);done++;if(done%1000==0){printf("updates=%llu loss=%.4f elapsed=%.1fs\n",(unsigned long long)(updates+done),loss/1000,now()-start);loss=0;if(save(ckpt,updates+done)){perror("checkpoint");break;}}}save(ckpt,updates+done);printf("finished updates=%llu checkpoint=%s\n",(unsigned long long)(updates+done),ckpt);free(d);return 0;}
