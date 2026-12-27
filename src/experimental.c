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
#define MAGIC "A53X2"
#define ADAM_B1 .9f
#define ADAM_B2 .999f
#define ADAM_EPS 1e-8f
#define WD .0001f

typedef struct { char magic[8]; uint32_t version,diffusion,dim,vocab,context,loops; uint64_t updates; } Header;
static float E[V][D], W[V][D], B[V];
static float mE[V][D],vE[V][D],mW[V][D],vW[V][D],mB[V],vB[V];
static uint32_t rng=0xA53A91u;
static uint64_t opt_step;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static float uni(void){return(float)(rnd()&0xffffffu)/16777216.0f;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec/1e9;}
static double duration_value(const char*s){char*e=NULL;double x=strtod(s,&e),k=1;if(e==s||x<0)return-1;if(*e=='s'||*e=='S')e++;else if(*e=='m'||*e=='M'){k=60;e++;}else if(*e=='h'||*e=='H'){k=3600;e++;}if(*e||x>604800/k)return-1;return x*k;}
static void init(void){for(int i=0;i<V;i++)for(int j=0;j<D;j++){E[i][j]=(uni()-.5f)*.12f;W[i][j]=(uni()-.5f)*.08f;}}
static int save(const char*p,uint64_t u){
 FILE*f=fopen(p,"wb");if(!f)return-1;
 Header h={{0},2,A53_DIFFUSION,D,V,CTX,LOOPS,u};memcpy(h.magic,MAGIC,5);
 int ok=fwrite(&h,sizeof h,1,f)==1&&fwrite(E,sizeof E,1,f)==1&&fwrite(W,sizeof W,1,f)==1&&fwrite(B,sizeof B,1,f)==1&&fwrite(mE,sizeof mE,1,f)==1&&fwrite(vE,sizeof vE,1,f)==1&&fwrite(mW,sizeof mW,1,f)==1&&fwrite(vW,sizeof vW,1,f)==1&&fwrite(mB,sizeof mB,1,f)==1&&fwrite(vB,sizeof vB,1,f)==1&&fwrite(&opt_step,sizeof opt_step,1,f)==1;
 int bad=fclose(f);return bad||!ok?-1:0;
}
static int load(const char*p,uint64_t*u){
 FILE*f=fopen(p,"rb");if(!f)return-1;Header h;
 int ok=fread(&h,sizeof h,1,f)==1&&!memcmp(h.magic,MAGIC,5)&&h.version==2&&h.diffusion==A53_DIFFUSION&&h.dim==D&&h.vocab==V&&h.context==CTX&&h.loops==LOOPS;
 if(ok)ok=fread(E,sizeof E,1,f)==1&&fread(W,sizeof W,1,f)==1&&fread(B,sizeof B,1,f)==1&&fread(mE,sizeof mE,1,f)==1&&fread(vE,sizeof vE,1,f)==1&&fread(mW,sizeof mW,1,f)==1&&fread(vW,sizeof vW,1,f)==1&&fread(mB,sizeof mB,1,f)==1&&fread(vB,sizeof vB,1,f)==1&&fread(&opt_step,sizeof opt_step,1,f)==1;
 fclose(f);if(ok)*u=h.updates;return ok?0:-1;
}
static void softmax(float*z,float*p){float mx=z[0];for(int i=1;i<V;i++)if(z[i]>mx)mx=z[i];double s=0;for(int i=0;i<V;i++){p[i]=expf(fmaxf(-30,z[i]-mx));s+=p[i];}for(int i=0;i<V;i++)p[i]/=(float)s;}
static void adam(float*p,float*g,float*m,float*v,size_t n,float lr){
 float c1=1-powf(ADAM_B1,(float)opt_step),c2=1-powf(ADAM_B2,(float)opt_step);
 for(size_t i=0;i<n;i++){m[i]=ADAM_B1*m[i]+(1-ADAM_B1)*g[i];v[i]=ADAM_B2*v[i]+(1-ADAM_B2)*g[i]*g[i];float mh=m[i]/c1,vh=v[i]/c2;p[i]-=lr*(mh/(sqrtf(vh)+ADAM_EPS)+WD*p[i]);}
}
static float qin[LOOPS][D],qout[LOOPS][D],alpha[LOOPS][CTX],cv[LOOPS][D];
static void attention_encode(const unsigned char*x,float*h){
 float q[D]={0},scale=1.0f/sqrtf((float)D);
 for(int l=0;l<LOOPS;l++){
  memcpy(qin[l],q,sizeof q);float score[CTX],mx=-1e30f;double sum=0;
  for(int t=0;t<CTX;t++){float d=0;for(int j=0;j<D;j++)d+=q[j]*E[x[t]][j];score[t]=d*scale-(float)(CTX-1-t)*.0125f;if(score[t]>mx)mx=score[t];}
  for(int t=0;t<CTX;t++){alpha[l][t]=expf(fmaxf(-20,score[t]-mx));sum+=alpha[l][t];}
  for(int t=0;t<CTX;t++)alpha[l][t]/=(float)sum;
  for(int j=0;j<D;j++){float c=0;for(int t=0;t<CTX;t++)c+=alpha[l][t]*E[x[t]][j];cv[l][j]=c;q[j]=tanhf(q[j]+c);qout[l][j]=q[j];}
 }
 memcpy(h,q,sizeof q);
}
static void mean_encode(const unsigned char*x,const unsigned char*masked,float*h){
 float z[D]={0};int n=0;for(int t=0;t<CTX;t++)if(!masked[t]){for(int j=0;j<D;j++)z[j]+=E[x[t]][j];n++;}
 for(int j=0;j<D;j++)h[j]=n?tanhf(z[j]/(float)n):0;
}
static void output(const float*h,float*z,float*p){for(int v=0;v<V;v++){z[v]=B[v];for(int j=0;j<D;j++)z[v]+=W[v][j]*h[j];}softmax(z,p);}
static double train_looped(const unsigned char*x,int target,float lr){
 float h[D],z[V],p[V],g[V],ge[V][D]={{0}},gw[V][D],gb[V],dh[D]={0};attention_encode(x,h);output(h,z,p);
 double loss=-log((double)p[target]+1e-12);
 for(int v=0;v<V;v++){g[v]=p[v]-(v==target?1.0f:0.0f);gb[v]=g[v];for(int j=0;j<D;j++){gw[v][j]=g[v]*h[j];dh[j]+=W[v][j]*g[v];}}
 float scale=1.0f/sqrtf((float)D);
 for(int l=LOOPS-1;l>=0;l--){
  float dc[D],dq[D];for(int j=0;j<D;j++){float d=dh[j]*(1-qout[l][j]*qout[l][j]);dc[j]=d;dq[j]=d;}
  for(int t=0;t<CTX;t++){int id=x[t];float dot=0;for(int j=0;j<D;j++)dot+=dc[j]*(E[id][j]-cv[l][j]);float ds=alpha[l][t]*dot;
   for(int j=0;j<D;j++){dq[j]+=ds*E[id][j]*scale;ge[id][j]+=alpha[l][t]*dc[j]+ds*qin[l][j]*scale;}
  }
  memcpy(dh,dq,sizeof dh);
 }
 opt_step++;adam(&E[0][0],&ge[0][0],&mE[0][0],&vE[0][0],(size_t)V*D,lr);
 adam(&W[0][0],&gw[0][0],&mW[0][0],&vW[0][0],(size_t)V*D,lr);
 adam(B,gb,mB,vB,V,lr);
 return loss;
}
static double train_diffusion(const unsigned char*x,float lr){
 unsigned char mask[CTX];for(int i=0;i<CTX;i++)mask[i]=(unsigned char)(uni()<.45f);
 int at=(int)(rnd()%CTX);mask[at]=1;int target=x[at];
 float h[D],z[V],p[V],g[V],ge[V][D]={{0}},gw[V][D],gb[V],dh[D]={0};
 mean_encode(x,mask,h);output(h,z,p);double loss=-log((double)p[target]+1e-12);
 for(int v=0;v<V;v++){g[v]=p[v]-(v==target?1.0f:0.0f);gb[v]=g[v];for(int j=0;j<D;j++){gw[v][j]=g[v]*h[j];dh[j]+=W[v][j]*g[v];}}
 int n=0;for(int t=0;t<CTX;t++)if(!mask[t])n++;
 if(n)for(int t=0;t<CTX;t++)if(!mask[t]){int id=x[t];for(int j=0;j<D;j++)ge[id][j]+=dh[j]*(1-h[j]*h[j])/(float)n;}
 opt_step++;adam(&E[0][0],&ge[0][0],&mE[0][0],&vE[0][0],(size_t)V*D,lr);adam(&W[0][0],&gw[0][0],&mW[0][0],&vW[0][0],(size_t)V*D,lr);adam(B,gb,mB,vB,V,lr);return loss;
}
static int read_data(const char*p,unsigned char**out,size_t*n){FILE*f=fopen(p,"rb");if(!f)return-1;if(fseek(f,0,SEEK_END)){fclose(f);return-1;}long z=ftell(f);if(z<CTX+2||fseek(f,0,SEEK_SET)){fclose(f);return-1;}*out=malloc((size_t)z);if(!*out){fclose(f);return-1;}*n=fread(*out,1,(size_t)z,f);fclose(f);return*n>=CTX+2?0:-1;}
static double evaluate(const unsigned char*d,size_t n){
 double total=0;const int samples=128;
 for(int i=0;i<samples;i++){
  size_t pos=(size_t)CTX+((size_t)i*(n-(size_t)CTX-1))/(size_t)samples;
  unsigned char x[CTX];memcpy(x,d+pos-CTX,CTX);
  float h[D],z[V],p[V];int target;
#if A53_DIFFUSION
  unsigned char mask[CTX];for(int t=0;t<CTX;t++)mask[t]=(unsigned char)(t%3==0);
  int at=i%CTX;mask[at]=1;target=x[at];mean_encode(x,mask,h);
#else
  target=d[pos];attention_encode(x,h);
#endif
  output(h,z,p);total-=log((double)p[target]+1e-12);
 }
 return total/(double)samples;
}
static int infer_looped(const char*prompt,unsigned count){
 unsigned char ctx[CTX]={0};size_t n=strlen(prompt);if(n>CTX)n=CTX;memcpy(ctx+CTX-n,prompt+strlen(prompt)-n,n);
 for(unsigned s=0;s<count;s++){float h[D],z[V],p[V];attention_encode(ctx,h);output(h,z,p);float r=uni(),c=0;int pick=0;for(;pick<V-1;pick++){c+=p[pick];if(r<=c)break;}unsigned char ch=(unsigned char)pick;putchar(isprint(ch)||ch=='\n'||ch=='\t'?ch:'.');memmove(ctx,ctx+1,CTX-1);ctx[CTX-1]=ch;}putchar('\n');return 0;
}
static int infer_diffusion(const char*prompt,unsigned count){
 unsigned char ctx[CTX]={0},mask[CTX];size_t n=strlen(prompt);if(n>CTX)n=CTX;
 memcpy(ctx,prompt+strlen(prompt)-n,n);for(int i=0;i<CTX;i++)mask[i]=(unsigned char)(i>=(int)n);
 unsigned produced=0;
 while(produced<count){
  int at=-1;for(int i=0;i<CTX;i++)if(mask[i]){at=i;break;}
  if(at<0){memmove(ctx,ctx+1,CTX-1);memmove(mask,mask+1,CTX-1);ctx[CTX-1]=0;mask[CTX-1]=1;continue;}
  float h[D],z[V],p[V];mean_encode(ctx,mask,h);output(h,z,p);
  float r=uni(),sum=0;int pick=0;for(;pick<V-1;pick++){sum+=p[pick];if(r<=sum)break;}
  ctx[at]=(unsigned char)pick;mask[at]=0;
  putchar(isprint((unsigned char)pick)||pick=='\n'||pick=='\t'?pick:'.');produced++;
 }
 putchar('\n');return 0;
}
int main(int argc,char**argv){
 const char*data="corpus-replacement.txt",*ckpt=A53_DIFFUSION?"diffusion.a53x":"looped.a53x",*prompt="The model";
 uint64_t steps=20000,updates=0;double duration=0;int mode=1;
 for(int i=1;i<argc;i++){
  if(!strcmp(argv[i],"train")||!strcmp(argv[i],"resume"))mode=1;else if(!strcmp(argv[i],"infer"))mode=2;else if(!strcmp(argv[i],"bench"))mode=3;
  else if(!strcmp(argv[i],"--data")&&i+1<argc)data=argv[++i];else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc)ckpt=argv[++i];else if(!strcmp(argv[i],"--prompt")&&i+1<argc)prompt=argv[++i];
  else if(!strcmp(argv[i],"--steps")&&i+1<argc)steps=strtoull(argv[++i],0,10);
  else if(!strcmp(argv[i],"--duration")&&i+1<argc){duration=duration_value(argv[++i]);if(duration<0){fprintf(stderr,"invalid duration (use 30s, 20m, or 2h)\n");return 2;}}
  else if(!strcmp(argv[i],"--help")){puts("train|resume|infer|bench [--data FILE] [--checkpoint FILE] [--steps N] [--duration SECONDS] [--prompt TEXT]");return 0;}else return 2;
 }
 init();if(load(ckpt,&updates)){
  updates=0;if(mode==2){fprintf(stderr,"cannot load compatible A53X2 checkpoint %s; train this model first\n",ckpt);return 1;}
  FILE*old=fopen(ckpt,"rb");if(old){fclose(old);char backup[1024];int z=snprintf(backup,sizeof backup,"%s.v1.bak",ckpt);if(z>0&&(size_t)z<sizeof backup&&rename(ckpt,backup)==0)fprintf(stderr,"incompatible old checkpoint preserved as %s; starting fresh\n",backup);else fprintf(stderr,"warning: incompatible checkpoint; starting fresh without backup\n");}
 }
 if(mode==2)return A53_DIFFUSION?infer_diffusion(prompt,120):infer_looped(prompt,120);
 unsigned char*d;size_t n;if(read_data(data,&d,&n)){fprintf(stderr,"cannot read corpus %s (need >49 bytes)\n",data);return 1;}
 size_t train_n=n-(n/10);if(train_n<CTX+2||n-train_n<CTX+2){fprintf(stderr,"corpus needs at least 500 bytes for the 90/10 train/validation split\n");free(d);return 1;}
 double start=now(),loss=0;uint64_t done=0,report=1000;float lr=.0015f;
 while(done<steps&&(duration==0.0||now()-start<duration)){
  size_t pos=(size_t)(rnd()%(uint32_t)(train_n-CTX-1))+CTX;
  unsigned char x[CTX];memcpy(x,d+pos-CTX,CTX);
  loss+=A53_DIFFUSION?train_diffusion(x,lr):train_looped(x,d[pos],lr);done++;
  if(done%report==0){printf("updates=%llu loss=%.4f val=%.4f elapsed=%.1fs lr=%.5g\n",(unsigned long long)(updates+done),loss/(double)report,evaluate(d+train_n,n-train_n),now()-start,lr);fflush(stdout);loss=0;if(save(ckpt,updates+done)){perror("checkpoint");break;}}
 }
 if(save(ckpt,updates+done))perror("final checkpoint");
 printf("finished updates=%llu checkpoint=%s elapsed=%.1fs\n",(unsigned long long)(updates+done),ckpt,now()-start);free(d);return 0;
}
