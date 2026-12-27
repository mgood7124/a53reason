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
#define D 16
#define FF 32
#define CTX 128
#define LOOPS 3
#if A53_DIFFUSION
#define NP (V*D + CTX*D + D + 4*D*D + FF*D + FF + D*FF + D + V*D + V)
#else
#define NP (V*D + CTX*D + 4*D*D + FF*D + FF + D*FF + D + V*D + V)
#endif
#define MAXN 1600000
#if A53_DIFFUSION
#define MAGIC "A53D5"
#define CKPT_VERSION 5
#else
#define MAGIC "A53X3"
#define CKPT_VERSION 3
#endif
#define B1 .9f
#define B2 .999f
#define EPS 1e-8f
#define WD .0001f

typedef struct { float v,g,da,db; int a,b,pid; } Node;
static Node tape[MAXN]; static int nt;
static float P[NP], G[NP], M[NP], S[NP];
static float keepP[NP],keepM[NP],keepS[NP];
static uint32_t rng=0xA53A91u; static uint64_t opt_step; static float temperature=.85f; static int top_k=32;
static int offE,offPos,offMask,offQ,offK,offV,offO,offW1,offB1,offW2,offB2,offOut,offOB;
static void layout(void){int n=0;offE=n;n+=V*D;offPos=n;n+=CTX*D;
#if A53_DIFFUSION
offMask=n;n+=D;
#endif
offQ=n;n+=D*D;offK=n;n+=D*D;offV=n;n+=D*D;offO=n;n+=D*D;offW1=n;n+=FF*D;offB1=n;n+=FF;offW2=n;n+=D*FF;offB2=n;n+=D;offOut=n;n+=V*D;offOB=n;n+=V;}
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static float uni(void){return(float)(rnd()&0xffffffu)/16777216.0f;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec/1e9;}
static double duration_value(const char*s){char*e=NULL;double x=strtod(s,&e),k=1;if(e==s||x<0)return-1;if(*e=='s'||*e=='S')e++;else if(*e=='m'||*e=='M'){k=60;e++;}else if(*e=='h'||*e=='H'){k=3600;e++;}if(*e||x>604800/k)return-1;return x*k;}
static int node(float v,int a,int b,float da,float db,int pid){if(nt>=MAXN){fprintf(stderr,"autodiff tape exhausted\n");exit(3);}int i=nt++;tape[i]=(Node){v,0,da,db,a,b,pid};return i;}
static int par(int p){return node(P[p],-1,-1,0,0,p);}
static int con(float x){return node(x,-1,-1,0,0,-1);}
static int add(int a,int b){return node(tape[a].v+tape[b].v,a,b,1,1,-1);}
static int mul(int a,int b){return node(tape[a].v*tape[b].v,a,b,tape[b].v,tape[a].v,-1);}
static int scale(int a,float x){return node(tape[a].v*x,a,-1,x,0,-1);}
static int tanh_n(int a){float v=tanhf(tape[a].v);return node(v,a,-1,1-v*v,0,-1);}
static int exp_n(int a){float v=expf(fmaxf(-30.0f,fminf(30.0f,tape[a].v)));return node(v,a,-1,v,0,-1);}
static int rsqrt_n(int a){float v=1.0f/sqrtf(fmaxf(1e-6f,tape[a].v));return node(v,a,-1,-.5f*v*v*v,0,-1);}
static void backward(int loss){for(int i=0;i<nt;i++)tape[i].g=0;tape[loss].g=1;for(int i=nt-1;i>=0;i--){Node*n=&tape[i];if(n->pid>=0)G[n->pid]+=n->g;if(n->a>=0)tape[n->a].g+=n->g*n->da;if(n->b>=0)tape[n->b].g+=n->g*n->db;}}
static void init(void){layout();for(int i=0;i<NP;i++){P[i]=0;G[i]=0;M[i]=0;S[i]=0;}opt_step=0;for(int i=0;i<V*D;i++)P[offE+i]=(uni()-.5f)*.08f;for(int i=0;i<CTX*D;i++)P[offPos+i]=(uni()-.5f)*.015f;
#if A53_DIFFUSION
for(int i=0;i<D;i++)P[offMask+i]=(uni()-.5f)*.02f;
#endif
for(int i=offQ;i<offOut;i++)P[i]=(uni()-.5f)*.06f;for(int i=0;i<V*D;i++)P[offOut+i]=(uni()-.5f)*.06f;}
static int lin(int *x,int rows,int cols,int base,int row){(void)rows;int z=con(0);for(int j=0;j<cols;j++)z=add(z,mul(par(base+row*cols+j),x[j]));return z;}
static void norm(int*x,int*y){int mean=con(0);for(int j=0;j<D;j++)mean=add(mean,x[j]);mean=scale(mean,1.0f/D);int var=con(0);for(int j=0;j<D;j++){int d=add(x[j],scale(mean,-1));var=add(var,mul(d,d));}var=scale(var,1.0f/D);int inv=rsqrt_n(add(var,con(1e-5f)));for(int j=0;j<D;j++){int d=add(x[j],scale(mean,-1));y[j]=mul(d,inv);}}
static void block(int*h,const int*k,const int*v,int n,int *out){
 int q[D],scores[CTX],weights[CTX],ctx[D],tmp[D],z[D],ff[FF];
 for(int j=0;j<D;j++)q[j]=lin(h,1,D,offQ,j);
 int mx=-1;
 for(int t=0;t<n;t++){int score=con(0);for(int j=0;j<D;j++)score=add(score,mul(q[j],k[t*D+j]));scores[t]=add(scale(score,1.0f/sqrtf((float)D)),con(-.004f*(float)(n-1-t)));if(mx<0||tape[scores[t]].v>tape[scores[mx]].v)mx=t;}
 int den=con(0);float maxscore=tape[scores[mx]].v;
 for(int t=0;t<n;t++){weights[t]=exp_n(add(scores[t],con(-maxscore)));den=add(den,weights[t]);}
 int deninv=rsqrt_n(mul(den,den));
 for(int t=0;t<n;t++)weights[t]=mul(weights[t],deninv);
 for(int j=0;j<D;j++){ctx[j]=con(0);for(int t=0;t<n;t++)ctx[j]=add(ctx[j],mul(weights[t],v[t*D+j]));}
 for(int j=0;j<D;j++)tmp[j]=lin(ctx,1,D,offO,j);
 for(int j=0;j<D;j++)z[j]=add(h[j],tmp[j]);
 norm(z,out);
 for(int i=0;i<FF;i++){int a=lin(out,1,D,offW1,i);ff[i]=tanh_n(add(a,par(offB1+i)));}
 for(int j=0;j<D;j++){int a=lin(ff,1,FF,offW2,j);z[j]=add(out[j],add(a,par(offB2+j)));}
 norm(z,out);
}
static int forward(const unsigned char*x,const unsigned char*mask,int diffusion,int target,int target_pos,float *outp){
 int emb[CTX][D],h[D],keys[CTX*D],kall[CTX*D],vall[CTX*D],n=0;
 for(int t=0;t<CTX;t++)if(!mask||!mask[t]){for(int j=0;j<D;j++){int id=par(offE+(int)x[t]*D+j);emb[t][j]=add(id,par(offPos+t*D+j));keys[n*D+j]=emb[t][j];}n++;}
 if(n==0){for(int j=0;j<D;j++)keys[j]=par(offE+(int)x[CTX-1]*D+j);n=1;}
 if(diffusion){for(int j=0;j<D;j++)h[j]=add(par(offMask+j),par(offPos+target_pos*D+j));}
 else for(int j=0;j<D;j++)h[j]=emb[CTX-1][j];
 for(int t=0;t<n;t++)for(int j=0;j<D;j++){kall[t*D+j]=lin(keys+t*D,1,D,offK,j);vall[t*D+j]=lin(keys+t*D,1,D,offV,j);}
 for(int l=0;l<LOOPS;l++){int out[D];block(h,kall,vall,n,out);memcpy(h,out,sizeof h);}
 int logits[V],mx=0;for(int v=0;v<V;v++){logits[v]=add(lin(h,1,D,offOut,v),par(offOB+v));if(v==0||tape[logits[v]].v>tape[logits[mx]].v)mx=v;}
 int sum=con(0);for(int v=0;v<V;v++)sum=add(sum,exp_n(add(logits[v],con(-tape[logits[mx]].v))));
 float denom=0.0f;for(int v=0;v<V;v++)denom+=expf(fmaxf(-30.0f,tape[logits[v]].v-tape[logits[mx]].v));
 if(outp)for(int v=0;v<V;v++)outp[v]=expf(fmaxf(-30.0f,tape[logits[v]].v-tape[logits[mx]].v))/denom;
 int logsum=node(logf(fmaxf(1e-20f,tape[sum].v)),sum,-1,1.0f/fmaxf(1e-20f,tape[sum].v),0,-1);
 int lse=add(con(tape[logits[mx]].v),logsum);
 return add(lse,scale(logits[target],-1));
}
static void adam(uint64_t step,float lr){double normg=0;for(int i=0;i<NP;i++)normg+=(double)G[i]*G[i];float clip=normg>25.0?5.0f/(float)sqrt(normg):1.0f;float c1=1-powf(B1,(float)step),c2=1-powf(B2,(float)step);for(int i=0;i<NP;i++){float g=G[i]*clip;M[i]=B1*M[i]+(1-B1)*g;S[i]=B2*S[i]+(1-B2)*g*g;float mh=M[i]/c1,vh=S[i]/c2;P[i]-=lr*(mh/(sqrtf(vh)+EPS)+WD*P[i]);G[i]=0;}}
static int save(const char*p,uint64_t updates){FILE*f=fopen(p,"wb");if(!f)return-1;char magic[8]={0};memcpy(magic,MAGIC,5);uint32_t meta[6]={CKPT_VERSION,A53_DIFFUSION,D,V,CTX,LOOPS};int ok=fwrite(magic,8,1,f)==1&&fwrite(meta,sizeof meta,1,f)==1&&fwrite(&updates,sizeof updates,1,f)==1&&fwrite(&opt_step,sizeof opt_step,1,f)==1&&fwrite(P,sizeof P,1,f)==1&&fwrite(M,sizeof M,1,f)==1&&fwrite(S,sizeof S,1,f)==1;int e=fclose(f);return ok&&!e?0:-1;}
static int load(const char*p,uint64_t*u){FILE*f=fopen(p,"rb");if(!f)return-1;char magic[8];uint32_t m[6];uint64_t step;int ok=fread(magic,8,1,f)==1&&!memcmp(magic,MAGIC,5)&&fread(m,sizeof m,1,f)==1&&m[0]==CKPT_VERSION&&m[1]==A53_DIFFUSION&&m[2]==D&&m[3]==V&&m[4]==CTX&&m[5]==LOOPS&&fread(u,sizeof *u,1,f)==1&&fread(&step,sizeof step,1,f)==1&&fread(P,sizeof P,1,f)==1&&fread(M,sizeof M,1,f)==1&&fread(S,sizeof S,1,f)==1;fclose(f);if(ok)opt_step=step;return ok?0:-1;}
static int corpus(const char*p,unsigned char**d,size_t*n){FILE*f=fopen(p,"rb");if(!f)return-1;if(fseek(f,0,SEEK_END)){fclose(f);return-1;}long z=ftell(f);if(z<CTX+2||fseek(f,0,SEEK_SET)){fclose(f);return-1;}*d=malloc((size_t)z);if(!*d){fclose(f);return-1;}*n=fread(*d,1,(size_t)z,f);fclose(f);return*n>=CTX+2?0:-1;}
static double evaluate(const unsigned char*d,size_t n){double total=0;int count=0;for(int i=0;i<64;i++){size_t pos=CTX+(size_t)i*(n-CTX-1)/64;unsigned char x[CTX];
#if A53_DIFFUSION
 unsigned char mask[CTX]={0};
#endif
 memcpy(x,d+pos-CTX,CTX);
#if A53_DIFFUSION
 int start=(i*17)%(CTX-4);for(int t=0;t<4;t++)mask[start+t]=1;for(int t=0;t<4;t++){int at=start+t;nt=0;int loss=forward(x,mask,1,x[at],at,NULL);total+=tape[loss].v;count++;}
#else
 nt=0;int loss=forward(x,NULL,0,d[pos],CTX-1,NULL);total+=tape[loss].v;count++;
#endif
 }return total/(double)count;}
static int sample(const float*p,const unsigned char*history,int hn){float q[V],chosen[V];int ids[V],k=top_k;if(k<1)k=1;if(k>V)k=V;float temp=temperature<.05f?.05f:temperature;for(int i=0;i<V;i++){float z=fmaxf(p[i],1e-12f);if(history)for(int j=hn-1;j>=0&&j>=hn-32;j--)if(history[j]==(unsigned char)i){z/=1.15f;break;}q[i]=powf(z,1.0f/temp);}float total=0;for(int a=0;a<k;a++){int best=-1;for(int i=0;i<V;i++)if(q[i]>0&&(best<0||q[i]>q[best]))best=i;if(best<0)break;ids[a]=best;chosen[a]=q[best];total+=chosen[a];q[best]=0;}if(total<=0)return ids[0];float r=uni()*total;for(int a=0;a<k;a++){int id=ids[a];r-=chosen[a];if(r<=0)return id;}return ids[0];}
static void infer(const char*prompt,int diffusion){
 unsigned char x[CTX]={0},mask[CTX]={0};size_t n=strlen(prompt);if(n>CTX)n=CTX;
 if(diffusion){
  memcpy(x,prompt,n);for(int i=(int)n;i<CTX;i++)mask[i]=1;
  for(int step=0;step<120;step++){
   int at=-1;for(int i=0;i<CTX;i++)if(mask[i]){at=i;break;}
   if(at<0){memmove(x,x+1,CTX-1);memmove(mask,mask+1,CTX-1);x[CTX-1]=0;mask[CTX-1]=1;at=CTX-1;}
   nt=0;float p[V];(void)forward(x,mask,1,0,at,p);int pick=sample(p,x+CTX-32,32);
   x[at]=(unsigned char)pick;mask[at]=0;
   putchar(isprint((unsigned char)pick)||pick==' '||pick=='\n'?pick:'.');
  }
 }else{
  memcpy(x+CTX-n,prompt+strlen(prompt)-n,n);
  for(int step=0;step<120;step++){
   nt=0;float p[V];(void)forward(x,NULL,0,0,CTX-1,p);int pick=sample(p,x+CTX-32,32);
   putchar(isprint((unsigned char)pick)||pick==' '||pick=='\n'?pick:'.');
   memmove(x,x+1,CTX-1);x[CTX-1]=(unsigned char)pick;
  }
 }
 putchar('\n');
}
int main(int argc,char**argv){const char*data="corpus-replacement.txt",*validation=NULL,*ckpt=A53_DIFFUSION?"diffusion-v5.a53x":"looped-v3.a53x",*prompt="The model";uint64_t steps=20000,updates=0;double duration=0;int infer_mode=0;
 for(int i=1;i<argc;i++){if(!strcmp(argv[i],"infer"))infer_mode=1;else if(!strcmp(argv[i],"train")||!strcmp(argv[i],"resume"))infer_mode=0;else if(!strcmp(argv[i],"--data")&&i+1<argc)data=argv[++i];else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc)ckpt=argv[++i];else if(!strcmp(argv[i],"--validation")&&i+1<argc)validation=argv[++i];else if(!strcmp(argv[i],"--prompt")&&i+1<argc)prompt=argv[++i];else if(!strcmp(argv[i],"--steps")&&i+1<argc)steps=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--duration")&&i+1<argc){duration=duration_value(argv[++i]);if(duration<0)return 2;}else if(!strcmp(argv[i],"--temperature")&&i+1<argc){temperature=strtof(argv[++i],0);if(temperature<=0)return 2;}else if(!strcmp(argv[i],"--top-k")&&i+1<argc){top_k=atoi(argv[++i]);if(top_k<1||top_k>V)return 2;}else if(!strcmp(argv[i],"--help")){puts("train|resume|infer [--data FILE] [--validation FILE] [--checkpoint FILE] [--steps N] [--duration 30m] [--temperature F] [--top-k N] [--prompt TEXT]");return 0;}else return 2;}
 layout();init();if(infer_mode){static char bestname[1200];int bz=snprintf(bestname,sizeof bestname,"%s.best",ckpt);if(bz>0&&(size_t)bz<sizeof bestname){FILE*bf=fopen(bestname,"rb");if(bf){fclose(bf);ckpt=bestname;}}}if(load(ckpt,&updates)){init();updates=0;if(infer_mode){fprintf(stderr,"no compatible A53D5/A53X3 checkpoint: %s\n",ckpt);return 1;}FILE*f=fopen(ckpt,"rb");if(f){fclose(f);char b[1024];snprintf(b,sizeof b,"%s.incompatible.bak",ckpt);if(rename(ckpt,b)==0)fprintf(stderr,"preserved previous checkpoint as %s\n",b);}}
 if(infer_mode){infer(prompt,A53_DIFFUSION);return 0;}unsigned char*d,*vd=NULL;size_t n,vn=0;if(corpus(data,&d,&n)){fprintf(stderr,"cannot read training corpus %s (need at least %d bytes)\n",data,CTX+2);return 1;}size_t tn=validation?n:n-n/10;const unsigned char*valid;if(validation){if(corpus(validation,&vd,&vn)){fprintf(stderr,"cannot read validation corpus %s (need at least %d bytes)\n",validation,CTX+2);free(d);return 1;}valid=vd;}else{if(n-tn<CTX+2){fprintf(stderr,"corpus needs at least %d bytes\n",CTX*2+4);free(d);return 1;}valid=d+tn;vn=n-tn;}if(tn<CTX+2||vn<CTX+2){fprintf(stderr,"training and validation corpora must each contain at least %d bytes\n",CTX+2);free(vd);free(d);return 1;}
 char bestpath[1200];int bpz=snprintf(bestpath,sizeof bestpath,"%s.best",ckpt);if(bpz<0||(size_t)bpz>=sizeof bestpath){fprintf(stderr,"checkpoint path too long\n");free(d);return 2;}
 uint64_t saved_updates=updates,saved_step=opt_step;memcpy(keepP,P,sizeof P);memcpy(keepM,M,sizeof M);memcpy(keepS,S,sizeof S);
 double best=evaluate(valid,vn);
 if(load(bestpath,&saved_updates)==0)best=evaluate(valid,vn);
 memcpy(P,keepP,sizeof P);memcpy(M,keepM,sizeof M);memcpy(S,keepS,sizeof S);opt_step=saved_step;
 double start=now(),sum=0;uint64_t done=0;while(done<steps&&(duration==0||now()-start<duration)){size_t pos=CTX+(size_t)(rnd()%(uint32_t)(tn-CTX-1));unsigned char x[CTX];
#if A53_DIFFUSION
 unsigned char mask[CTX]={0};
#endif
 memcpy(x,d+pos-CTX,CTX);double lv=0;
#if A53_DIFFUSION
 int span=1+(int)(done/1000);if(span>8)span=8;int begin=(int)(rnd()%(uint32_t)(CTX-span+1));for(int t=0;t<span;t++)mask[begin+t]=1;int targets=span<4?span:4;for(int q=0;q<targets;q++){int at=begin+(q*span)/targets;nt=0;int loss=forward(x,mask,1,x[at],at,NULL);lv+=tape[loss].v;backward(loss);}lv/=(double)targets;
#else
 nt=0;int loss=forward(x,NULL,0,d[pos],CTX-1,NULL);lv=tape[loss].v;backward(loss);
#endif
 opt_step++;float lr=.0007f*(float)(1.0/(1.0+.00002*(double)done));adam(opt_step,lr);sum+=lv;done++;if(done%500==0){double val=evaluate(valid,vn);printf("updates=%llu loss=%.4f val=%.4f best=%.4f elapsed=%.1fs lr=%.6g tape=%d\n",(unsigned long long)(updates+done),sum/500,val,best,now()-start,lr,nt);fflush(stdout);sum=0;if(val<best){best=val;if(save(bestpath,updates+done))perror("best checkpoint");else printf("  new best validation checkpoint: %s\n",bestpath);}if(save(ckpt,updates+done))perror("checkpoint");}}
 save(ckpt,updates+done);printf("finished updates=%llu checkpoint=%s elapsed=%.1fs\n",(unsigned long long)(updates+done),ckpt,now()-start);free(vd);free(d);return 0;}
