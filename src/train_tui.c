#define _POSIX_C_SOURCE 200809L
#include "a53r.h"
#include "optimizer.h"
#include <curses.h>
#include <locale.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>

#define V 256
#define MAX_H 128
#define MAX_SEQ 32
#define FPS_NS 16666667L
#define MAX_GOALS 8
#define GOAL_TITLE 64
#define GOAL_DESC 192
typedef struct { uint64_t updates; double validation_target; char title[GOAL_TITLE], description[GOAL_DESC]; } TrainingGoal;
static unsigned goal_streak[MAX_GOALS];
static unsigned char goal_done[MAX_GOALS];
#define GOAL_CONFIRMATIONS 3u
typedef struct { uint64_t checkpoint_every; double target_validation; unsigned count; TrainingGoal goals[MAX_GOALS]; } GoalConfig;
static char *trim_text(char*s){while(*s&&isspace((unsigned char)*s))s++;char*e=s+strlen(s);while(e>s&&isspace((unsigned char)e[-1]))*--e='\0';return s;}
static void default_goals(GoalConfig*g){
 memset(g,0,sizeof(*g));memset(goal_streak,0,sizeof goal_streak);memset(goal_done,0,sizeof goal_done);g->checkpoint_every=500;g->target_validation=3.0002;g->count=5;
 g->goals[0].updates=5000;g->goals[0].validation_target=3.10;snprintf(g->goals[0].title,GOAL_TITLE,"Establish useful sequence learning");snprintf(g->goals[0].description,GOAL_DESC,"Reach validation loss 3.10 or lower for three consecutive checks. Update count is a checkpoint, not completion.");
 g->goals[1].updates=10000;g->goals[1].validation_target=3.07;snprintf(g->goals[1].title,GOAL_TITLE,"Improve generalization");snprintf(g->goals[1].description,GOAL_DESC,"Reach validation loss 3.07 or lower for three consecutive checks. Watch for validation deterioration.");
 g->goals[2].updates=20000;g->goals[2].validation_target=3.04;snprintf(g->goals[2].title,GOAL_TITLE,"Close the baseline gap");snprintf(g->goals[2].description,GOAL_DESC,"Reach validation loss 3.04 or lower for three consecutive checks. Keep the validation split fixed.");
 g->goals[3].updates=30000;g->goals[3].validation_target=3.02;snprintf(g->goals[3].title,GOAL_TITLE,"Approach the unigram baseline");snprintf(g->goals[3].description,GOAL_DESC,"Reach validation loss 3.02 or lower for three consecutive checks. This is a stretch objective, not a deadline.");
 g->goals[4].updates=50000;g->goals[4].validation_target=3.00;snprintf(g->goals[4].title,GOAL_TITLE,"Beat the unigram baseline");snprintf(g->goals[4].description,GOAL_DESC,"Reach validation loss 3.00 or lower for three consecutive checks. Compare against a correctly measured unigram baseline.");
}
static int load_goal_config(const char*path,GoalConfig*g){
 default_goals(g);FILE*f=fopen(path,"r");if(!f)return errno==ENOENT?0:-1;char line[512];
 while(fgets(line,sizeof line,f)){char*p=trim_text(line);if(!*p||*p=='#')continue;char*eq=strchr(p,'=');if(!eq)continue;*eq='\0';char*k=trim_text(p),*v=trim_text(eq+1);
  if(!strcmp(k,"checkpoint_every")){char*e=NULL;unsigned long long x=strtoull(v,&e,10);if(e!=v&&!*trim_text(e))g->checkpoint_every=(uint64_t)x;}
  else if(!strcmp(k,"target_validation")){char*e=NULL;double x=strtod(v,&e);if(e!=v&&!*trim_text(e)&&isfinite(x)&&x>0)g->target_validation=x;}
  else{unsigned idx=0;char field[32]={0};if(sscanf(k,"goal%u.%31s",&idx,field)==2&&idx>0&&idx<=MAX_GOALS){TrainingGoal*t=&g->goals[idx-1];
   if(!strcmp(field,"updates")){char*e=NULL;unsigned long long x=strtoull(v,&e,10);if(e!=v&&!*trim_text(e)){t->updates=(uint64_t)x;if(idx>g->count)g->count=idx;}}
   else if(!strcmp(field,"validation")){char*e=NULL;double x=strtod(v,&e);if(e!=v&&!*trim_text(e)&&isfinite(x)&&x>0){t->validation_target=x;if(idx>g->count)g->count=idx;}}
   else if(!strcmp(field,"title")){snprintf(t->title,sizeof t->title,"%s",v);if(idx>g->count)g->count=idx;}
   else if(!strcmp(field,"description")){snprintf(t->description,sizeof t->description,"%s",v);if(idx>g->count)g->count=idx;}
  }}
 }
 fclose(f);for(unsigned i=0;i<g->count;i++){if(!g->goals[i].updates)g->goals[i].updates=(uint64_t)(i+1u)*5000u;if(!(g->goals[i].validation_target>0.0))g->goals[i].validation_target=g->target_validation+(double)(g->count-i-1u)*0.02;if(!g->goals[i].title[0])snprintf(g->goals[i].title,GOAL_TITLE,"Training milestone %u",i+1u);if(!g->goals[i].description[0])snprintf(g->goals[i].description,GOAL_DESC,"Continue monitoring training and validation loss.");}return 0;
}
static unsigned current_goal(const GoalConfig*g,uint64_t updates){(void)updates;for(unsigned i=0;i<g->count;i++)if(!goal_done[i])return i;return g->count;}
typedef struct {
    unsigned h, seq;
    float lr;
    float *E,*Wx,*Wh,*Wo,*bh,*bo;
    float *gE,*gWx,*gWh,*gWo,*gbh,*gbo;
    float *state,*pre,*prob,*dh,*dhprev,*dpre,*carry;
    uint64_t tokens,updates;
    double loss,loss_ema,grad_norm,forward_s,backward_s;
    double grad_E_norm,grad_Wx_norm,grad_Wh_norm,grad_Wo_norm,grad_bias_norm;
    A53Optimizer optimizer;
} Net;
static volatile sig_atomic_t stop_requested=0;
static void on_signal(int sig){(void)sig;stop_requested=1;}
static uint32_t rng=0xA53A11u;
static float rnd(void){rng=rng*1664525u+1013904223u;return ((float)((rng>>8)&0xffffffu)/8388608.0f)-1.0f;}
static float clampf(float x,float a,float b){return x<a?a:(x>b?b:x);}
static void format_u64(char *out,size_t cap,uint64_t value){
    char digits[32];
    int n=snprintf(digits,sizeof digits,"%llu",(unsigned long long)value);
    if(n<0||cap==0){if(cap)out[0]=0;return;}
    size_t len=(size_t)n,commas=len?(len-1u)/3u:0u;
    if(len+commas+1u>cap){out[0]=0;return;}
    size_t si=len,di=len+commas;out[di]=0;unsigned group=0;
    while(si){out[--di]=digits[--si];if(++group==3u&&si){out[--di]=',';group=0;}}
}
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static double parse_duration_seconds(const char *text){
    if(!text||!*text)return -1.0;
    errno=0;char *end=NULL;double value=strtod(text,&end);
    if(errno||end==text||!isfinite(value)||value<=0.0)return -1.0;
    double scale=1.0;
    if(*end=='s'||*end=='S')end++;
    else if(*end=='m'||*end=='M'){scale=60.0;end++;}
    else if(*end=='h'||*end=='H'){scale=3600.0;end++;}
    if(*end||value>604800.0/scale)return -1.0;
    return value*scale;
}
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
    n->h=h;n->lr=0.001f;
    size_t hh=(size_t)h*h,vh=(size_t)V*h;
#define A(x,c) n->x=calloc((c),sizeof(float));if(!n->x)return -1
    A(E,vh);A(Wx,hh);A(Wh,hh);A(Wo,vh);A(bh,h);A(bo,V);
    A(gE,vh);A(gWx,hh);A(gWh,hh);A(gWo,vh);A(gbh,h);A(gbo,V);
    A(dhprev,h);A(dpre,h);A(carry,h);
#undef A
    if(resize_seq(n,seq))return -1;
    if(a53_optimizer_init(&n->optimizer,A53_OPT_ADAMW,params_count(h)))return -1;
    for(size_t i=0;i<vh;i++){n->E[i]=rnd()*0.06f;n->Wo[i]=rnd()*0.04f;}
    for(size_t i=0;i<hh;i++)n->Wx[i]=rnd()*0.06f;
    /* Orthogonal recurrent initialization preserves signal across BPTT windows. */
    for(unsigned r=0;r<h;r++){
        float *row=n->Wh+(size_t)r*h;
        for(unsigned c=0;c<h;c++)row[c]=rnd();
        for(unsigned prev=0;prev<r;prev++){
            const float *basis=n->Wh+(size_t)prev*h;
            double dot=0.0;
            for(unsigned c=0;c<h;c++)dot+=(double)row[c]*basis[c];
            for(unsigned c=0;c<h;c++)row[c]-=(float)dot*basis[c];
        }
        double norm2=0.0;
        for(unsigned c=0;c<h;c++)norm2+=(double)row[c]*row[c];
        double inv=norm2>1.0e-12?0.9/sqrt(norm2):0.0;
        if(inv==0.0){for(unsigned c=0;c<h;c++)row[c]=r==c?0.9f:0.0f;}
        else for(unsigned c=0;c<h;c++)row[c]=(float)((double)row[c]*inv);
    }
    return 0;
}
static void free_net(Net*n){
#define F(x) free(n->x)
    F(E);F(Wx);F(Wh);F(Wo);F(bh);F(bo);F(gE);F(gWx);F(gWh);F(gWo);F(gbh);F(gbo);F(state);F(pre);F(prob);F(dh);F(dhprev);F(dpre);F(carry);a53_optimizer_free(&n->optimizer);
#undef F
}
static void zero_grads(Net*n){size_t h=n->h,vh=(size_t)V*h,hh=h*h;
#define Z(x,c) memset(n->x,0,(c)*sizeof(float))
    Z(gE,vh);Z(gWx,hh);Z(gWh,hh);Z(gWo,vh);Z(gbh,h);Z(gbo,V);
#undef Z
}
static void train_chunk(Net*n,const unsigned char*data,size_t len,size_t start){
    unsigned h=n->h,steps=n->seq;if(start+steps>=len)return;zero_grads(n);
    memcpy(n->state,n->carry,(size_t)h*sizeof(float));memset(n->dh,0,(size_t)(steps+1)*h*sizeof(float));
    double loss=0.0,tf=now_s();
    for(unsigned t=0;t<steps;t++){
        unsigned x=data[start+t],target=data[start+t+1];float*s=n->state+(size_t)t*h,*sn=n->state+(size_t)(t+1)*h,*p=n->pre+(size_t)(t+1)*h,*pr=n->prob+(size_t)t*V;const float*e=n->E+(size_t)x*h;
        for(unsigned i=0;i<h;i++){float z=n->bh[i];for(unsigned j=0;j<h;j++)z+=n->Wh[(size_t)i*h+j]*s[j];for(unsigned j=0;j<h;j++)z+=n->Wx[(size_t)i*h+j]*e[j];p[i]=z;sn[i]=tanhf(z);}
        float mx=-1e30f;for(unsigned k=0;k<V;k++){float z=n->bo[k];const float*w=n->Wo+(size_t)k*h;for(unsigned j=0;j<h;j++)z+=w[j]*sn[j];pr[k]=z;if(z>mx)mx=z;}
        double sum=0;for(unsigned k=0;k<V;k++){pr[k]=expf(clampf(pr[k]-mx,-40,0));sum+=pr[k];}for(unsigned k=0;k<V;k++)pr[k]=(float)(pr[k]/sum);
        loss-=log((double)pr[target]+1e-12);
        for(unsigned k=0;k<V;k++){float dz=pr[k]-(k==target?1.0f:0.0f);n->gbo[k]+=dz;float*gw=n->gWo+(size_t)k*h;for(unsigned j=0;j<h;j++)gw[j]+=dz*sn[j];float*dh=n->dh+(size_t)(t+1)*h;for(unsigned j=0;j<h;j++)dh[j]+=n->Wo[(size_t)k*h+j]*dz;}
    }
    memcpy(n->carry,n->state+(size_t)steps*h,(size_t)h*sizeof(float));
    n->forward_s+=now_s()-tf;double tb=now_s();
    for(int ti=(int)steps-1;ti>=0;ti--){unsigned t=(unsigned)ti,x=data[start+t];float*s=n->state+(size_t)t*h,*sn=n->state+(size_t)(t+1)*h,*dh=n->dh+(size_t)(t+1)*h;
        for(unsigned j=0;j<h;j++)n->dpre[j]=dh[j]*(1.0f-sn[j]*sn[j]);float*ge=n->gE+(size_t)x*h;
        for(unsigned i=0;i<h;i++){float dz=n->dpre[i];n->gbh[i]+=dz;for(unsigned j=0;j<h;j++){n->gWh[(size_t)i*h+j]+=dz*s[j];n->gWx[(size_t)i*h+j]+=dz*n->E[(size_t)x*h+j];ge[j]+=n->Wx[(size_t)i*h+j]*dz;n->dhprev[j]+=n->Wh[(size_t)i*h+j]*dz;}}
        float*prev=n->dh+(size_t)t*h;for(unsigned j=0;j<h;j++){prev[j]+=n->dhprev[j];n->dhprev[j]=0;}
    }
    n->backward_s+=now_s()-tb;double norm2=0;size_t hh=(size_t)h*h,vh=(size_t)V*h;
#define NORM(g,c,dst) do{double qsum=0.0;for(size_t q=0;q<(c);q++)qsum+=(double)n->g[q]*n->g[q];(dst)=sqrt(qsum);norm2+=qsum;}while(0)
    NORM(gE,vh,n->grad_E_norm);NORM(gWx,hh,n->grad_Wx_norm);
    NORM(gWh,hh,n->grad_Wh_norm);NORM(gWo,vh,n->grad_Wo_norm);
    {double qsum=0.0;for(unsigned q=0;q<h;q++)qsum+=(double)n->gbh[q]*n->gbh[q];for(unsigned q=0;q<V;q++)qsum+=(double)n->gbo[q]*n->gbo[q];n->grad_bias_norm=sqrt(qsum);norm2+=qsum;}
#undef NORM
    n->grad_norm=sqrt(norm2);
    float *mutable_params[]={n->E,n->Wx,n->Wh,n->Wo,n->bh,n->bo};
    const float *grads[]={n->gE,n->gWx,n->gWh,n->gWo,n->gbh,n->gbo};
    const size_t counts[]={vh,hh,hh,vh,h,V};
    if(a53_optimizer_step(&n->optimizer,mutable_params,grads,counts,n->lr,
                          n->grad_norm>5.0?5.0/(n->grad_norm*(double)steps):1.0/(double)steps)) {
        n->lr=fmaxf(n->lr*0.5f,0.000001f);
    }
    n->loss=loss/(double)steps;n->loss_ema=n->updates?0.96*n->loss_ema+0.04*n->loss:n->loss;n->tokens+=steps;n->updates++;
}

typedef struct {char magic[8];uint32_t version,h,vocab,opt_type;uint64_t tokens,updates,opt_step,opt_count;float lr;double loss_ema;} CheckHeader;
static int atomic_write(const char*path,const void*data,size_t bytes){char tmp[1024];if(snprintf(tmp,sizeof tmp,"%s.tmp.%ld",path,(long)getpid())>=(int)sizeof tmp)return -1;int fd=open(tmp,O_WRONLY|O_CREAT|O_TRUNC,0600);if(fd<0)return -1;const char*p=data;size_t left=bytes;while(left){ssize_t n=write(fd,p,left);if(n<=0){close(fd);unlink(tmp);return -1;}p+=n;left-=(size_t)n;}int ok=fsync(fd)==0&&close(fd)==0&&rename(tmp,path)==0;if(!ok)unlink(tmp);return ok?0:-1;}
static int save_checkpoint(Net*n,const char*path){
    size_t count=params_count(n->h),state_count=a53_optimizer_state_count(&n->optimizer);
    size_t bytes=sizeof(CheckHeader)+(count+state_count)*sizeof(float);
    unsigned char*buf=malloc(bytes);if(!buf)return -1;
    CheckHeader h={{0},2,n->h,V,(uint32_t)n->optimizer.type,n->tokens,n->updates,
                   n->optimizer.step,(uint64_t)count,n->lr,n->loss_ema};
    memcpy(h.magic,"A53CKP1",7);memcpy(buf,&h,sizeof h);
    float*dst=(float*)(buf+sizeof h);size_t vh=(size_t)V*n->h,hh=(size_t)n->h*n->h;
    const float*src[]={n->E,n->Wx,n->Wh,n->Wo,n->bh,n->bo};
    size_t cnt[]={vh,hh,hh,vh,n->h,V};
    for(int i=0;i<6;i++){memcpy(dst,src[i],cnt[i]*sizeof(float));dst+=cnt[i];}
    if(a53_optimizer_export(&n->optimizer,dst,state_count)){free(buf);return -1;}
    int r=atomic_write(path,buf,bytes);free(buf);return r;
}
static int goal_checkpoint_path(const char*base,const TrainingGoal*g,unsigned index,char*out,size_t cap){
    char stem[512];snprintf(stem,sizeof stem,"%s",base);
    char*slash=strrchr(stem,'/');char*dot=strrchr(slash?slash+1:stem,'.');
    if(dot)*dot='\0';
    char slug[80];size_t j=0;
    for(const unsigned char*p=(const unsigned char*)g->title;*p&&j<sizeof slug-1;p++){
        if(isalnum(*p))slug[j++]=(char)tolower(*p);
        else if(j&&slug[j-1]!='-')slug[j++]='-';
    }
    while(j&&slug[j-1]=='-')j--;
    if(!j){memcpy(slug,"milestone",9);j=9;}slug[j]='\0';
    int n=snprintf(out,cap,"%s.goal-%02u-%s-%llu.ckpt",stem,index+1u,slug,(unsigned long long)g->updates);
    return n>0&&(size_t)n<cap?0:-1;
}
static int save_goal_checkpoint(Net*n,const char*base,const TrainingGoal*g,unsigned index){
    char path[PATH_MAX];
    if(goal_checkpoint_path(base,g,index,path,sizeof path))return -1;
    return save_checkpoint(n,path);
}

static void goal_log_text(char*out,size_t cap,const char*in){
    size_t j=0;if(!cap)return;
    for(const unsigned char*p=(const unsigned char*)(in?in:"");*p&&j+1<cap;p++)
        out[j]=(*p=='\t'||*p=='\r'||*p=='\n')?' ': (char)*p, j++;
    out[j]='\0';
}
static int append_goal_log(const char*path,const char*event,const GoalConfig*g,
                           unsigned index,Net*n,const char*corpus,const char*ckpt,
                           double elapsed,double best,double validation){
    FILE*f=fopen(path,"a+");if(!f)return -1;
    if(fseek(f,0,SEEK_END)!=0){fclose(f);return -1;}
    long size=ftell(f);if(size==0)
        fprintf(f,"timestamp\tevent\tgoal_index\tgoal_title\tgoal_description\tgoal_updates\tactual_updates\ttokens\ttrain_loss\ttrain_ema\tbest_ema\tvalidation_loss\tvalidation_target\tvalidation_gap\tlearning_rate\tgradient_l2\telapsed_seconds\tcorpus\trolling_checkpoint\tgoal_checkpoint\n");
    time_t now=time(NULL);struct tm tmv;char stamp[40]="unknown";
    if(localtime_r(&now,&tmv))strftime(stamp,sizeof stamp,"%Y-%m-%dT%H:%M:%S%z",&tmv);
    char title[GOAL_TITLE*2],desc[GOAL_DESC*2],corpus_safe[512],ckpt_safe[512],goal_ckpt[768]="";
    const TrainingGoal*goal=index<g->count?&g->goals[index]:NULL;
    goal_log_text(title,sizeof title,goal?goal->title:"");
    goal_log_text(desc,sizeof desc,goal?goal->description:"");
    goal_log_text(corpus_safe,sizeof corpus_safe,corpus);
    goal_log_text(ckpt_safe,sizeof ckpt_safe,ckpt);
    if(goal) (void)goal_checkpoint_path(ckpt,goal,index,goal_ckpt,sizeof goal_ckpt);
    int has_metrics = strcmp(event,"RUN_START") != 0;
    double logged_best = best >= 1.0e20 ? -1.0 : best;
    fprintf(f,"%s\t%s\t%u\t%s\t%s\t%llu\t%llu\t%llu\t%.8f\t%.8f\t%.8f\t%.8f\t%.8f\t%.8f\t%.8g\t%.8f\t%.3f\t%s\t%s\t%s\n",
        stamp,event,goal?index+1u:0u,title,desc,(unsigned long long)(goal?goal->updates:0),
        (unsigned long long)n->updates,(unsigned long long)n->tokens,
        has_metrics?n->loss:-1.0,has_metrics?n->loss_ema:-1.0,has_metrics?logged_best:-1.0,
        validation,g->target_validation,
        has_metrics&&validation>=0?validation-n->loss_ema:-1.0,
        n->lr,has_metrics?n->grad_norm:-1.0,elapsed,corpus_safe,ckpt_safe,goal_ckpt);
    /* The configuration is immutable for this run: record it once, at startup.
     * Keep the same 20-column schema; metric columns are empty for config rows. */
    if(strcmp(event,"RUN_START")==0){
        for(unsigned i=0;i<g->count;i++){
            char t[GOAL_TITLE*2],d[GOAL_DESC*2];
            goal_log_text(t,sizeof t,g->goals[i].title);
            goal_log_text(d,sizeof d,g->goals[i].description);
            fprintf(f,"%s\tGOAL_CONFIG\t%u\t%s\t%s\t%llu\t\t\t\t\t\t\t%.8f\t\t\t\t\t%s\t%s\t\n",
                stamp,i+1u,t,d,(unsigned long long)g->goals[i].updates,
                g->goals[i].validation_target,corpus_safe,ckpt_safe);
        }
    }
    int failed=ferror(f);if(fflush(f)!=0)failed=1;if(fclose(f)!=0)failed=1;return failed?-1:0;
}


typedef struct {char magic[8];uint32_t version,h,vocab;uint64_t tokens,updates;float lr;double loss_ema;} LegacyCheckHeader;
static int load_checkpoint(Net*n,const char*path){
    FILE*f=fopen(path,"rb");if(!f)return -1;
    char magic[8];uint32_t version;
    if(fread(magic,1,sizeof magic,f)!=sizeof magic||fread(&version,sizeof version,1,f)!=1||
       memcmp(magic,"A53CKP1",7)||(version!=1&&version!=2)){fclose(f);return -1;}
    rewind(f);
    uint64_t tokens=0,updates=0,opt_step=0,opt_count=0;float lr=0.0f;double ema=0.0;
    if(version==1){
        LegacyCheckHeader old;
        if(fread(&old,sizeof old,1,f)!=1||old.h!=n->h||old.vocab!=V){fclose(f);return -1;}
        tokens=old.tokens;updates=old.updates;lr=old.lr;ema=old.loss_ema;
    }else{
        CheckHeader h;
        if(fread(&h,sizeof h,1,f)!=1||h.h!=n->h||h.vocab!=V||
           h.opt_type!=(uint32_t)n->optimizer.type||h.opt_count!=(uint64_t)params_count(n->h)){
            fclose(f);return -1;
        }
        tokens=h.tokens;updates=h.updates;lr=h.lr;ema=h.loss_ema;opt_step=h.opt_step;opt_count=h.opt_count;
    }
    size_t vh=(size_t)V*n->h,hh=(size_t)n->h*n->h,count=params_count(n->h);
    float*dst[]={n->E,n->Wx,n->Wh,n->Wo,n->bh,n->bo};size_t cnt[]={vh,hh,hh,vh,n->h,V};
    for(int i=0;i<6;i++)if(fread(dst[i],sizeof(float),cnt[i],f)!=cnt[i]){fclose(f);return -1;}
    if(version==2){
        size_t state_count=a53_optimizer_state_count(&n->optimizer);
        if(opt_count!=count){fclose(f);return -1;}
        float*state=malloc(state_count*sizeof(float));if(!state){fclose(f);return -1;}
        int bad=fread(state,sizeof(float),state_count,f)!=state_count||
                a53_optimizer_import(&n->optimizer,state,state_count,opt_step);
        free(state);if(bad){fclose(f);return -1;}
    }
    int extra=fgetc(f);fclose(f);if(extra!=EOF)return -1;
    n->tokens=tokens;n->updates=updates;n->lr=lr;n->loss_ema=ema;return 0;
}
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

/* Keep validation checks responsive on low-power devices. Evaluate up to
 * 256 target bytes, spread across the held-out split. Each sampled window * starts with a zero recurrent state, matching the trainer's truncated
 * sequence boundaries. The result is a stable estimate, not a full pass. */
/* Bounded, evenly distributed validation; runtime does not scale with corpus size. */
static double eval_loss(Net*n,const unsigned char*data,size_t len){
 if(!n||!data||len<2)return -1.0;
 const size_t max_samples=65536u;size_t available=len-1u;
 size_t samples=available<max_samples?available:max_samples;
 size_t windows=(samples+(size_t)n->seq-1u)/(size_t)n->seq;if(!windows)windows=1;
 float*mem=calloc((size_t)2*n->h+V,sizeof(float));if(!mem)return -1.0;
 float*state=mem,*next=state+n->h,*logits=next+n->h;double loss=0.0;size_t count=0;
 for(size_t w=0;w<windows;w++){
  size_t begin=(w*available)/windows,end=((w+1u)*available)/windows;
  if(end>begin+(size_t)n->seq)end=begin+(size_t)n->seq;
  for(size_t t=begin;t<end;t++){
   unsigned x=data[t],target=data[t+1u];const float*e=n->E+(size_t)x*n->h;
   for(unsigned i=0;i<n->h;i++){float z=n->bh[i];for(unsigned j=0;j<n->h;j++)z+=n->Wx[(size_t)i*n->h+j]*e[j]+n->Wh[(size_t)i*n->h+j]*state[j];next[i]=tanhf(z);}
   float mx=-1.0e30f;for(unsigned k=0;k<V;k++){float z=n->bo[k];for(unsigned j=0;j<n->h;j++)z+=n->Wo[(size_t)k*n->h+j]*next[j];logits[k]=z;if(z>mx)mx=z;}
   double sum=0.0;for(unsigned k=0;k<V;k++)sum+=exp((double)(logits[k]-mx));
   loss+=(double)(mx-logits[target])+log(sum);memcpy(state,next,(size_t)n->h*sizeof(float));count++;
  }
 }
 free(mem);return count?loss/(double)count:-1.0;
}
typedef struct{Net net;const unsigned char*data;size_t len;double train_ema;}EvalJob;
static pthread_mutex_t eval_mutex=PTHREAD_MUTEX_INITIALIZER;
static int eval_running=0,eval_ready=0;
static double eval_result=-1.0,eval_train_ema=0.0;
static void free_eval_job(EvalJob*j){free(j->net.E);free(j->net.Wx);free(j->net.Wh);free(j->net.Wo);free(j->net.bh);free(j->net.bo);free(j);}
static void*eval_worker(void*arg){
 EvalJob*j=(EvalJob*)arg;double result=eval_loss(&j->net,j->data,j->len);
 pthread_mutex_lock(&eval_mutex);eval_result=result;eval_train_ema=j->train_ema;eval_ready=1;eval_running=0;pthread_mutex_unlock(&eval_mutex);
 free_eval_job(j);return NULL;
}
static int start_validation(Net*n,const unsigned char*data,size_t len){
 pthread_mutex_lock(&eval_mutex);if(eval_running||eval_ready){pthread_mutex_unlock(&eval_mutex);return 0;}eval_running=1;pthread_mutex_unlock(&eval_mutex);
 EvalJob*j=calloc(1,sizeof(*j));if(!j)goto fail;j->net.h=n->h;j->net.seq=n->seq;j->data=data;j->len=len;j->train_ema=n->loss_ema;
 size_t vh=(size_t)V*n->h,hh=(size_t)n->h*n->h;
 #define SNAP(field,count) do{j->net.field=malloc((count)*sizeof(float));if(!j->net.field){free_eval_job(j);goto fail;}memcpy(j->net.field,n->field,(count)*sizeof(float));}while(0)
 SNAP(E,vh);SNAP(Wx,hh);SNAP(Wh,hh);SNAP(Wo,vh);SNAP(bh,n->h);SNAP(bo,V);
 #undef SNAP
 pthread_t thread;if(pthread_create(&thread,NULL,eval_worker,j)!=0){free_eval_job(j);goto fail;}(void)pthread_detach(thread);return 1;
fail:pthread_mutex_lock(&eval_mutex);eval_running=0;pthread_mutex_unlock(&eval_mutex);return -1;
}
static int take_validation(double*r,double*t){
 pthread_mutex_lock(&eval_mutex);int ready=eval_ready;if(ready){*r=eval_result;*t=eval_train_ema;eval_ready=0;}pthread_mutex_unlock(&eval_mutex);return ready;
}
static int validation_busy(void){pthread_mutex_lock(&eval_mutex);int busy=eval_running;pthread_mutex_unlock(&eval_mutex);return busy;}
static uint32_t infer_rng=0x91A53B7Du;
/* Top-k + nucleus sampling with a short-window repetition penalty.  This is
 * diagnostic decoding only; it never changes training or validation loss. */
static unsigned infer_sample_filtered(const float *logits,unsigned n,float temperature,
                                      const unsigned char *history,size_t history_len){
    unsigned order[V];
    for(unsigned i=0;i<n;i++)order[i]=i;
    for(unsigned i=0;i<n;i++)for(unsigned j=i+1;j<n;j++)
        if(logits[order[j]]>logits[order[i]]){unsigned t=order[i];order[i]=order[j];order[j]=t;}
    unsigned keep=n<32u?n:32u;
    float adjusted[V];double weights[V],total=0.0;
    for(unsigned i=0;i<keep;i++){
        unsigned token=order[i],repeats=0;
        size_t window=history_len<16u?history_len:16u;
        for(size_t j=history_len-window;j<history_len;j++)
            if(history[j]==token)repeats++;
        adjusted[i]=logits[token]-0.45f*(float)repeats;
    }
    float mx=adjusted[0];
    for(unsigned i=1;i<keep;i++)if(adjusted[i]>mx)mx=adjusted[i];
    for(unsigned i=0;i<keep;i++){weights[i]=exp((double)(adjusted[i]-mx)/temperature);total+=weights[i];}
    double cutoff=0.92*total,acc=0.0;unsigned nucleus=keep;
    for(unsigned i=0;i<keep;i++){acc+=weights[i];if(acc>=cutoff){nucleus=i+1u;break;}}
    total=0.0;for(unsigned i=0;i<nucleus;i++)total+=weights[i];
    infer_rng^=infer_rng<<13;infer_rng^=infer_rng>>17;infer_rng^=infer_rng<<5;
    double pick=((double)infer_rng/4294967296.0)*total;
    for(unsigned i=0;i<nucleus;i++){pick-=weights[i];if(pick<=0.0)return order[i];}
    return order[nucleus-1u];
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
        /* This trainer uses a byte vocabulary, but diagnostics are text-oriented.
         * Exclude NUL, terminal controls, and non-ASCII bytes from generated text. */
        for(unsigned k=0;k<V;k++)
            if(greedy==1&&!((k>=32u&&k<=126u)))logits[k]=-1.0e30f;
            else if(greedy==0&&!((k>=32u&&k<=126u)||k==10u))logits[k]=-1.0e30f;
        unsigned token;
        if(greedy){
            token=greedy==1?32u:0u;
            unsigned first=greedy==1?33u:1u;
            unsigned last=greedy==1?126u:V-1u;
            for(unsigned k=first;k<=last;k++)if(logits[k]>logits[token])token=k;
        }else token=infer_sample_filtered(logits,V,temperature,out,used);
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
static void safe_display(const unsigned char*src,size_t len,char*dst,size_t cap);
static void safe_display_generated(const unsigned char*src,size_t len,char*dst,size_t cap);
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

static double unigram_validation_loss(const unsigned char *train,size_t train_len,
                                      const unsigned char *valid,size_t valid_len){
    uint64_t counts[V]={0},total=0;
    if(!train||!valid||train_len==0||valid_len<2)return -1.0;
    for(size_t i=0;i<train_len;i++)counts[train[i]]++;
    total=(uint64_t)train_len;
    double denom=(double)total+(double)V,loss=0.0;
    for(size_t i=1;i<valid_len;i++){
        double p=((double)counts[valid[i]]+1.0)/denom;
        loss-=log(p);
    }
    return loss/(double)(valid_len-1u);
}
static void prompt_state(Net*n,const char*prompt,float*state){
    unsigned h=n->h;float*next=calloc(h,sizeof(float));
    memset(state,0,(size_t)h*sizeof(float));
    if(!next)return;
    const unsigned char*p=(const unsigned char*)prompt;
    while(*p){
        unsigned x=*p++;const float*e=n->E+(size_t)x*h;
        for(unsigned i=0;i<h;i++){float z=n->bh[i];for(unsigned j=0;j<h;j++)z+=n->Wx[(size_t)i*h+j]*e[j]+n->Wh[(size_t)i*h+j]*state[j];next[i]=tanhf(z);}
        memcpy(state,next,(size_t)h*sizeof(float));
    }
    free(next);
}
static void context_sensitivity(Net*n,const char*prompt,double*mean_tv,
                                unsigned*distinct_top,double*state_delta,
                                double*state_rms){
    const char*fixed[]={""," ","e","z","aaaaaaaa","zzzzzzzz",
                        "The answer is","The question is"};
    float states[9][MAX_H],distributions[9][V];unsigned top[9]={0};
    prompt_state(n,prompt,states[0]);next_logits(n,prompt,distributions[0]);
    for(unsigned i=0;i<8;i++){
        prompt_state(n,fixed[i],states[i+1]);
        next_logits(n,fixed[i],distributions[i+1]);
    }
    double tvsum=0.0,dsum=0.0,rms=0.0;unsigned pairs=0,unique=0;
    for(unsigned i=0;i<9;i++){
        double q=0.0;for(unsigned j=0;j<n->h;j++)q+=(double)states[i][j]*states[i][j];
        rms+=sqrt(q/(double)n->h);
        for(unsigned k=1;k<V;k++)if(distributions[i][k]>distributions[i][top[i]])top[i]=k;        for(unsigned j=0;j<i;j++){
            double tv=0.0,d=0.0;
            for(unsigned k=0;k<V;k++)tv+=fabs((double)distributions[i][k]-distributions[j][k]);
            for(unsigned k=0;k<n->h;k++){double z=(double)states[i][k]-states[j][k];d+=z*z;}
            tvsum+=0.5*tv;dsum+=sqrt(d/(double)n->h);pairs++;
        }
    }
    for(unsigned i=0;i<9;i++){int seen=0;for(unsigned j=0;j<i;j++)if(top[j]==top[i])seen=1;if(!seen)unique++;}
    *mean_tv=pairs?tvsum/(double)pairs:0.0;
    *state_delta=pairs?dsum/(double)pairs:0.0;
    *state_rms=rms/9.0;
    *distinct_top=unique;
}
static void generated_stats(const unsigned char *p,size_t n,unsigned *unique,double *spaces,unsigned *longest){
    unsigned seen[256]={0},run=0,best=0,prev=256;
    for(size_t i=0;i<n;i++){
        seen[p[i]]=1;
        if((unsigned)p[i]==prev)run++;else{prev=p[i];run=1;}
        if(run>best)best=run;
    }
    *unique=0;for(unsigned i=0;i<V;i++)*unique+=seen[i]!=0;
    unsigned count=0;for(size_t i=0;i<n;i++)if(p[i]==' ')count++;
    *spaces=n?100.0*(double)count/(double)n:0.0;*longest=best;
}
static void show_inference_diagnostics(Net*n,const unsigned char*corpus,size_t len,const unsigned char*valid,size_t valid_len,double val_loss,const char*ckpt){
    char prompt[256]={0},safe[256],greedy_text[512],printable_text[512],sample_text[512],command[32];
    char updates_text[32],tokens_text[32],corpus_text[32];
    format_u64(updates_text,sizeof updates_text,n->updates);
    format_u64(tokens_text,sizeof tokens_text,n->tokens);
    format_u64(corpus_text,sizeof corpus_text,(uint64_t)len);
    unsigned char greedy[257],printable[257],sampled[257];float probs[V];unsigned freq[V]={0};
    int rows,cols;nodelay(stdscr,FALSE);echo();curs_set(1);erase();getmaxyx(stdscr,rows,cols);
    if(rows>0)mvaddnstr(0,2,"A53Reason :: INFERENCE DIAGNOSTICS",cols>4?cols-4:1);
    if(rows>2)mvaddnstr(2,2,"Prompt: 1=computer, 2=reasoning, 3=network, 4=learning; or custom text",cols>4?cols-4:1);
    if(rows>3){move(3,2);addstr("> ");(void)getnstr(prompt,(int)sizeof(prompt)-1);}
    noecho();curs_set(0);
    if(strcmp(prompt,"/q")==0){nodelay(stdscr,TRUE);return;}
    if(strcmp(prompt,"/s")==0){if(save_checkpoint(n,ckpt)==0)snprintf(prompt,sizeof prompt,"A computer follows instructions");else beep();}
    if(prompt[0]&&prompt[1]=='\0'){const char*presets[]={"","A computer follows instructions","A useful explanation begins","A network sends data","Learning improves when"};if(prompt[0]>='1'&&prompt[0]<='4')snprintf(prompt,sizeof prompt,"%s",presets[(unsigned)(prompt[0]-'0')]);}
    if(!prompt[0])snprintf(prompt,sizeof prompt,"A computer follows instructions");
    int gn=infer_live(n,prompt,120u,0.8f,greedy,sizeof greedy,2);
    int pn=infer_live(n,prompt,120u,0.8f,printable,sizeof printable,1);
    int sn=infer_live(n,prompt,120u,0.8f,sampled,sizeof sampled,0);
    next_logits(n,prompt,probs);
    double baseline_loss=unigram_validation_loss(corpus,valid?((size_t)(valid-corpus)):len,valid,valid_len);
    double context_tv=0.0,state_delta=0.0,state_rms=0.0;unsigned context_tops=0;
    context_sensitivity(n,prompt,&context_tv,&context_tops,&state_delta,&state_rms);
    for(size_t i=0;i<len;i++)freq[corpus[i]]++;
    unsigned order[V];for(unsigned i=0;i<V;i++)order[i]=i;
    for(unsigned i=0;i<8;i++)for(unsigned j=i+1;j<V;j++)if(probs[order[j]]>probs[order[i]]){unsigned t=order[i];order[i]=order[j];order[j]=t;}
    double entropy=0.0;
    for(unsigned i=0;i<V;i++)if(probs[i]>0.0f)entropy-=(double)probs[i]*(log((double)probs[i])/log(2.0));
    unsigned gu=0,gl=0,pu=0,pl=0,su=0,sl=0;double gs=0.0,ps=0.0,ss=0.0;
    generated_stats(greedy,gn>0?(size_t)gn:0,&gu,&gs,&gl);
    generated_stats(printable,pn>0?(size_t)pn:0,&pu,&ps,&pl);
    generated_stats(sampled,sn>0?(size_t)sn:0,&su,&ss,&sl);
    safe_display((const unsigned char*)prompt,strlen(prompt),safe,sizeof safe);
    safe_display_generated(greedy,gn>0?(size_t)gn:0,greedy_text,sizeof greedy_text);
    safe_display_generated(printable,pn>0?(size_t)pn:0,printable_text,sizeof printable_text);
    safe_display_generated(sampled,sn>0?(size_t)sn:0,sample_text,sizeof sample_text);
    erase();getmaxyx(stdscr,rows,cols);int w=cols>4?cols-4:1;
    if(rows>0)mvaddnstr(0,2,"A53Reason :: INFERENCE DIAGNOSTICS",w);
    if(rows>1)mvprintw(1,2,"Updates %s | tokens %s | hidden %u | BPTT %u",updates_text,tokens_text,n->h,n->seq);
    if(rows>2)mvprintw(2,2,"Prompt: %.220s",safe);
    if(rows>3){
        if(val_loss>=0)mvprintw(3,2,"Train EMA %.4f | validation %.4f | ppl %.2f | gap %+.4f",n->loss_ema,val_loss,exp(fmin(val_loss,20.0)),val_loss-n->loss_ema);
        else mvprintw(3,2,"Train EMA %.4f | validation unavailable",n->loss_ema);
    }
    if(rows>4)mvprintw(4,2,"Optimizer: %s | LR %.6g | loss %.4f | grad %.3f",a53_optimizer_name(n->optimizer.type),n->lr,n->loss,n->grad_norm);
    if(rows>5)mvprintw(5,2,"Corpus: %s bytes | decoding: top-k 32 / nucleus 0.92 / repeat penalty",corpus_text);
    if(rows>6){mvaddnstr(6,2,"Greedy unrestricted:",w);draw_wrapped(7,2,w,1,greedy_text);}
    if(rows>8){mvaddnstr(8,2,"Greedy printable:",w);draw_wrapped(9,2,w,1,printable_text);}
    if(rows>10){mvaddnstr(10,2,"Sampled (T=0.8):",w);draw_wrapped(11,2,w,1,sample_text);}
    if(rows>13)mvprintw(13,2,"Diversity U/P/S: %u / %u / %u bytes",gu,pu,su);
    if(rows>14)mvprintw(14,2,"Space %% U/P/S: %.1f / %.1f / %.1f | max run: %u / %u / %u",gs,ps,ss,gl,pl,sl);
    if(rows>15)mvprintw(15,2,"Validation baseline: unigram %.4f | RNN %.4f | gain %+.4f",baseline_loss,val_loss,baseline_loss-val_loss);
    if(rows>16)mvprintw(16,2,"Context probes: TV %.4f | top-1 %u/9 | state delta %.4f",context_tv,context_tops,state_delta);
    if(rows>17)mvprintw(17,2,"Hidden state RMS %.4f | entropy %.2f bits | top-1 %.2f%%",state_rms,entropy,100.0*probs[order[0]]);
    if(rows>18)mvprintw(18,2,"Grad norms E %.3g Wx %.3g Wh %.3g Wo %.3g bias %.3g",n->grad_E_norm,n->grad_Wx_norm,n->grad_Wh_norm,n->grad_Wo_norm,n->grad_bias_norm);
    if(rows>20){
        mvaddnstr(20,2,"Top next-byte predictions:",w);
        unsigned limit=rows>31?8u:rows>26?5u:3u;
        for(unsigned i=0;i<limit&&21+(int)i<rows-5;i++){unsigned k=order[i];char label[80];if(k>=32&&k<127)snprintf(label,sizeof label,"  '%c'  %.2f%%",k,100.0f*probs[k]);else snprintf(label,sizeof label,"  0x%02X  %.2f%%",k,100.0f*probs[k]);mvaddnstr(21+(int)i,2,label,w);}
    }
    if(rows>29){
        unsigned fo[V];for(unsigned i=0;i<V;i++)fo[i]=i;
        for(unsigned i=0;i<5;i++)for(unsigned j=i+1;j<V;j++)if(freq[fo[j]]>freq[fo[i]]){unsigned t=fo[i];fo[i]=fo[j];fo[j]=t;}
        char line[256]="Corpus byte frequency:";size_t used=strlen(line);
        for(unsigned i=0;i<5;i++){unsigned k=fo[i];int z;if(k==32)z=snprintf(line+used,sizeof(line)-used," space %.1f%%",len?100.0*(double)freq[k]/(double)len:0.0);else if(k>=33&&k<127)z=snprintf(line+used,sizeof(line)-used," '%c' %.1f%%",k,len?100.0*(double)freq[k]/(double)len:0.0);else z=snprintf(line+used,sizeof(line)-used," 0x%02X %.1f%%",k,len?100.0*(double)freq[k]/(double)len:0.0);if(z<0||(size_t)z>=sizeof(line)-used)break;used+=(size_t)z;}
        mvaddnstr(rows-4,2,line,w);
    }
    if(rows>1)mvaddnstr(rows-2,2,"/s + Enter save checkpoint | /q + Enter return",w);
    refresh();
    for(;;){
        command[0]='\0';echo();curs_set(1);
        if(rows>0){move(rows-1,2);clrtoeol();addstr("> ");(void)getnstr(command,(int)sizeof(command)-1);}
        noecho();curs_set(0);
        if(strcmp(command,"/q")==0)break;
        if(strcmp(command,"/s")==0){if(save_checkpoint(n,ckpt)==0){move(rows-1,2);clrtoeol();mvaddnstr(rows-1,2,"Checkpoint saved.",w);refresh();}else{beep();move(rows-1,2);clrtoeol();mvaddnstr(rows-1,2,"Checkpoint save failed.",w);refresh();}}
    }
    nodelay(stdscr,TRUE);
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
/* Render generated spaces visibly so repeated greedy spaces cannot masquerade
 * as an empty result in the terminal diagnostics. */
static void safe_display_generated(const unsigned char*src,size_t len,char*dst,size_t cap){
    size_t used=0;
    for(size_t i=0;i<len&&used+1<cap;i++){
        unsigned char c=src[i];
        if(c==' '){
            if(used+2>=cap)break;
            dst[used++]=(char)0xC2;
            dst[used++]=(char)0xB7;
        }else if(c=='\n'||c=='\r'||c=='\t'||(c>=32&&c<127)){
            dst[used++]=(char)c;
        }else if(c>=128){
            dst[used++]=(char)c;
        }else{
            dst[used++]='.';
        }
    }
    dst[used]='\0';
}
static WINDOW *trainer_pad=NULL;
static int trainer_pad_cols=0;
static int trainer_scroll=0;
static void draw(Net*n,double elapsed,double tps,double best,double val_loss,double progress,
                 int paused,int overfit_state,double gap,double val_delta,double train_delta,
                 int auto_lr_active,float old_lr,unsigned auto_lr_count,
                 const GoalConfig*goals,uint64_t save_every,const char*goal_path,int save_error,int goal_save_error,unsigned goal_saved_index,const char*goal_log_path,int goal_log_error,
                 const char*file,const char*ckpt,const char*out){
    int rows,cols;
    char tokens_text[32],updates_text[32];
    format_u64(tokens_text,sizeof tokens_text,n->tokens);
    format_u64(updates_text,sizeof updates_text,n->updates);
    getmaxyx(stdscr,rows,cols);
    if(rows<1||cols<1)return;
    if(!trainer_pad||trainer_pad_cols!=cols){
        if(trainer_pad)delwin(trainer_pad);
        trainer_pad=newpad(46,cols);
        trainer_pad_cols=cols;
        trainer_scroll=0;
    }    if(!trainer_pad)return;
    werase(trainer_pad);
    int w=cols>4?cols-4:1;
#define P(y,...) mvwprintw(trainer_pad,(y),2,__VA_ARGS__)
#define T(y,str) mvwaddnstr(trainer_pad,(y),2,(str),w)
    wattron(trainer_pad,A_BOLD);
    mvwaddnstr(trainer_pad,0,0," A53Reason :: TINY-RNN TRAINER ",cols>1?cols-1:1);
    wattroff(trainer_pad,A_BOLD);
    mvwhline(trainer_pad,1,0,ACS_HLINE,cols);
    P(2,"Corpus: %.100s",file);
    P(3,"%s [q]uit [space]pause [up/down] LR [i]nfer [s]ave [e]xport",paused?"PAUSED":"TRAINING");
    P(5,"Elapsed       %9.1f s",elapsed);
    P(6,"Tokens        %s",tokens_text);
    P(7,"Updates       %s",updates_text);
    P(8,"Throughput    %9.1f tokens/s",tps);
    P(9,"Loss / EMA    %.4f / %.4f",n->loss,n->loss_ema);
    P(10,"Best EMA      %.4f",best);
    if(val_loss>=0)P(11,"Validation    %.4f (ppl %.2f)",val_loss,exp(fmin(val_loss,20.0)));
    else T(11,"Validation    unavailable (corpus too short)");
    P(12,"Gradient L2   %.3f (clip 5)",n->grad_norm);
    P(13,"LR / shape    %.6f  hidden=%u BPTT=%u",n->lr,n->h,n->seq);
    P(25,"Optimizer: %s (CPU)",a53_optimizer_name(n->optimizer.type));
    double mt=total_ram_mb(),mu=used_ram_mb(),ma=available_mem_mb();
    double st=total_swap_mb(),su=used_swap_mb(),sf=available_swap_mb();
    if(mt>=0&&ma>=0)P(14,"RAM used/avail %.0f / %.0f of %.0f MiB",mu,ma,mt);
    else P(14,"RAM RSS/avail  %.1f / unavailable MiB",read_mem_kb("VmRSS:")/1024.0);
    if(st>=0&&sf>=0)P(15,"Swap used/free %.0f / %.0f of %.0f MiB",su,sf,st);
    else T(15,"Swap           unavailable");
    double cp=cpu_pressure();
    if(cp>=0)P(16,"CPU pressure   %.1f%% avg10",cp);
    else T(16,"CPU pressure   unavailable (kernel interface)");
    P(17,"Compute        fwd %.1fs / bwd %.1fs",n->forward_s,n->backward_s);
    int bw=cols>12?cols-12:1;
    int fill=(int)(progress*(double)bw);
    T(18,"Corpus pass");
    mvwaddch(trainer_pad,19,2,'[');
    for(int i=0;i<bw-2&&i<cols-4;i++)mvwaddch(trainer_pad,19,3+i,i<fill?'#':'-');
    if(cols>4)mvwaddch(trainer_pad,19,cols-3,']');
    mvwhline(trainer_pad,20,0,ACS_HLINE,cols);
    P(21,"Checkpoint: %.45s  Export: %.45s",ckpt,out);
    T(22,"60 Hz display cap; training runs continuously between refreshes.");
    const char*status=overfit_state==3?"OVERFIT RISK":overfit_state==2?"WATCH VALIDATION":overfit_state==1?"HEALTHY TREND":"CALIBRATING";
    if(val_loss>=0)P(23,"Overfit: %s | gap %+.3f | val %+.3f | train %+.3f",status,gap,val_delta,train_delta);
    else T(23,"Overfit: CALIBRATING | waiting for validation split");
    if(auto_lr_active)P(24,"AUTO LR: REDUCED %.6f -> %.6f (total reductions: %u)",old_lr,n->lr,auto_lr_count);
    const char*tip=overfit_state==3?"Action: LR auto-reduced. Keep validation fixed; add varied text; watch recovery."
        :overfit_state==2?"Action: monitor next check; persistent divergence triggers automatic LR reduction."
        :overfit_state==1?"Good: no sustained divergence. Keep validation fixed and continue varied training."
        :"Tip: validation is needed to detect overfitting; use a fixed held-out split.";
    T(26,tip);
    T(27,"Signal: validation rising while training EMA falls; a positive gap alone is not proof.");
    unsigned gi=current_goal(goals,n->updates);
    if(gi<goals->count){
        P(29,"GOAL %u/%u: %s",gi+1u,goals->count,goals->goals[gi].title);
        const char*desc=goals->goals[gi].description;size_t dlen=strlen(desc),cut=(size_t)w;
        if(cut>dlen)cut=dlen;
        if(cut<dlen){size_t split=cut;while(split>0&&desc[split]!=' ')split--;if(split>0)cut=split;}
        mvwaddnstr(trainer_pad,30,2,desc,(int)cut);
        size_t offset=cut;while(desc[offset]==' ')offset++;
        if(offset<dlen)mvwaddnstr(trainer_pad,31,2,desc+offset,w);
        P(32,"Target: val <= %.4f | confirmations %u/%u",goals->goals[gi].validation_target,goal_streak[gi],GOAL_CONFIRMATIONS);
    }else{T(29,"ALL VALIDATION OBJECTIVES COMPLETE.");P(30,"All targets held for %u consecutive validation checks.",GOAL_CONFIRMATIONS);}
    if(save_every)P(33,"Auto-checkpoint: every %llu updates -> %.45s",(unsigned long long)save_every,ckpt);else T(33,"Auto-checkpoint: disabled (manual save with s)");
    if(save_error)T(34,"WARNING: checkpoint save failed; check storage and permissions.");else if(save_every)T(34,"Checkpoint status: automatic saves enabled; final save on exit.");else T(34,"Checkpoint status: manual saves only; final save on exit.");
    P(35,"Overall challenge: validation below %.4f nats/byte",goals->target_validation);
    P(36,"Goal checkpoints: %s.goal-NN-title-updates.ckpt",ckpt);if(goal_save_error)T(37,"WARNING: goal checkpoint failed; check storage/permissions.");else if(goal_saved_index)P(37,"Last goal checkpoint saved: %u",goal_saved_index);else T(37,"Goal checkpoint: waiting for next milestone.");P(38,"Goal config: %.60s",goal_path);P(39,"Goal history log: %.55s%s",goal_log_path,goal_log_error?" (WRITE ERROR)":"");T(40,"Mouse wheel: scroll | Up/Down: learning rate | q: quit");
#undef P
#undef T
    int max_scroll=46-rows;
    if(max_scroll<0)max_scroll=0;
    if(trainer_scroll>max_scroll)trainer_scroll=max_scroll;
    if(trainer_scroll<0)trainer_scroll=0;
    int bottom=rows-1;
    if(bottom<0)bottom=0;
    if(bottom>45)bottom=45;
    prefresh(trainer_pad,trainer_scroll,0,0,0,bottom,cols-1);
}
int main(int argc,char**argv){const char*path=NULL,*ckpt="a53reason.ckpt",*out="model.a53r",*resume=NULL,*goal_path=".goal",*optimizer_name="adamw";unsigned hidden=64,seq=32;uint64_t max_updates=0,save_every=500;double duration_seconds=0.0;int autosize=0,profile=0,save_every_set=0,lr_set=0;float requested_lr=0.0f;double memory_budget_mb=256.0;for(int i=1;i<argc;i++){if(!strcmp(argv[i],"--data")&&i+1<argc)path=argv[++i];else if(!strcmp(argv[i],"--hidden")&&i+1<argc)hidden=(unsigned)atoi(argv[++i]);else if(!strcmp(argv[i],"--seq")&&i+1<argc)seq=(unsigned)atoi(argv[++i]);else if(!strcmp(argv[i],"--updates")&&i+1<argc)max_updates=strtoull(argv[++i],NULL,10);else if(!strcmp(argv[i],"--duration")&&i+1<argc){duration_seconds=parse_duration_seconds(argv[++i]);if(duration_seconds<=0.0){fprintf(stderr,"--duration expects a positive number of seconds, or a value ending in s, m, or h (maximum 7 days)\\n");return 2;}}else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc)ckpt=argv[++i];else if(!strcmp(argv[i],"--output")&&i+1<argc)out=argv[++i];else if(!strcmp(argv[i],"--resume")&&i+1<argc)resume=argv[++i];else if(!strcmp(argv[i],"--save-every")&&i+1<argc){save_every=strtoull(argv[++i],NULL,10);save_every_set=1;}else if(!strcmp(argv[i],"--goals")&&i+1<argc)goal_path=argv[++i];else if(!strcmp(argv[i],"--auto-seq"))autosize=1;else if(!strcmp(argv[i],"--memory-budget")&&i+1<argc)memory_budget_mb=strtod(argv[++i],NULL);else if(!strcmp(argv[i],"--optimizer")&&i+1<argc)optimizer_name=argv[++i];else if(!strcmp(argv[i],"--lr")&&i+1<argc){char*end=NULL;const char*arg=argv[++i];double value=strtod(arg,&end);if(end==arg||*end||!isfinite(value)||value<0.000001||value>0.05){fprintf(stderr,"--lr must be between 0.000001 and 0.05\\n");return 2;}requested_lr=(float)value;lr_set=1;}else if(!strcmp(argv[i],"--profile"))profile=1;else if(argv[i][0]!='-'&&!path)path=argv[i];else{fprintf(stderr,"Usage: %s [corpus-file] [--data corpus] [--hidden N] [--seq N] [--auto-seq] [--memory-budget MiB] [--updates N] [--duration Ns|Nm|Nh] [--checkpoint file] [--resume file] [--save-every N] [--goals .goal] [--optimizer adamw|lion|ademamix] [--lr RATE] [--output model.a53r] [--profile]\n",argv[0]);return 2;}}
 GoalConfig goals;if(load_goal_config(goal_path,&goals)){fprintf(stderr,"Cannot read goal config: %s\n",goal_path);return 1;}if(!save_every_set)save_every=goals.checkpoint_every; if(!path){fprintf(stderr,"--data corpus.txt is required\n");return 2;}if(memory_budget_mb<64.0||memory_budget_mb>1048576.0){fprintf(stderr,"--memory-budget must be between 64 and 1048576 MiB\n");return 2;}if(autosize){double mb=available_mem_mb(),sw=available_swap_mb();double headroom=mb-memory_budget_mb;seq=(headroom>256.0&&(sw<0||sw>128.0))?32:headroom>96.0?16:8;}FILE*f=fopen(path,"rb");if(!f){perror(path);return 1;}if(fseek(f,0,SEEK_END)){fclose(f);return 1;}long sz=ftell(f);rewind(f);if(sz<2||(uintmax_t)sz>(uintmax_t)SIZE_MAX){fprintf(stderr,"Corpus must be at least 2 bytes and fit the process address space\n");fclose(f);return 1;}size_t len=(size_t)sz;unsigned char*data=mmap(NULL,len,PROT_READ,MAP_PRIVATE,fileno(f),0);fclose(f);if(data==MAP_FAILED){perror("mmap corpus");return 1;}size_t train_len=len,validation_len=0;const unsigned char*validation=NULL;if(len>=2u*((size_t)seq+2u)){train_len=(len*9u)/10u;if(train_len<=(size_t)seq+1u||len-train_len<=(size_t)seq){train_len=len;}else{validation=data+train_len;validation_len=len-train_len;}}if(len<=(size_t)seq){fprintf(stderr,"Corpus too short: need at least %u bytes for BPTT=%u (got %zu). Lower --seq or provide a longer corpus.\n",seq+1,seq,len);munmap(data,len);return 2;}Net net;if(alloc_net(&net,hidden,seq)){fprintf(stderr,"allocation failed\n");munmap(data,len);return 1;}A53OptimizerType opt_type=a53_optimizer_parse(optimizer_name);if(opt_type==A53_OPT_INVALID||a53_optimizer_set_type(&net.optimizer,opt_type)){fprintf(stderr,"Unknown optimizer: %s\n",optimizer_name);free_net(&net);munmap(data,len);return 2;}if(resume&&load_checkpoint(&net,resume)){fprintf(stderr,"Cannot load checkpoint (hidden size and optimizer must match)\n");free_net(&net);munmap(data,len);return 1;}if(lr_set)net.lr=requested_lr;else if(!resume&&opt_type==A53_OPT_LION)net.lr=0.0003f;double val_loss=-1.0;
 setlocale(LC_ALL,"");initscr();cbreak();noecho();keypad(stdscr,TRUE);nodelay(stdscr,TRUE);curs_set(0);(void)mousemask(ALL_MOUSE_EVENTS,NULL);signal(SIGINT,on_signal);signal(SIGTERM,on_signal);double begin=now_s(),last_draw=begin,last_adapt=begin;uint64_t last_tokens=net.tokens,adapt_tokens=net.tokens,last_adapt_update=net.updates;double tps=0,best=net.loss_ema>0?net.loss_ema:1e30,previous_tps=0,previous_val=-1.0,previous_train=net.loss_ema,val_delta=0.0,train_delta=0.0,gap=val_loss>=0?val_loss-net.loss_ema:0.0;unsigned divergent_checks=0,auto_lr_count=0;int overfit_state=0,paused=0,auto_lr_active=0;float auto_lr_old=0.0f;uint64_t last_auto_lr_update=0;size_t cursor=0;uint64_t last_saved=net.updates,last_eval_request=net.updates,last_goal_update=net.updates;int save_error=0,goal_save_error=0;unsigned goal_saved_index=0;const char*goal_log_path="a53reason-goals.log";int goal_log_error=append_goal_log(goal_log_path,"RUN_START",&goals,goals.count,&net,path,ckpt,0.0,best,-1.0)!=0;if(validation)(void)start_validation(&net,validation,validation_len);while(!stop_requested&&(!max_updates||net.updates<max_updates)&&(duration_seconds==0.0||now_s()-begin<duration_seconds)){int key=getch();if(key==KEY_MOUSE){MEVENT event;if(getmouse(&event)==OK){if(event.bstate&BUTTON4_PRESSED)trainer_scroll-=3;if(event.bstate&BUTTON5_PRESSED)trainer_scroll+=3;}continue;}if(key=='q'||key=='Q')break;if(key==' ')paused=!paused;if(key=='i'||key=='I'){int was_paused=paused;paused=1;show_inference_diagnostics(&net,data,len,validation,validation_len,val_loss,ckpt);paused=was_paused;last_draw=now_s();}if(key==KEY_UP)net.lr=fminf(net.lr*1.15f,0.05f);if(key==KEY_DOWN)net.lr=fmaxf(net.lr/1.15f,0.000001f);if(key=='s'||key=='S'){if(save_checkpoint(&net,ckpt))beep();else{last_saved=net.updates;save_error=0;}}if(key=='e'||key=='E'){if(export_model(&net,out))beep();}
  if(!paused){if(cursor+net.seq+1>=train_len){cursor=0;memset(net.carry,0,(size_t)net.h*sizeof(float));}train_chunk(&net,data,train_len,cursor);cursor+=net.seq;if(net.loss_ema<best)best=net.loss_ema;for(unsigned gi=0;gi<goals.count;gi++){uint64_t target=goals.goals[gi].updates;if(last_goal_update<target&&net.updates>=target){if(save_goal_checkpoint(&net,ckpt,&goals.goals[gi],gi)==0){goal_saved_index=gi+1u;goal_save_error=0;}else goal_save_error=1;if(append_goal_log(goal_log_path,"MILESTONE_REACHED",&goals,gi,&net,path,ckpt,now_s()-begin,best,val_loss)!=0)goal_log_error=1;}}last_goal_update=net.updates;if(save_every&&net.updates-last_saved>=save_every){if(save_checkpoint(&net,ckpt)==0){last_saved=net.updates;save_error=0;}else save_error=1;}}
  if(validation){
   double cv,ct;
   if(take_validation(&cv,&ct)&&cv>=0){
    for(unsigned gi=0;gi<goals.count;gi++){if(!goal_done[gi]){if(cv<=goals.goals[gi].validation_target)goal_streak[gi]++;else goal_streak[gi]=0;if(goal_streak[gi]>=GOAL_CONFIRMATIONS){goal_done[gi]=1;if(save_goal_checkpoint(&net,ckpt,&goals.goals[gi],gi)==0){goal_saved_index=gi+1u;goal_save_error=0;}else goal_save_error=1;if(append_goal_log(goal_log_path,"OBJECTIVE_COMPLETE",&goals,gi,&net,path,ckpt,now_s()-begin,best,cv)!=0)goal_log_error=1;}}}
    val_delta=previous_val>=0?cv-previous_val:0.0;train_delta=ct-previous_train;gap=cv-ct;
    if(val_delta>0.015&&train_delta< -0.005)divergent_checks++;else if(val_delta< -0.015||train_delta>0.005)divergent_checks=0;
    previous_val=cv;previous_train=ct;val_loss=cv;
    if(divergent_checks>=3&&gap>0.10)overfit_state=3;else if(divergent_checks>=1&&gap>0.03)overfit_state=2;else overfit_state=1;
    if(overfit_state==3&&net.updates-last_auto_lr_update>=2000u&&net.lr>0.000001f){auto_lr_old=net.lr;net.lr=fmaxf(net.lr*0.5f,0.000001f);auto_lr_count++;auto_lr_active=1;last_auto_lr_update=net.updates;divergent_checks=0;}
   }
   if(net.updates-last_eval_request>=500u&&!validation_busy())if(start_validation(&net,validation,validation_len)>0)last_eval_request=net.updates;
  }
  double now=now_s();if(now-last_adapt>2.0){double current=(double)(net.tokens-adapt_tokens)/(now-last_adapt);if(autosize&&net.updates-last_adapt_update>=256){unsigned next=net.seq;if(previous_tps>0&&current<previous_tps*0.90&&next>8)next=next>16?16:8;else if((previous_tps==0||current>previous_tps*1.05)&&next<MAX_SEQ&&available_mem_mb()>memory_budget_mb+96.0&&(available_swap_mb()<0||available_swap_mb()>128.0))next=next<16?16:32;if(next!=net.seq)(void)resize_seq(&net,next);}previous_tps=current;adapt_tokens=net.tokens;last_adapt_update=net.updates;last_adapt=now;}
  if(now-last_draw>=1.0/60.0){tps=(double)(net.tokens-last_tokens)/(now-last_draw);draw(&net,now-begin,tps,best,val_loss,(double)cursor/(double)train_len,paused,overfit_state,gap,val_delta,train_delta,auto_lr_active,auto_lr_old,auto_lr_count,&goals,save_every,goal_path,save_error,goal_save_error,goal_saved_index,goal_log_path,goal_log_error,path,ckpt,out);last_tokens=net.tokens;last_draw=now;}}
 endwin();(void)save_checkpoint(&net,ckpt);(void)export_model(&net,out);char final_updates[32],final_tokens[32];format_u64(final_updates,sizeof final_updates,net.updates);format_u64(final_tokens,sizeof final_tokens,net.tokens);fprintf(stderr,"Stopped updates=%s tokens=%s loss=%.5f ema=%.5f lr=%.6f seq=%u optimizer=%s elapsed=%.1fs\n",final_updates,final_tokens,net.loss,net.loss_ema,net.lr,net.seq,a53_optimizer_name(net.optimizer.type),now_s()-begin);if(profile){double total=net.forward_s+net.backward_s;fprintf(stderr,"profile: forward %.3fs (%.1f%%), backward %.3fs (%.1f%%), train-core %.3fs\n",net.forward_s,total>0?100*net.forward_s/total:0.0,net.backward_s,total>0?100*net.backward_s/total:0.0,total);}free_net(&net);while(validation_busy()){struct timespec wait={0,10000000L};nanosleep(&wait,NULL);}munmap(data,len);return 0;}