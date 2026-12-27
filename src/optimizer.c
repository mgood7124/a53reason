#include "optimizer.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
A53OptimizerType a53_optimizer_parse(const char*n){
 if(!n||!strcmp(n,"adamw"))return A53_OPT_ADAMW;
 if(!strcmp(n,"lion"))return A53_OPT_LION;
 if(!strcmp(n,"ademamix"))return A53_OPT_ADEMAMIX;
 return A53_OPT_INVALID;
}
const char*a53_optimizer_name(A53OptimizerType t){
 switch(t){case A53_OPT_ADAMW:return "AdamW";case A53_OPT_LION:return "Lion";case A53_OPT_ADEMAMIX:return "AdEMAMix";default:return "unknown";}
}
size_t a53_optimizer_state_count(const A53Optimizer*o){
 if(!o)return 0;return o->count*(o->type==A53_OPT_LION?1u:o->type==A53_OPT_ADEMAMIX?3u:2u);
}
void a53_optimizer_free(A53Optimizer*o){if(!o)return;free(o->m1);free(o->m2);free(o->m3);memset(o,0,sizeof(*o));}
int a53_optimizer_init(A53Optimizer*o,A53OptimizerType type,size_t count){
 if(!o||type==A53_OPT_INVALID||!count)return -1;memset(o,0,sizeof(*o));o->type=type;o->count=count;
 o->m1=calloc(count,sizeof(float));if(!o->m1)goto fail;
 if(type!=A53_OPT_LION){o->m2=calloc(count,sizeof(float));if(!o->m2)goto fail;}
 if(type==A53_OPT_ADEMAMIX){o->m3=calloc(count,sizeof(float));if(!o->m3)goto fail;}
 return 0;
fail:a53_optimizer_free(o);return -1;
}
int a53_optimizer_set_type(A53Optimizer*o,A53OptimizerType t){
 if(!o||t==A53_OPT_INVALID)return -1;if(o->type==t)return 0;
 size_t n=o->count; a53_optimizer_free(o);return a53_optimizer_init(o,t,n);
}
int a53_optimizer_export(const A53Optimizer*o,float*d,size_t n){
 if(!o||!d||n!=a53_optimizer_state_count(o))return -1;size_t k=o->count;
 memcpy(d,o->m1,k*sizeof(float));d+=k;
 if(o->m2){memcpy(d,o->m2,k*sizeof(float));d+=k;}
 if(o->m3)memcpy(d,o->m3,k*sizeof(float));return 0;
}
int a53_optimizer_import(A53Optimizer*o,const float*s,size_t n,uint64_t step){
 if(!o||!s||n!=a53_optimizer_state_count(o))return -1;size_t k=o->count;
 memcpy(o->m1,s,k*sizeof(float));s+=k;
 if(o->m2){memcpy(o->m2,s,k*sizeof(float));s+=k;}
 if(o->m3)memcpy(o->m3,s,k*sizeof(float));
 o->step=step;return 0;
}
int a53_optimizer_step(A53Optimizer*o,float*p[6],const float*g[6],const size_t c[6],float lr,double gs){
 if(!o||!p||!g||!c||!(lr>0.0f)||!isfinite(gs))return -1;
 size_t total=0;for(unsigned k=0;k<6;k++)total+=c[k];if(total!=o->count)return -1;
 o->step++;double b1=0.9,b2=o->type==A53_OPT_LION?0.99:0.999,b3=0.9999,alpha=5.0,eps=1e-8;
 double c1=1.0-pow(b1,(double)o->step),c2=1.0-pow(b2,(double)o->step),c3=1.0-pow(b3,(double)o->step);
 size_t off=0;
 for(unsigned group=0;group<6;group++){
  for(size_t j=0;j<c[group];j++){
  size_t q=off+j;float grad=(float)((double)g[group][j]*gs),w=p[group][j];
  if(o->type==A53_OPT_LION){
   float update=(float)(b1*(double)o->m1[q]+(1.0-b1)*(double)grad);
   float sign=update>0?1.0f:update<0?-1.0f:0.0f;
   if(group<4)w-=lr*0.01f*w;
   w-=lr*sign;
   o->m1[q]=(float)(b2*(double)o->m1[q]+(1.0-b2)*(double)grad);
  }else{
   o->m1[q]=(float)(b1*(double)o->m1[q]+(1.0-b1)*(double)grad);
   o->m2[q]=(float)(b2*(double)o->m2[q]+(1.0-b2)*(double)grad*grad);
   double mhat=(double)o->m1[q]/c1,vhat=(double)o->m2[q]/c2;
   if(o->type==A53_OPT_ADEMAMIX){
    o->m3[q]=(float)(b3*(double)o->m3[q]+(1.0-b3)*(double)grad);
    mhat+=alpha*(double)o->m3[q]/c3;
   }
   if(group<4)w-=lr*0.01f*w;
   w-=lr*(float)(mhat/(sqrt(vhat)+eps));
  }
  p[group][j]=w;
  }
  off+=c[group];
 }
 return 0;
}
