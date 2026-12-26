#ifndef A53_OPTIMIZER_H
#define A53_OPTIMIZER_H
#include <stddef.h>
#include <stdint.h>
typedef enum { A53_OPT_INVALID=0, A53_OPT_ADAMW=1, A53_OPT_LION=2, A53_OPT_ADEMAMIX=3 } A53OptimizerType;
typedef struct { A53OptimizerType type; uint64_t step; size_t count; float *m1,*m2,*m3; } A53Optimizer;
A53OptimizerType a53_optimizer_parse(const char *name);
const char *a53_optimizer_name(A53OptimizerType type);
int a53_optimizer_init(A53Optimizer *o,A53OptimizerType type,size_t count);
int a53_optimizer_set_type(A53Optimizer *o,A53OptimizerType type);
void a53_optimizer_free(A53Optimizer *o);
size_t a53_optimizer_state_count(const A53Optimizer *o);
int a53_optimizer_export(const A53Optimizer *o,float *dst,size_t count);
int a53_optimizer_import(A53Optimizer *o,const float *src,size_t count,uint64_t step);
int a53_optimizer_step(A53Optimizer *o,float *params[6],const float *grads[6],
                       const size_t counts[6],float lr,double grad_scale);
#endif
