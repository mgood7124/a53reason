#include "a53r.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *p) {
    printf("A53Reason (experimental native recurrent runtime)\\n"
           "Usage:\\n"
           "  %s --bench [--hidden N] [--steps N]\\n"
           "  %s --make-demo FILE [--hidden N]\\n"
           "  %s --model FILE --prompt TEXT [--tokens N]\\n",p,p,p);
}
static unsigned number(const char *s,unsigned fallback) {
    char *e=NULL; unsigned long x=strtoul(s,&e,10);
    return (!e||*e||x==0||x>1000000ul)?fallback:(unsigned)x;
}
int main(int argc,char **argv) {
    const char *model=NULL,*prompt="",*demo=NULL;
    unsigned hidden=128,steps=1000; int bench=0;
    for(int i=1;i<argc;i++) {
        if(!strcmp(argv[i],"--help")){usage(argv[0]);return 0;}
        else if(!strcmp(argv[i],"--bench"))bench=1;
        else if(!strcmp(argv[i],"--model")&&i+1<argc)model=argv[++i];
        else if(!strcmp(argv[i],"--prompt")&&i+1<argc)prompt=argv[++i];
        else if(!strcmp(argv[i],"--make-demo")&&i+1<argc)demo=argv[++i];
        else if((!strcmp(argv[i],"--hidden")||!strcmp(argv[i],"--steps")||!strcmp(argv[i],"--tokens"))&&i+1<argc) {
            unsigned x=number(argv[++i],0); if(!x){fprintf(stderr,"invalid numeric argument\\n");return 2;}
            if(!strcmp(argv[i-1],"--hidden"))hidden=x;else steps=x;
        } else {usage(argv[0]);return 2;}
    }
    if(demo){if(a53r_write_demo(demo,hidden)){perror("demo");return 1;}return 0;}
    if(bench)return a53r_bench(hidden,steps)?1:0;
    if(model) {
        A53RModel m; if(a53r_model_open(&m,model)){perror("model");return 1;}
        char *out=calloc((size_t)steps+1,1); if(!out){a53r_model_close(&m);return 1;}
        int n=a53r_run(&m,prompt,steps,1.0f,out,(size_t)steps+1);
        if(n>=0) fwrite(out,1,(size_t)n,stdout);
        free(out);a53r_model_close(&m);return n<0?1:0;
    }
    usage(argv[0]);return 2;
}
