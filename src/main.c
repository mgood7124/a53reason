#include "a53r.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *p) {
    printf("A53Reason (experimental native recurrent runtime)\n"
           "Usage:\n"
           "  %s --bench [--hidden N] [--steps N]\n"
           "  %s --make-demo FILE [--hidden N]\n"
           "  %s --model FILE --prompt TEXT [--tokens N] [--temperature F] [--raw|--hex]\\n"\n           "  %s --model FILE --agent PROMPT [--tokens N] [--max-turns N] [--workspace DIR] [--verbose]\\n",p,p,p,p);
}
static void print_escaped(const unsigned char *p, size_t n) {
    for(size_t i=0;i<n;i++) {
        unsigned c=p[i];
        if(c>=32 && c<=126 && c!='\\') putchar((int)c);
        else if(c=='\\') fputs("\\\\",stdout);
        else printf("\\x%02X",c);
    }
}
static unsigned number(const char *s,unsigned fallback) {
    char *e=NULL; unsigned long x=strtoul(s,&e,10);
    return (!e||*e||x==0||x>1000000ul)?fallback:(unsigned)x;
}
int a53r_agent_run(const A53RModel *,const char *,unsigned,float,unsigned,const char *,int);\nint main(int argc,char **argv) {
    const char *model=NULL,*prompt="",*demo=NULL,*agent_prompt=NULL,*workspace=".";
    unsigned hidden=128,steps=1000,max_turns=4; float temperature=0.8f; int bench=0,raw=0,hex=0,agent=0,verbose=0;
    for(int i=1;i<argc;i++) {
        if(!strcmp(argv[i],"--help")){usage(argv[0]);return 0;}
        else if(!strcmp(argv[i],"--bench"))bench=1;
        else if(!strcmp(argv[i],"--model")&&i+1<argc)model=argv[++i];
        else if(!strcmp(argv[i],"--prompt")&&i+1<argc)prompt=argv[++i];\n        else if(!strcmp(argv[i],"--agent")&&i+1<argc){agent=1;agent_prompt=argv[++i];}\n        else if(!strcmp(argv[i],"--workspace")&&i+1<argc)workspace=argv[++i];\n        else if(!strcmp(argv[i],"--max-turns")&&i+1<argc)max_turns=number(argv[++i],0);\n        else if(!strcmp(argv[i],"--verbose"))verbose=1;
        else if(!strcmp(argv[i],"--raw"))raw=1;
        else if(!strcmp(argv[i],"--hex"))hex=1;
        else if(!strcmp(argv[i],"--temperature")&&i+1<argc){char *e=NULL;temperature=strtof(argv[++i],&e);if(!e||*e||temperature<=0.0f||temperature>5.0f){fprintf(stderr,"temperature must be >0 and <=5\\n");return 2;}}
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
        if(agent){int rc=a53r_agent_run(&m,agent_prompt?agent_prompt:prompt,steps,temperature,max_turns,workspace,verbose);a53r_model_close(&m);return rc<0?1:0;}\n        char *out=calloc((size_t)steps+1,1); if(!out){a53r_model_close(&m);return 1;}
        int n=a53r_run(&m,prompt,steps,temperature,out,(size_t)steps+1);
        if(n>=0) {
            if(hex) { for(int j=0;j<n;j++) printf("%02X%s",(unsigned char)out[j],j+1==n?"\n":" "); }
            else if(raw) fwrite(out,1,(size_t)n,stdout);
            else { print_escaped((const unsigned char*)out,(size_t)n); putchar('\n'); }
        }
        free(out);a53r_model_close(&m);return n<0?1:0;
    }
    usage(argv[0]);return 2;
}
