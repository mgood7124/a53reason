#define _POSIX_C_SOURCE 200809L
#include "a53r.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define AGENT_CONTEXT 8192u
#define AGENT_OUTPUT 2048u
#define TOOL_OUTPUT 2048u

typedef struct { const char *p; int bad; } Expr;
static void ws(Expr *e){while(isspace((unsigned char)*e->p))e->p++;}
static double expr_sum(Expr *e);
static double expr_atom(Expr *e){
    ws(e);
    if(*e->p=='+'||*e->p=='-'){int neg=*e->p++=='-';double v=expr_atom(e);return neg?-v:v;}
    if(*e->p=='('){e->p++;double v=expr_sum(e);ws(e);if(*e->p!=')')e->bad=1;else e->p++;return v;}
    char *end=NULL;errno=0;double v=strtod(e->p,&end);
    if(end==e->p||errno||!isfinite(v)){e->bad=1;return 0;}
    e->p=end;return v;
}
static double expr_product(Expr *e){
    double v=expr_atom(e);
    for(;;){ws(e);char op=*e->p;if(op!='*'&&op!='/')break;e->p++;double r=expr_atom(e);if(op=='/'&&r==0){e->bad=1;return 0;}v=op=='*'?v*r:v/r;}
    return v;
}
static double expr_sum(Expr *e){
    double v=expr_product(e);
    for(;;){ws(e);char op=*e->p;if(op!='+'&&op!='-')break;e->p++;double r=expr_product(e);v=op=='+'?v+r:v-r;}
    return v;
}
static int calculate(const char *s,char *out,size_t cap){
    Expr e={s,0};double v=expr_sum(&e);ws(&e);
    if(e.bad||*e.p||!isfinite(v)){snprintf(out,cap,"calculator error: invalid or unsafe arithmetic expression");return -1;}
    snprintf(out,cap,"%.12g",v);return 0;
}
static int json_string(const char *json,const char *key,char *out,size_t cap){
    char needle[80];if(snprintf(needle,sizeof needle,"\"%s\"",key)>=(int)sizeof needle)return -1;
    const char *p=strstr(json,needle);if(!p)return -1;p=strchr(p,':');if(!p)return -1;p++;
    while(isspace((unsigned char)*p))p++;if(*p++!='"')return -1;
    size_t n=0;
    while(*p&&*p!='"'){
        unsigned char c=(unsigned char)*p++;
        if(c=='\\'){if(!*p)return -1;c=(unsigned char)*p++;if(c=='n')c='\n';else if(c=='r')c='\r';else if(c=='t')c='\t';}
        if(c<32||n+1>=cap)return -1;out[n++]=(char)c;
    }
    if(*p!='"')return -1;out[n]=0;return 0;
}
static int safe_path(const char *p){
    if(!p||!*p||*p=='/'||strchr(p,'/')||strchr(p,'\\'))return 0;
    const char *q=p;
    while(*q){while(*q=='/')q++;const char *s=q;while(*q&&*q!='/')q++;if(q-s==2&&s[0]=='.'&&s[1]=='.')return 0;}
    return 1;
}
static int execute_tool(const char *json,const char *workspace,char *out,size_t cap){
    const char *p=json;while(isspace((unsigned char)*p))p++;
    if(*p!='{'){snprintf(out,cap,"tool error: expected a JSON object");return -1;}
    const char *last=p+strlen(p);while(last>p&&isspace((unsigned char)last[-1]))last--;
    if(last==p||last[-1]!='}'){snprintf(out,cap,"tool error: malformed JSON object");return -1;}
    char name[64],arg[1024];
    if(json_string(json,"name",name,sizeof name)){snprintf(out,cap,"tool error: missing name");return -1;}
    if(!strcmp(name,"calculator")){
        if(json_string(json,"expression",arg,sizeof arg)){snprintf(out,cap,"tool error: calculator requires expression");return -1;}
        return calculate(arg,out,cap);
    }
    if(!strcmp(name,"clock")){
        time_t now=time(NULL);struct tm tmv;
        if(!localtime_r(&now,&tmv)){snprintf(out,cap,"tool error: clock unavailable");return -1;}
        if(!strftime(out,cap,"%Y-%m-%d %H:%M:%S %z",&tmv)){snprintf(out,cap,"tool error: clock formatting failed");return -1;}
        return 0;
    }
    if(!strcmp(name,"read_file")){
        if(json_string(json,"path",arg,sizeof arg)||!safe_path(arg)){snprintf(out,cap,"tool error: read_file requires a relative path without '..'");return -1;}
        char full[2048];if(snprintf(full,sizeof full,"%s/%s",workspace,arg)>=(int)sizeof full){snprintf(out,cap,"tool error: path too long");return -1;}
         int fd=open(full,O_RDONLY|O_NOFOLLOW);if(fd<0){snprintf(out,cap,"tool error: cannot open file (%s)",strerror(errno));return -1;}
        FILE *f=fdopen(fd,"rb");if(!f){close(fd);snprintf(out,cap,"tool error: cannot read file");return -1;}
        size_t n=fread(out,1,cap-1,f);int failed=ferror(f);fclose(f);out[n]=0;
        if(failed){snprintf(out,cap,"tool error: read failed");return -1;}
        if(n==cap-1){const char *mark="\n[truncated]";size_t z=strlen(mark);if(z<cap)memcpy(out+cap-1-z,mark,z+1);}
        return 0;
    }
    snprintf(out,cap,"tool error: unknown tool '%s'. Available: calculator, clock, read_file",name);return -1;
}
static int append(char *dst,size_t cap,size_t *used,const char *s){
    size_t n=strlen(s);if(n>=cap-*used)return -1;memcpy(dst+*used,s,n+1);*used+=n;return 0;
}
int a53r_agent_run(const A53RModel *m,const char *prompt,unsigned tokens,float temperature,
                   unsigned max_turns,const char *workspace,int verbose){
    if(!m||!prompt||!workspace||!max_turns||max_turns>8)return -1;
    char *ctx=calloc(AGENT_CONTEXT,1),*gen=calloc(AGENT_OUTPUT,1),*tool=calloc(TOOL_OUTPUT,1);
    if(!ctx||!gen||!tool){free(ctx);free(gen);free(tool);return -1;}
    size_t used=0;
    const char *intro="\nYou are A53Reason, a careful local assistant. Use tools only when useful.\n"
      "To call a tool, emit exactly: TOOL {\"name\":\"calculator\",\"expression\":\"2+2\"}\n"
      "Other tools: TOOL {\"name\":\"clock\"} or TOOL {\"name\":\"read_file\",\"path\":\"README.md\"}.\n"
      "After an observation, continue reasoning. When finished, emit FINAL: followed by the answer.\n"
      "Never invent tool results. Tool access is limited to calculator, clock, and read-only workspace files.\nUser: ";
    if(append(ctx,AGENT_CONTEXT,&used,intro)||append(ctx,AGENT_CONTEXT,&used,prompt)||append(ctx,AGENT_CONTEXT,&used,"\nAssistant: ")){free(ctx);free(gen);free(tool);return -1;}
    for(unsigned turn=0;turn<=max_turns;turn++){
        int n=a53r_run(m,ctx,tokens,temperature,gen,AGENT_OUTPUT);
        if(n<0)break;
        char *call=strstr(gen,"TOOL ");
        if(!call){const char *final=strstr(gen,"FINAL:");if(final)call=NULL;
            printf("%s\n",final?final+6:gen);free(ctx);free(gen);free(tool);return 0;}
        if(turn==max_turns){fprintf(stderr,"agent tool-call limit reached; no more actions executed\n");break;}
        char *end=strchr(call,'\n');if(!end)end=call+strlen(call);
        size_t jn=(size_t)(end-(call+5));if(jn>=TOOL_OUTPUT)jn=TOOL_OUTPUT-1;
        char request[TOOL_OUTPUT];memcpy(request,call+5,jn);request[jn]=0;
        int rc=execute_tool(request,workspace,tool,TOOL_OUTPUT);
        if(verbose)fprintf(stderr,"[tool %u] %s => %s\n",turn+1,request,tool);
        if(end!=call+strlen(call))*end=0;
        if(append(ctx,AGENT_CONTEXT,&used,gen)||append(ctx,AGENT_CONTEXT,&used,"\nObservation: ")||
           append(ctx,AGENT_CONTEXT,&used,tool)||append(ctx,AGENT_CONTEXT,&used,"\nAssistant: ")){fprintf(stderr,"agent context limit reached\n");break;}
        (void)rc;
    }
    printf("Agent stopped after %u tool turns (context/token limit).\n",max_turns);
    free(ctx);free(gen);free(tool);return 0;
}
