#define _POSIX_C_SOURCE 200809L
#include "a53r.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int checked_layout(const A53RHeader *h, size_t file_size, size_t *need) {
    if (memcmp(h->magic, A53R_MAGIC, 7) != 0 || h->version != A53R_VERSION ||
        h->vocab != A53R_VOCAB || h->hidden == 0 ||
        h->hidden > A53R_MAX_HIDDEN) return -1;
    size_t n = (size_t)h->hidden, v = (size_t)h->vocab;
    if (n > SIZE_MAX / n || v > SIZE_MAX / n) return -1;
    size_t matrices = v*n + n*n + n*n + v*n;
    if (matrices > (SIZE_MAX - sizeof(*h) - (n+v)*sizeof(float))) return -1;
    *need = sizeof(*h) + matrices + (n+v)*sizeof(float);
    return file_size == *need ? 0 : -1;
}

int a53r_model_open(A53RModel *m, const char *path) {
    memset(m, 0, sizeof(*m)); m->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) || st.st_size < (off_t)sizeof(A53RHeader)) { close(fd); return -1; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { close(fd); return -1; }
    const A53RHeader *h = (const A53RHeader *)p;
    size_t need;
    if (checked_layout(h, (size_t)st.st_size, &need)) {
        munmap(p, (size_t)st.st_size); close(fd); errno = EINVAL; return -1;
    }
    const int8_t *q = (const int8_t *)(h + 1);
    size_t n = h->hidden, v = h->vocab;
    m->fd=fd; m->mapping=p; m->mapping_size=(size_t)st.st_size; m->header=h;
    m->emb=q; q += v*n; m->wx=q; q += n*n; m->wh=q; q += n*n; m->wo=q; q += v*n;
    m->bh=(const float *)q; m->bo=m->bh+n;
    return 0;
}
void a53r_model_close(A53RModel *m) {
    if (m->mapping && m->mapping != MAP_FAILED) munmap(m->mapping, m->mapping_size);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m)); m->fd=-1;
}

int a53r_write_demo(const char *path, unsigned hidden) {
    if (!hidden || hidden > A53R_MAX_HIDDEN) return -1;
    FILE *f=fopen(path,"wb"); if(!f) return -1;
    A53RHeader h={{0},A53R_VERSION,hidden,A53R_VOCAB,0,0.025f,0.025f,0.025f,0.025f};
    memcpy(h.magic,A53R_MAGIC,7);
    size_t n=hidden,v=A53R_VOCAB;
    if(fwrite(&h,sizeof h,1,f)!=1) { fclose(f); return -1; }
    uint32_t s=0xA53A11u;
    size_t count=v*n+n*n+n*n+v*n;
    for(size_t i=0;i<count;i++) {
        s=s*1664525u+1013904223u;
        int8_t x=(int8_t)((int)((s>>24)&31u)-16);
        if(fwrite(&x,1,1,f)!=1){fclose(f);return -1;}
    }
    for(size_t i=0;i<n+v;i++){ float z=0.0f; if(fwrite(&z,sizeof z,1,f)!=1){fclose(f);return -1;} }
    return fclose(f);
}
