#ifndef A53R_H
#define A53R_H

#include <stddef.h>
#include <stdint.h>

#define A53R_MAGIC "A53RNN1"
#define A53R_VERSION 1u
#define A53R_MAX_HIDDEN 512u
#define A53R_VOCAB 256u

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t hidden;
    uint32_t vocab;
    uint32_t reserved;
    float emb_scale;
    float wx_scale;
    float wh_scale;
    float out_scale;
} A53RHeader;

typedef struct {
    int fd;
    void *mapping;
    size_t mapping_size;
    const A53RHeader *header;
    const int8_t *emb, *wx, *wh, *wo;
    const float *bh, *bo;
} A53RModel;

int a53r_model_open(A53RModel *m, const char *path);
void a53r_model_close(A53RModel *m);
int a53r_run(const A53RModel *m, const char *prompt, unsigned steps,
             float temperature, char *output, size_t output_cap);
int a53r_write_demo(const char *path, unsigned hidden);
int a53r_bench(unsigned hidden, unsigned steps);

#endif
