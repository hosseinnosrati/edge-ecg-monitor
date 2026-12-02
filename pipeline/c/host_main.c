/* Host driver: ecg_host <signal.f32> [ann_positions.i32] [--bypass] [--classify]
 * Prints one CSV line per beat: r,f0..f21[,class] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ecg_pipeline.h"
#ifdef WITH_FOREST
#include "forest_model.h"
#endif
static ecg_state S;
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); long len; float *x; int32_t *ann = NULL; long na = 0, ai = 0; int bypass = 0, i;
    const char *annf = NULL; ecg_beat b; struct timespec t0, t1; double t_pipe = 0, t_cls = 0; long nb = 0;
    for (i = 2; i < argc; ++i) { if (!strcmp(argv[i], "--bypass")) bypass = 1; else annf = argv[i]; }
    fseek(f, 0, SEEK_END); len = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    x = malloc(len * 4); if (fread(x, 4, len, f) != (size_t)len) return 1; fclose(f);   /* host-side I/O only */
    if (annf) { FILE *g = fopen(annf, "rb"); fseek(g, 0, SEEK_END); na = ftell(g) / 4; fseek(g, 0, SEEK_SET);
                ann = malloc(na * 4); if (fread(ann, 4, na, g) != (size_t)na) return 1; fclose(g); }
    ecg_init(&S, annf != NULL, bypass);
    for (long n = 0; n < len; ++n) {
        int ready;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        ready = ecg_push(&S, x[n], &b);
        while (annf && ai < na && ann[ai] + ECG_WIN_POST <= n) {
            if (ann[ai] - ECG_WIN_PRE >= 0 && n - ann[ai] < ECG_RING - ECG_WIN) {
                if (ecg_external_beat(&S, ann[ai], &b)) { ready = 1; ai++; break; }
            }
            ai++;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        t_pipe += (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
        if (ready) {
            int c = -1;
#ifdef WITH_FOREST
            clock_gettime(CLOCK_MONOTONIC, &t0);
            c = forest_predict(b.f);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            t_cls += (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
#endif
            nb++;
            printf("%d", b.r); for (i = 0; i < ECG_NFEAT; ++i) printf(",%.7g", b.f[i]); printf(",%d\n", c);
        }
    }
    fprintf(stderr, "samples=%ld beats=%ld pipeline_ns_per_sample=%.1f classify_ns_per_beat=%.1f state_bytes=%zu\n",
            len, nb, t_pipe / len, nb ? t_cls / nb : 0, sizeof(ecg_state));
    return 0;
}
