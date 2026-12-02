/* Bare-metal harness for instruction-level simulation (Unicorn). Writes to MARK delimit measured regions. */
#include <stdint.h>
#include "ecg_pipeline.h"
#include "forest_model.h"
#include "sim_input.h"
volatile uint32_t MARK;
static ecg_state S; static ecg_beat B;
volatile int8_t out_cls[2048]; volatile int32_t out_r[2048]; volatile int32_t nout;
__attribute__((noinline)) int classify(const float *f) { return forest_predict(f); }
void sim_entry(void) {
#if defined(__ARM_FP)
    *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);   /* enable CP10/CP11 (FPU) */
    __asm volatile ("dsb\n isb");
#endif
    ecg_init(&S, 0, 0);
    for (int32_t n = 0; n < SIM_N; ++n) {
        MARK = 1;
        int rdy = ecg_push(&S, SIM_INPUT[n], &B);
        MARK = 2;
        if (rdy) {
            MARK = 3;
            int c = classify(B.f);
            MARK = 4;
            if (nout < 2048) { out_cls[nout] = (int8_t)c; out_r[nout] = B.r; nout++; }
        }
    }
    MARK = 0xDEAD;
    for (;;) { }
}
