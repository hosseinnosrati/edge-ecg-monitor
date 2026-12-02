#include "ecg_pipeline.h"
#include "forest_model.h"
static ecg_state S; static ecg_beat B;
volatile float adc_in; volatile int cls_out;
int main(void) {
    ecg_init(&S, 0, 0);
    for (;;) { if (ecg_push(&S, adc_in, &B)) cls_out = forest_predict(B.f); }
}
