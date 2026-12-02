/* Causal, allocation-free ECG beat pipeline: conditioning -> Pan-Tompkins QRS detection -> beat features.
 * One call per input sample; all state lives in a caller-provided struct (no malloc, no recursion). */
#ifndef ECG_PIPELINE_H
#define ECG_PIPELINE_H
#include <stdint.h>
#ifdef ECG_COEFFS_50HZ
#include "ecg_coeffs50.h"   /* 50 Hz mains notch (e.g. INCART) */
#else
#include "ecg_coeffs.h"
#endif

#define ECG_NFEAT     34
#define ECG_PSEG      72             /* atrial segment R-250 ms .. R-50 ms */
#define ECG_PSEG_OFF  90
#define ECG_RING      512            /* conditioned-ECG history (1.42 s at 360 Hz), power of two */
#define ECG_WIN_PRE   36             /* 100 ms before fiducial */
#define ECG_WIN_POST  54             /* 150 ms after fiducial  */
#define ECG_WIN       (ECG_WIN_PRE + ECG_WIN_POST)
#define ECG_MWI       54             /* 150 ms moving-window integrator */
#define ECG_REFR      72             /* 200 ms refractory / peak confirmation */
#define ECG_DRING     64             /* derivative history for slope test */
#define ECG_NRR       10             /* local RR average length */

typedef struct { float z1, z2; } ecg_bq_state;

typedef struct {
    int32_t r;                       /* fiducial sample index */
    float pre_rr, morph[12], corr, tnorm[4], pf[6];         /* features available at detection time */
    float local_rr;
} ecg_pending_beat;

typedef struct {
    int32_t n;                                   /* sample counter */
    ecg_bq_state cond[SOS_COND_N], qrs[SOS_QRS_N];
    float ring[ECG_RING];                        /* conditioned ECG */
    float qx[5];                                 /* QRS-band history for derivative */
    float dring[ECG_DRING];                      /* |derivative| history */
    float mwi_buf[ECG_MWI]; float mwi_sum; float m1, m2;   /* MWI and two previous MWI values */
    /* Pan-Tompkins adaptive state */
    float spki, npki, learn_max, learn_sum; int learning;
    int32_t cand_idx; float cand_val, cand_slope; int cand_active;
    int32_t nb_idx; float nb_val, nb_slope; int nb_active;     /* best noise peak since last QRS (searchback) */
    int32_t last_qrs_mwi; float last_slope;
    float rr_hist[ECG_NRR]; int rr_count, rr_pos;              /* last RR intervals (ms) */
    int32_t last_r; int have_pending; ecg_pending_beat pend;
    /* external fiducials mode */
    int ext_mode;
    float tmpl[ECG_WIN]; int tmpl_n;            /* running template of regular-rhythm beats */
    float ptmpl[ECG_PSEG]; int ptmpl_n;         /* running template of the atrial segment */
    float x0;                                   /* first input sample (start-up DC removal) */
    float rr_long, prev_pre_rr;                 /* long-term RR average (EMA 1/32), previous pre-RR */
} ecg_state;

typedef struct { int32_t r; float f[ECG_NFEAT]; } ecg_beat;

void ecg_init(ecg_state *s, int ext_fiducial_mode, int bypass_filter);
/* Push one sample (mV). Returns 1 and fills *out when a beat's full feature vector is ready
 * (i.e. at detection of the following beat, because post-RR is a feature). */
int ecg_push(ecg_state *s, float x, ecg_beat *out);
/* External-fiducial mode only: register that a beat fiducial lies at sample r (must be called
 * once sample r + ECG_WIN_POST has been pushed). */
int ecg_external_beat(ecg_state *s, int32_t r, ecg_beat *out);
extern int ecg_bypass;
#endif
