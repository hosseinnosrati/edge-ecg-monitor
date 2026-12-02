#include "ecg_pipeline.h"
#include <string.h>
#include <math.h>

int ecg_bypass = 0;
#define RMASK (ECG_RING - 1)

static inline float bq(const float c[5], ecg_bq_state *st, float x) {       /* direct form II transposed */
    float y = c[0] * x + st->z1;
    st->z1 = c[1] * x - c[3] * y + st->z2;
    st->z2 = c[2] * x - c[4] * y;
    return y;
}

void ecg_init(ecg_state *s, int ext, int bypass) {
    memset(s, 0, sizeof(*s));
    s->learning = 1; s->ext_mode = ext; ecg_bypass = bypass;
    s->last_qrs_mwi = -100000; s->last_r = -1;
}

static float rr_mean(const ecg_state *s) {
    float a = 0; int k, n = s->rr_count < ECG_NRR ? s->rr_count : ECG_NRR;
    if (n == 0) return 0.f;
    for (k = 0; k < n; ++k) a += s->rr_hist[k];
    return a / (float)n;
}

/* Fiducial = sample of max |ECG| in the 250 ms preceding the MWI peak (fixed search, causal). */
static int32_t locate_fiducial(const ecg_state *s, int32_t mwi_idx) {
    int32_t k, best = mwi_idx; float bv = -1.f;
    for (k = mwi_idx - 90; k <= mwi_idx; ++k) {
        float v = fabsf(s->ring[k & RMASK]);
        if (v > bv) { bv = v; best = k; }
    }
    return best;
}

/* Morphology features from the 250 ms window around fiducial r (window must be in the ring). */
static void morph_features(ecg_state *s, int32_t r, float *m, float *corr, float *tn, int regular) {
    float w[ECG_WIN], mn = 1e9f, mx = -1e9f, mean = 0, e = 0, v = 0, m3 = 0, m4 = 0, thr; int k, cnt = 0;
    for (k = 0; k < ECG_WIN; ++k) {
        w[k] = s->ring[(r - ECG_WIN_PRE + k) & RMASK];
        if (w[k] < mn) mn = w[k];
        if (w[k] > mx) mx = w[k];
        mean += w[k]; e += w[k] * w[k];
    }
    mean /= ECG_WIN;
    for (k = 0; k < ECG_WIN; ++k) { float d = w[k] - mean, d2 = d * d; v += d2; m3 += d2 * d; m4 += d2 * d2; }
    v /= ECG_WIN; m3 /= ECG_WIN; m4 /= ECG_WIN;
    thr = mn + 0.3f * (mx - mn);
    for (k = 0; k < ECG_WIN; ++k) cnt += (w[k] > thr);
    m[0] = mx - mn;                                   /* amplitude */
    m[1] = e;                                         /* energy */
    m[2] = v;                                         /* variance */
    m[3] = 1000.f * (float)cnt / (float)ECG_FS;       /* width above 30 % (ms) */
    m[4] = v > 1e-12f ? m3 / (v * sqrtf(v)) : 0.f;    /* skewness */
    m[5] = v > 1e-12f ? m4 / (v * v) - 3.f : 0.f;     /* excess kurtosis */
    for (k = 0; k < 6; ++k) m[6 + k] = w[k * 15] - mean;   /* 6 morphology samples, 41.7 ms apart (-100..+108 ms) */
    /* Pearson correlation with the running template of regular-rhythm beats (patient-adaptive, causal) */
    if (s->tmpl_n > 0) {
        float tm = 0, sxy = 0, syy = 0;
        for (k = 0; k < ECG_WIN; ++k) tm += s->tmpl[k];
        tm /= ECG_WIN;
        for (k = 0; k < ECG_WIN; ++k) { float a = w[k] - mean, b = s->tmpl[k] - tm; sxy += a * b; syy += b * b; }
        *corr = (v > 1e-12f && syy > 1e-12f) ? sxy / sqrtf(v * ECG_WIN * syy) : 0.f;
        {   /* features normalised by the patient's own regular-beat template */
            float tmn = 1e9f, tmx = -1e9f, te = 0, tthr, dr = 0; int tc = 0;
            for (k = 0; k < ECG_WIN; ++k) { float b = s->tmpl[k]; if (b < tmn) tmn = b; if (b > tmx) tmx = b; te += (b - tm) * (b - tm); }
            tthr = tmn + 0.3f * (tmx - tmn);
            for (k = 0; k < ECG_WIN; ++k) { float d = (w[k] - mean) - (s->tmpl[k] - tm); tc += (s->tmpl[k] > tthr); dr += d * d; }
            tn[0] = (tmx - tmn) > 1e-6f ? (mx - mn) / (tmx - tmn) : 1.f;          /* amplitude ratio */
            tn[1] = te > 1e-9f ? (v * ECG_WIN) / te : 1.f;                         /* energy ratio */
            tn[2] = m[3] - 1000.f * (float)tc / (float)ECG_FS;                      /* width difference (ms) */
            tn[3] = te > 1e-9f ? sqrtf(dr / te) : 0.f;                              /* normalised template residual */
        }
    } else { *corr = 1.f; tn[0] = 1.f; tn[1] = 1.f; tn[2] = 0.f; tn[3] = 0.f; }
    if (regular) {                                    /* exponential update, alpha = 1/16 after warm-up */
        float a = s->tmpl_n < 16 ? 1.f / (float)(s->tmpl_n + 1) : 0.0625f;
        for (k = 0; k < ECG_WIN; ++k) s->tmpl[k] += a * (w[k] - s->tmpl[k]);
        s->tmpl_n++;
    }
}


/* Atrial (P-wave / PR) descriptors from the segment R-250 ms .. R-50 ms.
 * Baseline b = mean of R-70..R-50 ms (PR segment); P = sample of largest |x - b| in R-250..R-90 ms. */
static void p_measure(const float *seg, float *amp, float *pr_ms) {
    float b = 0, best = -1.f; int k, bi = 0;
    for (k = ECG_PSEG - 7; k < ECG_PSEG; ++k) b += seg[k];
    b /= 7.f;
    for (k = 0; k < 58; ++k) {                       /* R-250 .. R-90 ms (58 samples) */
        float d = fabsf(seg[k] - b);
        if (d > best) { best = d; bi = k; }
    }
    *amp = seg[bi] - b;
    *pr_ms = 1000.f * (float)(ECG_PSEG_OFF - bi) / (float)ECG_FS;
}
static void p_features(ecg_state *s, int32_t r, float *pf, int regular) {
    float seg[ECG_PSEG], amp, pr, tamp, tpr, m = 0, tm = 0, sxy = 0, sxx = 0, syy = 0; int k;
    for (k = 0; k < ECG_PSEG; ++k) seg[k] = s->ring[(r - ECG_PSEG_OFF + k) & RMASK];
    p_measure(seg, &amp, &pr);
    pf[0] = amp; pf[1] = pr;
    if (s->ptmpl_n > 0) {
        p_measure(s->ptmpl, &tamp, &tpr);
        for (k = 0; k < 65; ++k) { m += seg[k]; tm += s->ptmpl[k]; }
        m /= 65.f; tm /= 65.f;
        for (k = 0; k < 65; ++k) { float a = seg[k] - m, b = s->ptmpl[k] - tm; sxy += a * b; sxx += a * a; syy += b * b; }
        pf[2] = (sxx > 1e-12f && syy > 1e-12f) ? sxy / sqrtf(sxx * syy) : 0.f;
        pf[3] = fabsf(tamp) > 1e-4f ? amp / tamp : 0.f;
        pf[4] = pr - tpr;
        pf[5] = syy > 1e-12f ? sxx / syy : 1.f;
    } else { pf[2] = 1.f; pf[3] = 1.f; pf[4] = 0.f; pf[5] = 1.f; }
    if (regular) {
        float a = s->ptmpl_n < 16 ? 1.f / (float)(s->ptmpl_n + 1) : 0.0625f;
        for (k = 0; k < ECG_PSEG; ++k) s->ptmpl[k] += a * (seg[k] - s->ptmpl[k]);
        s->ptmpl_n++;
    }
}

/* A new fiducial r: finalize the pending beat (needs post-RR), then make r the pending beat. */
static int on_beat(ecg_state *s, int32_t r, ecg_beat *out) {
    int ready = 0;
    float rr = s->last_r >= 0 ? 1000.f * (float)(r - s->last_r) / (float)ECG_FS : 0.f;
    if (s->have_pending && s->pend.pre_rr > 0.f) {
        float loc = s->pend.local_rr, pre = s->pend.pre_rr;
        out->r = s->pend.r;
        out->f[0] = pre; out->f[1] = rr; out->f[2] = pre / (rr + 1e-6f);
        out->f[3] = pre / loc; out->f[4] = rr / loc; out->f[5] = loc;
        memcpy(&out->f[6], s->pend.morph, sizeof(float) * 12);
        out->f[18] = rr - pre;                         /* compensatory pause indicator */
        out->f[19] = (pre - loc) / loc;
        out->f[20] = s->pend.morph[0] / (s->pend.morph[3] + 1.f);  /* amplitude/width */
        out->f[21] = s->pend.corr;                     /* correlation with regular-beat template */
        memcpy(&out->f[22], s->pend.tnorm, sizeof(float) * 4);
        memcpy(&out->f[26], s->pend.pf, sizeof(float) * 6);
        out->f[32] = s->rr_long > 0.f ? pre / s->rr_long : 1.f;   /* pre-RR / long-term RR (EMA 1/32) */
        out->f[33] = s->prev_pre_rr > 0.f ? pre / s->prev_pre_rr : 1.f; /* pre-RR / previous pre-RR */
        ready = 1;
    }
    if (s->have_pending) {                         /* update long-term state after the pending beat is emitted */
        if (s->pend.pre_rr > 0.f) s->rr_long = s->rr_long > 0.f ? s->rr_long + (s->pend.pre_rr - s->rr_long) * 0.03125f : s->pend.pre_rr;
        s->prev_pre_rr = s->pend.pre_rr;
    }
    if (rr > 0.f) { s->rr_hist[s->rr_pos] = rr; s->rr_pos = (s->rr_pos + 1) % ECG_NRR; s->rr_count++; }
    s->pend.r = r; s->pend.pre_rr = rr; s->pend.local_rr = rr_mean(s);
    {   /* regular = RR within 15 % of local mean (template gate) */
        float loc = s->pend.local_rr;
        int regular = (rr > 0.f && loc > 0.f && fabsf(rr - loc) < 0.15f * loc) || s->tmpl_n == 0;
        morph_features(s, r, s->pend.morph, &s->pend.corr, s->pend.tnorm, regular);
        p_features(s, r, s->pend.pf, regular);
    }
    s->have_pending = 1; s->last_r = r;
    return ready;
}

int ecg_external_beat(ecg_state *s, int32_t r, ecg_beat *out) { return on_beat(s, r, out); }

static int accept_qrs(ecg_state *s, int32_t mwi_idx, float val, float slope, int searchback, ecg_beat *out) {
    if (s->last_qrs_mwi > 0) {
        float rr_ms = 1000.f * (float)(mwi_idx - s->last_qrs_mwi) / (float)ECG_FS;
        (void)rr_ms;
    }
    if (searchback) s->spki = 0.25f * val + 0.75f * s->spki;
    else            s->spki = 0.125f * val + 0.875f * s->spki;
    s->last_qrs_mwi = mwi_idx; s->last_slope = slope; s->nb_active = 0;
    return on_beat(s, locate_fiducial(s, mwi_idx), out);
}

int ecg_push(ecg_state *s, float x, ecg_beat *out) {
    int k, ready = 0; float y = x, q, d, sq, m;
    int32_t n = s->n;
    if (!ecg_bypass) {               /* remove the initial DC level so the conditioning filters start near steady state */
        if (n == 0) s->x0 = x;
        y = x - s->x0;
    }
    if (!ecg_bypass) for (k = 0; k < SOS_COND_N; ++k) y = bq(SOS_COND[k], &s->cond[k], y);
    s->ring[n & RMASK] = y;
    s->n++;
    if (s->ext_mode) return 0;

    /* Pan-Tompkins front end: QRS band-pass, 5-point derivative, squaring, MWI (all causal) */
    q = y; for (k = 0; k < SOS_QRS_N; ++k) q = bq(SOS_QRS[k], &s->qrs[k], q);
    for (k = 4; k > 0; --k) s->qx[k] = s->qx[k - 1];
    s->qx[0] = q;
    d = (2.f * s->qx[0] + s->qx[1] - s->qx[3] - 2.f * s->qx[4]) * 0.125f;
    s->dring[n % ECG_DRING] = fabsf(d);
    sq = d * d;
    s->mwi_sum += sq - s->mwi_buf[n % ECG_MWI]; s->mwi_buf[n % ECG_MWI] = sq;
    m = s->mwi_sum / (float)ECG_MWI;

    if (s->learning) {                                   /* 2 s learning phase */
        if (m > s->learn_max) s->learn_max = m;
        s->learn_sum += m;
        if (n >= 2 * ECG_FS) {
            s->spki = 0.33f * s->learn_max; s->npki = 0.5f * s->learn_sum / (float)n;
            s->learning = 0;
        }
        s->m2 = s->m1; s->m1 = m; return 0;
    }

    /* local maximum of the MWI at n-1 becomes / replaces the current candidate */
    if (s->m1 > s->m2 && s->m1 >= m) {
        if (!s->cand_active || s->m1 > s->cand_val) {
            float sl = 0; for (k = 0; k < 27; ++k) { float t = s->dring[(n - 1 - k + ECG_DRING) % ECG_DRING]; if (t > sl) sl = t; }
            s->cand_active = 1; s->cand_idx = n - 1; s->cand_val = s->m1; s->cand_slope = sl;
        }
    }
    s->m2 = s->m1; s->m1 = m;

    /* confirm candidate once no larger peak followed within the refractory interval */
    if (s->cand_active && n - s->cand_idx >= ECG_REFR) {
        float thr1 = s->npki + 0.25f * (s->spki - s->npki);
        int is_qrs = s->cand_val > thr1;
        int32_t since = s->cand_idx - s->last_qrs_mwi;
        if (is_qrs && since < ECG_REFR) is_qrs = 0;                       /* refractory */
        if (is_qrs && since < (int32_t)(0.36f * ECG_FS) && s->cand_slope < 0.5f * s->last_slope)
            is_qrs = 0;                                                    /* T-wave discrimination */
        if (is_qrs) ready = accept_qrs(s, s->cand_idx, s->cand_val, s->cand_slope, 0, out);
        else {
            s->npki = 0.125f * s->cand_val + 0.875f * s->npki;
            if (since >= ECG_REFR && (!s->nb_active || s->cand_val > s->nb_val)) {
                s->nb_active = 1; s->nb_idx = s->cand_idx; s->nb_val = s->cand_val; s->nb_slope = s->cand_slope;
            }
        }
        s->cand_active = 0;
    }

    /* searchback: no QRS for 1.66 x mean RR -> accept best noise peak above THR2 = 0.5 THR1 */
    if (!ready && s->rr_count > 0 && s->nb_active) {
        float rrm = rr_mean(s) * (float)ECG_FS / 1000.f;
        float thr2 = 0.5f * (s->npki + 0.25f * (s->spki - s->npki));
        if ((float)(n - s->last_qrs_mwi) > 1.66f * rrm && s->nb_val > thr2 &&
            n - s->nb_idx < ECG_RING - ECG_WIN - 100)
            ready = accept_qrs(s, s->nb_idx, s->nb_val, s->nb_slope, 1, out);
    }
    return ready;
}
