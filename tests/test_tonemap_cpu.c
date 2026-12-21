// SPDX-License-Identifier: LGPL-2.1-or-later
// Count actual table builds in the CPU filter, independent of worker timing.
#include <stdio.h>
#include "libavfilter/vf_silo_tonemap.c"

static int builds;

int ff_filter_get_nb_threads(AVFilterContext *ctx)
{
    (void)ctx;
    return 1;
}

int ff_filter_execute(AVFilterContext *ctx, avfilter_action_func *action,
                      void *arg, int *ret, int jobs)
{
    av_assert0(jobs == 1 && !ret);
    builds += action == build_lut_slice;
    return action(ctx, arg, 0, 1);
}

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "Tone map check failed at %d: %s\n", __LINE__, #expr); \
    uninit(&ctx); return 1; \
} } while (0)

int main(void)
{
    SiloTonemapContext s = { .use_mitchell_scaled = 1, .opt.quality = SILO_QUALITY_HIGH };
    AVFilterContext ctx = { .priv = &s };
    SiloFrameColorDesc d = {
        .src_trc = SILO_TRC_PQ, .src_prim = SILO_PRIM_BT2020,
        .src_matrix = SILO_MAT_BT2020NC, .src_bit_depth = 10,
        .curve = SILO_TM_BT2390, .curve_param = NAN,
        .gamut_mode = SILO_GAMUT_PERCEPTUAL, .apply_dovi = 1,
        .dovi = { .active = 1, .l1_max_pq = .75f, .l1_avg_pq = .25f },
    };
    SiloLutCacheEntry *e;
    init_fast_math_tables();
    silo_color_state_init(&s.color_state);
    for (int c = 0; c < 3; c++) {
        d.dovi.ycc_to_rgb[c][c] = 1;
        d.dovi.rgb_to_lms[c][c] = 1;
    }
    SiloDoviComp *y = &d.dovi.comp[0];
    y->num_pivots = 2;
    y->pivots[1] = 1;
    y->poly_coeffs[0][1] = 1;

    // L1 averages can change on every frame while BT.2390 stays constant.
    for (int i = 0; i <= SILO_LUT_CACHE_SLOTS; i++) {
        d.dovi.l1_avg_pq += .01f;
        CHECK(!get_or_build_lut(&ctx, &d, &e));
        CHECK(e->resolved.dovi.l1_avg_pq == d.dovi.l1_avg_pq);
    }
    CHECK(builds == 1);

    // A new polynomial must reach the reshaper on a tone table hit.
    uint64_t reshape = compute_dovi_pq_lut_hash(&e->resolved);
    y->poly_coeffs[0][1] = .75f;
    CHECK(!get_or_build_lut(&ctx, &d, &e));
    CHECK(builds == 1 && compute_dovi_pq_lut_hash(&e->resolved) != reshape);

    // The spline depends on the L1 average, even at the same peak.
    d.curve = SILO_TM_SPLINE;
    CHECK(!get_or_build_lut(&ctx, &d, &e));
    d.dovi.l1_avg_pq = .2f;
    CHECK(!get_or_build_lut(&ctx, &d, &e));
    CHECK(builds == 3);

    // Balanced mode combines reshaping and tone mapping in one table.
    s.opt.quality = SILO_QUALITY_BALANCED;
    s.balanced = 1;
    CHECK(!get_or_build_lut(&ctx, &d, &e));
    y->poly_coeffs[0][1] = 1;
    CHECK(!get_or_build_lut(&ctx, &d, &e));
    CHECK(builds == 5);
    uninit(&ctx);
    return 0;
}
