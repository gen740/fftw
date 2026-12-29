/* Copyright (c) 2026 gen740. SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Reflect, 16-point complex DFT. One circuit serves both a direct n2
 * codelet and the DIT step. See gen740/algorithm, fft/reflect-fft, short policy.
 */
#include "dft/codelet-dft.h"
#include SIMD_HEADER

#define R16_avx2 1
#define R16_avx2_128 2
#define R16_neon 3
#define R16 CONCAT2(R16, SIMD_SUFFIX)

#if R16 && !defined(FFTW_SINGLE)

extern const kdft_genus XSIMD(dft_n2fsimd_genus), XSIMD(dft_n2bsimd_genus);
/* FCMLA reads one (cos,sin) pair per factor. Other targets use the
 * expanded t2 table with replicated cosines and signed sines. */
#if R16 == 3 && defined(__aarch64__) && defined(__ARM_FEATURE_COMPLEX)
#  define R16_FCMA 1
#  define R16_TW VTW1
#  define R16_TWVL TWVL1
#  define R16_TF XSIMD(dft_t1fsimd_genus)
#  define R16_TB XSIMD(dft_t1bsimd_genus)
#  define ADDI(x, y) vcmlaq_rot90_f64(y, vdupq_n_f64(1), x)
#  define SUBI(x, y) vcmlaq_rot270_f64(y, vdupq_n_f64(1), x)
#else
#  define R16_FCMA 0
#  define R16_TW VTW2
#  define R16_TWVL TWVL2
#  define R16_TF XSIMD(dft_t2fsimd_genus)
#  define R16_TB XSIMD(dft_t2bsimd_genus)
#  define ADDI(x, y) rotate_add(x, 1, y)
#  define SUBI(x, y) rotate_add(x, -1, y)
#endif
extern const ct_genus R16_TF, R16_TB;

/* Lanes (Im a, Re b) and (Re a, Im b), independently in each pair. */
#if R16 == 1
#  define CROSS(a, b) _mm256_shuffle_pd(a, b, 5)
#  define PAIR(a, b) _mm256_shuffle_pd(a, b, 10)
#  define RI(r, i) VLIT(i, r)
#elif R16 == 2
#  define CROSS(a, b) _mm_shuffle_pd(a, b, 1)
#  define PAIR(a, b) _mm_shuffle_pd(a, b, 2)
#  define RI(r, i) VLIT(i, r)
#else
#  define CROSS(a, b) vextq_f64(a, b, 1)
#  define PAIR(a, b) vcombine_f64(vget_low_f64(a), vget_high_f64(b))
#  define RI(r, i) VLIT(r, i)
#endif

/* y + i * a * x */
static inline V rotate_add(V x, R a, V y)
{
#if R16_FCMA
     return vcmlaq_rot90_f64(y, vdupq_n_f64(a), x);
#else
     const V scale = RI(a, -a);
     return VFNMS(FLIP_RI(x), scale, y);
#endif
}

/* dit and backward are constants at each call site. Consume the entire
 * input before storing anything, including for in-place DIT steps. */
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void butterfly(const R *x, stride is, R *y, INT ovs, const R *W,
                             int dit, int backward)
{
     const V two = VLIT(2, 2), pm = RI(2, -2);
     /* With theta = pi/8 and t = tan(theta), these are cos(2 theta),
        sqrt(2), t, 1 + t^2, cos(theta), and cos(theta)/t. */
     DVK(KP707106781, +0.707106781186547524400844362104849039284835938);
     DVK(KP1_414213562, +1.414213562373095048801688724209698078569671875);
     DVK(KP414213562, +0.414213562373095048801688724209698078569671875);
     DVK(KP1_171572875, +1.171572875253809902396622551580603842860656249);
     DVK(KP923879532, +0.923879532511286756128183189396788286822416626);
     DVK(KP2_230442497, +2.230442497387663283984826362823975440406177814);
     const V mix = RI(+1.414213562373095048801688724209698078569671875, -2);
     V a[16];
     int j;

     a[0] = LDA(x, 2, x);
     for (j = 1; j < 16; ++j) {
          V z = LDA(x + WS(is, j), 2, x);
          if (dit) {
               const R *w = W + (j - 1) * 2 * R16_TWVL;
#if R16_FCMA
               V factor = LDA(w, 2, 0);
               V re = vmulq_laneq_f64(z, factor, 0);
               z = backward ? vcmlaq_rot90_f64(re, factor, z)
                            : vcmlaq_rot270_f64(re, factor, z);
#else
               z = backward ? BYTW2(w, z) : BYTWJ2(w, z);
#endif
          }
          a[j] = z;
     }

     /* The paired real transforms share each reflection. The numbering
        follows the 62 packed operations of the short circuit. */
     V v0 = VADD(a[0], a[8]), v1 = VSUB(a[0], a[8]);
     V v2 = VADD(a[4], a[12]), v3 = VSUB(a[4], a[12]);
     V v4 = VADD(v0, v2), v5 = VSUB(v0, v2);
     V v6 = VSUB(a[2], a[10]), v7 = VADD(a[14], a[6]);
     V v8 = VADD(v6, v7);
     V v9 = VFNMS(a[6], two, v8), v10 = VFMA(a[10], two, v8);
     V v11 = VFNMS(v6, two, v9), v12 = VFNMS(v7, two, v10);
     V v13 = VADD(v4, v10), v14 = VSUB(v4, v10);
     V v15 = VFNMS(v9, LDK(KP707106781), v1), v16 = VFNMS(v11, LDK(KP707106781), v3);

     V v17 = VADD(a[1], a[9]), v18 = VSUB(a[15], a[7]);
     V v19 = VADD(v17, v18);
     V v20 = VFNMS(a[15], two, v19), v21 = VFNMS(a[9], two, v19);
     V v22 = VADD(a[5], a[13]), v23 = VSUB(a[3], a[11]);
     V v24 = VADD(v22, v23);
     V v25 = VFMA(a[11], two, v24), v26 = VFNMS(a[13], two, v24);
     V v27 = VSUB(v20, v25);
     V v28 = VFMA(v22, two, v27), v29 = VFNMS(v17, two, v27);
     V v30 = VFNMS(v20, two, v28), v31 = VFMA(v25, two, v29);

     /* The graph computes the positive exponent. Reverse bin indices
        for the forward transform. Direct codelets have os == 2. */
#define OUT(k, z)                                       \
     do {                                               \
          int bin = backward ? (k) : ((16 - (k)) & 15); \
          V value = (z);                                \
          if (dit)                                      \
               STA(y + WS(is, bin), value, ovs, y);     \
          else                                          \
               ST(y + 2 * bin, value, ovs, y);          \
     } while (0)
     OUT(0, VSUB(v13, v29));
     OUT(8, VADD(v13, v29));
     OUT(4, ADDI(v28, v14));
     OUT(12, SUBI(v28, v14));

     V v36 = VADD(v15, FLIP_RI(v16));
     V v37 = VFMA(CROSS(v11, v3), mix, v36), v38 = VFMA(PAIR(v9, v1), mix, v36);
     V v39 = VFNMS(v26, LDK(KP414213562), v21);
     V v40 = VFMA(v23, VADD(LDK(KP414213562), LDK(KP414213562)), v39);
     V v41 = VFNMS(v18, two, v39);
     V v42 = rotate_add(v41, +0.414213562373095048801688724209698078569671875, v40);
     V v43 = rotate_add(v26, +1.171572875253809902396622551580603842860656249, v42);
     V v44 = VFNMS(v21, LDK(KP1_171572875), v42);
     V v45 = VFMA(v43, LDK(KP923879532), VCONJ(v38));
     V v46 = VFNMS(v40, VADD(LDK(KP923879532), LDK(KP923879532)), v45);
     V v47 = rotate_add(v16, 2, v45);
     OUT(7, v46);
     OUT(1, v47);
     OUT(15, VFMS(v38, pm, v46));
     OUT(9, VFNMS(v43, VADD(LDK(KP923879532), LDK(KP923879532)), v47));

     V v50 = VFNMS(v44, LDK(KP2_230442497), v37);
     /* 2 cos(theta) */
     V v51 = rotate_add(v41, +1.847759065022573512256366378793576573644833252, v50);
     V v52 = VFMS(v15, two, v50);
     OUT(3, v51);
     OUT(5, v52);
     OUT(11, VFMS(v37, two, v51));
     OUT(13, VFNMS(v44, VADD(LDK(KP2_230442497), LDK(KP2_230442497)), v52));

     V v55 = SUBI(v12, v5), v56 = ADDI(v30, v31);
     V v57 = VFNMS(v56, LDK(KP707106781), v55);
     V v58 = rotate_add(v30, +1.414213562373095048801688724209698078569671875, v57);
     V v59 = rotate_add(v12, 2, v57);
     OUT(14, v58);
     OUT(2, v59);
     OUT(6, VFMS(v55, two, v58));
     OUT(10, VFMA(v56, LDK(KP1_414213562), v59));
#undef OUT
}

/* FFTW exchanges the real and imaginary pointers for backward DFTs.
   Both signs share the normal SIMD alignment and stride predicates. */
#define CODELETS(dir, in, out, back)                                        \
     static void n_##dir(const R *ri, const R *ii, R *ro, R *io, stride is, \
                         stride os, INT vl, INT ivs, INT ovs)               \
     {                                                                      \
          INT j;                                                            \
          UNUSED(os);                                                       \
          UNUSED(ri);                                                       \
          UNUSED(ii);                                                       \
          UNUSED(ro);                                                       \
          UNUSED(io);                                                       \
          for (j = 0; j < vl; j += VL)                                      \
               butterfly(in + j * ivs, is, out + j * ovs, ovs, 0, 0, back); \
          VLEAVE();                                                         \
     }
CODELETS(f, ri, ro, 0)
CODELETS(b, ii, io, 1)

/* Constant row pitches avoid forming 15 offsets in short radix-16 loops. */
#define TLOOP(in, back, step, inc)                                           \
     for (j = mb; j < me; j += VL) {                                         \
          R *x = in + (j - mb) * (inc);                                      \
          butterfly(x, step, x, inc, W + j * (R16_TWVL / VL) * 30, 1, back); \
     }
#define TWIDDLE(dir, in, back)                                                \
     static void t_##dir(R *ri, R *ii, const R *W, stride rs, INT mb, INT me, \
                         INT ms)                                              \
     {                                                                        \
          INT j;                                                              \
          UNUSED(ri);                                                         \
          UNUSED(ii);                                                         \
          if (R16 == 1 && ms == 2 && rs == 32) {                              \
               TLOOP(in, back, 32, 2)                                         \
          } else if (R16 == 1 && ms == 2 && rs == 64) {                       \
               TLOOP(in, back, 64, 2)                                         \
          } else if (R16 == 1 && ms == 2 && rs == 128) {                      \
               TLOOP(in, back, 128, 2)                                        \
          } else {                                                            \
               TLOOP(in, back, rs, ms)                                        \
          }                                                                   \
          VLEAVE();                                                           \
     }
TWIDDLE(f, ri, 0)
TWIDDLE(b, ii, 1)

/* The additional vector registers can keep both branches of a rotation live. */
#if R16 == 1 && defined(__x86_64__) && defined(__ELF__) && \
     (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 7))
__attribute__((target("avx512f,avx512vl"))) TWIDDLE(f_vl, ri, 0)
__attribute__((target("avx512f,avx512vl"))) TWIDDLE(b_vl, ii, 1)
#  define SELECT(dir)                                                             \
     ((__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")) \
           ? t_##dir##_vl                                                       \
           : t_##dir)
#else
#  define SELECT(dir) t_##dir
#endif

static const tw_instr tw[] = {
     R16_TW(0, 1),  R16_TW(0, 2),  R16_TW(0, 3),  R16_TW(0, 4),
     R16_TW(0, 5),  R16_TW(0, 6),  R16_TW(0, 7),  R16_TW(0, 8),
     R16_TW(0, 9),  R16_TW(0, 10), R16_TW(0, 11), R16_TW(0, 12),
     R16_TW(0, 13), R16_TW(0, 14), R16_TW(0, 15), { TW_NEXT, VL, 0 }
};

void XSIMD(codelet_reflect16)(planner *p)
{
     /* The DIT step also uses one vector multiply and one FMA per twiddled input. */
     static const kdft_desc nf = {
          16, XSIMD_STRING("reflect16_nf"), { 25, 0, 37, 0 },
          &XSIMD(dft_n2fsimd_genus), 0, 2, 0, 0
     };
     static const kdft_desc nb = {
          16, XSIMD_STRING("reflect16_nb"), { 25, 0, 37, 0 },
          &XSIMD(dft_n2bsimd_genus), 0, 2, 0, 0
     };
     static const ct_desc tf = {
          16, XSIMD_STRING("reflect16_tf"), tw, &R16_TF, { 25, 15, 52, 0 }, 0, 0, 0
     };
     static const ct_desc tb = {
          16, XSIMD_STRING("reflect16_tb"), tw, &R16_TB, { 25, 15, 52, 0 }, 0, 0, 0
     };
     X(kdft_register)(p, n_f, &nf);
     X(kdft_register)(p, n_b, &nb);
     X(kdft_dit_register)(p, SELECT(f), &tf);
     X(kdft_dit_register)(p, SELECT(b), &tb);
}

#else
void XSIMD(codelet_reflect16)(planner *p)
{
     UNUSED(p);
}
#endif
