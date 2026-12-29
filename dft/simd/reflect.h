/* SIMD operations for Reflect codelets.  The two lanes of k are equal,
   so FCMLA can form y +/- i*k*x directly from its imaginary lane. */
#define REFLECT_FCMA_neon 1
#if CONCAT2(REFLECT_FCMA, SIMD_SUFFIX) && defined(__aarch64__) && \
     defined(__ARM_FEATURE_COMPLEX) && !defined(FFTW_SINGLE)

/* Load the vector table once per call.  Otherwise clang can synthesize
   each constant with several integer instructions and a broadcast. */
#ifndef BYTW
#define REFLECT_VECTOR_CONSTANTS 1
#endif
#define VFMASI(k,x,y) vcmlaq_rot90_f64(y, k, x)
#define VFNMSSI(k,x,y) vcmlaq_rot270_f64(y, k, x)
#undef VFMAI
#undef VFNMSI
#define VFMAI(x,y) VFMASI(vdupq_n_f64(1), x, y)
#define VFNMSI(x,y) VFNMSSI(vdupq_n_f64(1), x, y)

#ifdef BYTW
#undef BYTW
#undef BYTWJ
static inline V BYTW(const R *w, V x)
{
     V a = LDA(w, 2, 0);
     return vcmlaq_rot90_f64(vmulq_laneq_f64(x, a, 0), a, x);
}

static inline V BYTWJ(const R *w, V x)
{
     V a = LDA(w, 2, 0);
     return vcmlaq_rot270_f64(vmulq_laneq_f64(x, a, 0), a, x);
}
#endif

#else
#define VFMASI(k,x,y) VFMA(k, VBYI(x), y)
#define VFNMSSI(k,x,y) VFNMS(k, VBYI(x), y)
#endif
