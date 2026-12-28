/* Experimental Reflect DFT solver. See reflect/README.md.
   Copyright (c) 2026 gen740. SPDX-License-Identifier: GPL-2.0-or-later */

#include "dft/dft.h"

#if HAVE_REFLECT
#include "simd-support/simd-common.h"

#if HAVE_REFLECT_AVX2
typedef void kernel(const plan *, R *, R *, R *, R *);
#  define KERNELS "reflect/avx2.def"
#  define ISA "avx2"
#else
typedef void kernel(const R *in, R *out, R *scratch);
#  define KERNELS "reflect/sizes.def"
#  define ISA "neon"
#endif

#define REFLECT(n, ...) \
     extern kernel X(reflect_f_ ## n), X(reflect_b_ ## n);
#include KERNELS
#undef REFLECT

typedef struct {
     INT n;
     kernel *forward, *backward;
     size_t bytes;
     opcnt ops;
} descriptor;

/* FFTW counts vector operations. AVX2 mixes two and four lanes. */
#define ENTRY(n, slots, va, vf) \
     { n, X(reflect_f_ ## n), X(reflect_b_ ## n), \
       2 * (slots) * sizeof(R), { (va), 0, (vf), 0 } },
#if HAVE_REFLECT_AVX2
#  define REFLECT(n, a, f, slots, va, vf) ENTRY(n, slots, va, vf)
#else
#  define REFLECT(n, a, f, slots) ENTRY(n, slots, (a) / 2, (f) / 2)
#endif
static const descriptor kernels[] = {
#include KERNELS
};
#undef REFLECT

typedef struct {
     plan_dft super;
     const descriptor *desc;
     int forward;
} P;

#if !HAVE_REFLECT_AVX2
static void apply(const plan *ego_, R *ri, R *ii, R *ro, R *io)
{
     const P *ego = (const P *) ego_;
     const descriptor *d = ego->desc;
     R *scratch;
     /* Per execution, not per plan. New-array executions may overlap. */
     BUF_ALLOC(R *, scratch, d->bytes);
     if (ego->forward)
          d->forward(ri, ro, scratch);
     else
          d->backward(ii, io, scratch);
     BUF_FREE(scratch, d->bytes);
}
#endif

static void print(const plan *ego_, printer *p)
{
     const P *ego = (const P *) ego_;
     p->print(p, "(dft-reflect-" ISA "-%D-%s)", ego->desc->n,
              ego->forward ? "forward" : "backward");
}

static plan *mkplan(const solver *s, const problem *p_, planner *plnr)
{
     const problem_dft *p = (const problem_dft *)p_;
     static const plan_adt adt = {
          X(dft_solve), X(null_awake), print, X(plan_null_destroy)
     };
     const descriptor *d;
     int forward;
     P *pln;
     UNUSED(s);

     if (NO_SIMDP(plnr) || NO_BUFFERINGP(plnr) || CONSERVE_MEMORYP(plnr)
         || NO_NONTHREADEDP(plnr) || p->sz->rnk != 1 || p->vecsz->rnk != 0
         || p->sz->dims[0].is != 2 || p->sz->dims[0].os != 2
         || p->ri == p->ro)
          return 0;

     /* FFTW represents the backward sign by exchanging real and imaginary
        pointers at both ends. Require the same interleaving at both ends. */
     forward = (UNTAINT(p->ii) == UNTAINT(p->ri) + 1 &&
                UNTAINT(p->io) == UNTAINT(p->ro) + 1);
     if (!forward && !(UNTAINT(p->ri) == UNTAINT(p->ii) + 1 &&
                       UNTAINT(p->ro) == UNTAINT(p->io) + 1))
          return 0;

     if (!ALIGNED(forward ? p->ri : p->ii) ||
         !ALIGNED(forward ? p->ro : p->io))
          return 0;

     for (d = kernels; d < kernels + NELEM(kernels); ++d)
          if (d->n == p->sz->dims[0].n)
               break;
     if (d == kernels + NELEM(kernels))
          return 0;

#if HAVE_REFLECT_AVX2
     pln = MKPLAN_DFT(P, &adt, forward ? d->forward : d->backward);
#else
     pln = MKPLAN_DFT(P, &adt, apply);
#endif
     pln->desc = d;
     pln->forward = forward;
     pln->super.super.ops = d->ops;
     /* Same pruning policy as an unbuffered direct solver. MEASURE,
        PATIENT and EXHAUSTIVE still time competing plans by default. */
     pln->super.super.could_prune_now_p = 1;
     return &pln->super.super;
}

void X(dft_reflect_register)(planner *p)
{
     static const solver_adt adt = { PROBLEM_DFT, mkplan, 0 };
     REGISTER_SOLVER(p, MKSOLVER(solver, &adt));
}

#endif /* HAVE_REFLECT */
