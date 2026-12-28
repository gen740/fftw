AM_CPPFLAGS = -I $(top_srcdir)
SUBDIRS = scalar simd

noinst_LTLIBRARIES = libdft.la

libdft_la_SOURCES = bluestein.c buffered.c conf.c ct.c dftw-direct.c	\
dftw-directsq.c dftw-generic.c dftw-genericbuf.c direct.c generic.c	\
indirect.c indirect-transpose.c kdft-dif.c kdft-difsq.c kdft-dit.c	\
kdft.c nop.c plan.c problem.c rader.c rank-geq2.c solve.c vrank-geq1.c	\
zero.c codelet-dft.h ct.h dft.h

EXTRA_DIST = reflect/generate.py reflect/sizes.def reflect/LICENSE \
             reflect/README.md reflect/bench.cpp reflect/check.cpp reflect/summarize.py reflect/compare.sh reflect/build-pair.sh
if HAVE_REFLECT
libdft_la_SOURCES += reflect.c
nodist_libdft_la_SOURCES = reflect-kernels.S
CLEANFILES = reflect-kernels.S reflect-kernels.S.tmp

reflect-kernels.S: $(srcdir)/reflect/generate.py $(srcdir)/reflect/sizes.def
	"$(REFLECT_PYTHON)" -B $(srcdir)/reflect/generate.py "$(REFLECT_SRC)" > $@.tmp
	mv $@.tmp $@
endif
