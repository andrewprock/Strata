#!/bin/sh
# S28 screen: STRATA_Q8_PERSIST arms of the Q8_0 rows1 path (persistent grid; 2/4 add the
# per-block LDS staging of the activation set). Pass 1 warms clocks/caches (discarded), pass 2 is
# the measurement. --parity checks the multi-column invariant (every column bitwise the
# single-column call) under the arm.
cd /home/drewster/git/v620-gfx1030-tuned
B=build-hip/q8_gemv_bench
COLS=1,2,3,4,5,6,7,8
case "$1" in
  base) E="" ;;
  p1)   E="STRATA_Q8_PERSIST=1" ;;
  p2)   E="STRATA_Q8_PERSIST=2" ;;
  p3)   E="STRATA_Q8_PERSIST=3" ;;
  p4)   E="STRATA_Q8_PERSIST=4" ;;
  *) echo "usage: $0 base|p1|p2|p3|p4"; exit 1 ;;
esac
env STRATA_NO_MMVQ_ROWS2=1 STRATA_TSUM=1 $E $B --bw 672 --iters 50 --cols $COLS > /dev/null 2>&1
exec env STRATA_NO_MMVQ_ROWS2=1 STRATA_TSUM=1 $E $B --bw 672 --iters 50 --cols $COLS --parity
