#!/bin/sh
# S27 stage-2 screen: STRATA_Q8_ROWS / STRATA_Q8_NW arms of the Q8_0 multi-column kernel.
# Pass 1 warms clocks/caches (discarded), pass 2 is the measurement. --parity checks the
# multi-column invariant (every column bitwise the single-column call) under the arm.
cd /home/drewster/git/v620-gfx1030-tuned
B=build-hip/q8_gemv_bench
COLS=1,2,3,4,5,6,7,8
case "$1" in
  base) E="" ;;
  r2)   E="STRATA_Q8_ROWS=2" ;;
  r4)   E="STRATA_Q8_ROWS=4" ;;
  nw1)  E="STRATA_Q8_NW=1" ;;
  nw2)  E="STRATA_Q8_NW=2" ;;
  nw8)  E="STRATA_Q8_NW=8" ;;
  *) echo "usage: $0 base|r2|r4|nw1|nw2|nw8"; exit 1 ;;
esac
env STRATA_NO_MMVQ_ROWS2=1 STRATA_TSUM=1 $E $B --bw 672 --iters 50 --cols $COLS > /dev/null 2>&1
exec env STRATA_NO_MMVQ_ROWS2=1 STRATA_TSUM=1 $E $B --bw 672 --iters 50 --cols $COLS --parity
