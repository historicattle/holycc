// Replaces PolyBench's timers with monotonic wall time and process CPU time

#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#include "polybench.h"

extern double polybench_t_start, polybench_t_end;

static double cpu_start, cpu_end;

static double cpu_seconds(void) {
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    perror("getrusage");
    exit(1);
  }
  return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1.0e-6 +
         usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1.0e-6;
}

static double wall_seconds(void) {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) {
    perror("clock_gettime");
    exit(1);
  }
  return now.tv_sec + now.tv_nsec * 1.0e-9;
}

void polybench_timer_start(void) {
  polybench_prepare_instruments();
  cpu_start = cpu_seconds();
  polybench_t_start = wall_seconds();
}

void polybench_timer_stop(void) {
  polybench_t_end = wall_seconds();
  cpu_end = cpu_seconds();
}

void polybench_timer_print(void) {
  printf("%.9f\n", polybench_t_end - polybench_t_start);
  fprintf(stderr, "HOLYCC_CPU_SECONDS=%.9f\n", cpu_end - cpu_start);
}
