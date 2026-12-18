// SHALE_T4_P1 任务4:内核调用统计(STRATA_T4_KSTAT=1 开)。
// 每个被点名的调用在 stderr 打一行 kstat,供与 nsys 内核时长对账,算 Phase 2 内核手术需要的精确形状与带宽。
#pragma once

#include <cstdio>
#include <cstdlib>

#define STRATA_KSTAT_ON()                                                                     \
    [] {                                                                                      \
        const char* v__ = std::getenv("STRATA_T4_KSTAT");                                     \
        return v__ != nullptr && v__[0] != '\0' && v__[0] != '0';                             \
    }()

#define STRATA_KSTAT(...)                              \
    do {                                               \
        if (STRATA_KSTAT_ON()) std::fprintf(stderr, __VA_ARGS__); \
    } while (0)
