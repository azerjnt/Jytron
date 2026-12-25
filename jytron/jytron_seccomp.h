/*
 * jytron_seccomp.h — Capability-derived Linux seccomp-bpf + Landlock LSM definitions.
 * Pure C11, zero external libraries. Supports AUDIT_ARCH_AARCH64 & AUDIT_ARCH_X86_64.
 *
 * Landlock syscalls (444..446) are identical across x86_64 and aarch64 Linux kernels (>=5.13).
 * Landlock is executed BEFORE prctl(PR_SET_SECCOMP) so 444..446 need not remain allowed!
 */
#ifndef JYTRON_SECCOMP_H
#define JYTRON_SECCOMP_H

#include <stdint.h>
#include <stddef.h>

#define KSEC_STDIN       (1u << 0)
#define KSEC_FILE_R      (1u << 1)
#define KSEC_FILE_W      (1u << 2)
#define KSEC_NET         (1u << 3)
#define KSEC_CPU         (1u << 4)
#define KSEC_MMAP        (1u << 5)
#define KSEC_NET_CLIENT  (1u << 6)
#define KSEC_CLOCK       (1u << 7)
#define KSEC_AFFINITY    (1u << 8)

/* Linux Landlock LSM ABI constants (same syscall numbers on x86_64 & aarch64!) */
#define K_SYS_LANDLOCK_CREATE_RULESET 444u
#define K_SYS_LANDLOCK_ADD_RULE       445u
#define K_SYS_LANDLOCK_RESTRICT_SELF  446u
#define K_LANDLOCK_RULE_PATH_BENEATH  1u
#define K_LANDLOCK_ACCESS_FS_READ_FILE  (1ULL << 2)
#define K_LANDLOCK_ACCESS_FS_WRITE_FILE (1ULL << 1)
#define K_LANDLOCK_ACCESS_FS_READ_DIR   (1ULL << 3)
#define K_LANDLOCK_ACCESS_FS_MAKE_REG   (1ULL << 6)
#define K_LANDLOCK_ACCESS_FS_TRUNCATE   (1ULL << 14) /* ABI v3; keep v1 mask for broad kernel compat */
/* ABI v1 safe read/write masks (handled_access_fs) */
#define K_LANDLOCK_FS_V1_ALL  ((1ULL << 13) - 1ULL) /* bits 0..12: exec,write,read,readdir,rm,make_* */
#define K_LANDLOCK_FS_READ_ONLY (K_LANDLOCK_ACCESS_FS_READ_FILE | K_LANDLOCK_ACCESS_FS_READ_DIR)
#define K_LANDLOCK_FS_WRITE_ONLY (K_LANDLOCK_ACCESS_FS_WRITE_FILE | K_LANDLOCK_ACCESS_FS_MAKE_REG)

#define K_O_PATH_CLOEXEC 0x280000u /* O_PATH=0x200000 | O_CLOEXEC=0x80000 on x86_64 */
/* NOTE: On AArch64 Linux, O_PATH=0x200000 | O_CLOEXEC=0x80000 is identical (both use 02000000/010000000)! */

#define K_AUDIT_ARCH_X86_64   0xC000003Eu
#define K_AUDIT_ARCH_AARCH64  0xC00000B7u
#define K_SECCOMP_RET_ALLOW   0x7FFF0000u
#define K_SECCOMP_RET_KILL    0x80000000u /* SECCOMP_RET_KILL_PROCESS */

#define K_BPF_LD_W_ABS  0x20u
#define K_BPF_JMP_JEQ_K 0x15u
#define K_BPF_RET_K     0x06u

#define K_SECCOMP_MAX_INSNS 64

typedef struct {
    uint16_t code;
    uint8_t jt;
    uint8_t jf;
    uint32_t k;
} KSockFilter;

static inline int ksec_build_allowlist(uint32_t *out, int max_n, int is_x64, uint32_t caps) {
    int n = 0;
#define KSEC_ADD(nr) do { if (n < max_n) out[n++] = (uint32_t)(nr); } while (0)
    if (is_x64) {
        KSEC_ADD(1);   /* write (@1/@2, socket response) */
        KSEC_ADD(60);  /* exit */
        KSEC_ADD(231); /* exit_group */
        if (caps & KSEC_STDIN)  { KSEC_ADD(0); } /* read */
        if (caps & (KSEC_FILE_R | KSEC_FILE_W)) {
            KSEC_ADD(257); /* openat */
            KSEC_ADD(3);   /* close */
            if (caps & KSEC_FILE_R) { KSEC_ADD(0); KSEC_ADD(17); /* read, pread64 */ }
            if (caps & KSEC_FILE_W) { KSEC_ADD(1); /* write */ }
        }
        if (caps & KSEC_NET) {
            KSEC_ADD(41);  /* socket */
            KSEC_ADD(49);  /* bind */
            KSEC_ADD(50);  /* listen */
            KSEC_ADD(43);  /* accept */
            KSEC_ADD(288); /* accept4 */
            KSEC_ADD(54);  /* setsockopt */
            KSEC_ADD(44);  /* sendto (MSG_NOSIGNAL) */
            KSEC_ADD(48);  /* shutdown */
            KSEC_ADD(0);   /* read */
            KSEC_ADD(3);   /* close */
        }
        if (caps & KSEC_NET_CLIENT) {
            KSEC_ADD(41);  /* socket */
            KSEC_ADD(42);  /* connect */
            KSEC_ADD(44);  /* sendto */
            KSEC_ADD(45);  /* recvfrom */
            KSEC_ADD(0);   /* read */
            KSEC_ADD(3);   /* close */
        }
        if (caps & KSEC_CPU) {
            KSEC_ADD(56);  /* clone */
            KSEC_ADD(202); /* futex */
            KSEC_ADD(9);   /* mmap (worker stacks) */
            KSEC_ADD(11);  /* munmap */
        }
        if (caps & KSEC_MMAP) {
            KSEC_ADD(9);   /* mmap */
            KSEC_ADD(11);  /* munmap */
        }
        if (caps & KSEC_CLOCK) {
            KSEC_ADD(228); /* clock_gettime */
        }
        if (caps & KSEC_AFFINITY) {
            KSEC_ADD(204); /* sched_getaffinity */
        }
    } else {
        /* AArch64 Linux (asm-generic/unistd.h) */
        KSEC_ADD(64);  /* write */
        KSEC_ADD(93);  /* exit */
        KSEC_ADD(94);  /* exit_group */
        if (caps & KSEC_STDIN)  { KSEC_ADD(63); } /* read */
        if (caps & (KSEC_FILE_R | KSEC_FILE_W)) {
            KSEC_ADD(56);  /* openat */
            KSEC_ADD(57);  /* close */
            if (caps & KSEC_FILE_R) { KSEC_ADD(63); KSEC_ADD(67); /* read, pread64 */ }
            if (caps & KSEC_FILE_W) { KSEC_ADD(64); /* write */ }
        }
        if (caps & KSEC_NET) {
            KSEC_ADD(198); /* socket */
            KSEC_ADD(200); /* bind */
            KSEC_ADD(201); /* listen */
            KSEC_ADD(202); /* accept */
            KSEC_ADD(242); /* accept4 */
            KSEC_ADD(208); /* setsockopt */
            KSEC_ADD(206); /* sendto (MSG_NOSIGNAL) */
            KSEC_ADD(210); /* shutdown */
            KSEC_ADD(63);  /* read */
            KSEC_ADD(57);  /* close */
        }
        if (caps & KSEC_NET_CLIENT) {
            KSEC_ADD(198); /* socket */
            KSEC_ADD(203); /* connect */
            KSEC_ADD(206); /* sendto */
            KSEC_ADD(207); /* recvfrom */
            KSEC_ADD(63);  /* read */
            KSEC_ADD(57);  /* close */
        }
        if (caps & KSEC_CPU) {
            KSEC_ADD(220); /* clone */
            KSEC_ADD(98);  /* futex */
            KSEC_ADD(222); /* mmap */
            KSEC_ADD(215); /* munmap */
        }
        if (caps & KSEC_MMAP) {
            KSEC_ADD(222); /* mmap */
            KSEC_ADD(215); /* munmap */
        }
        if (caps & KSEC_CLOCK) {
            KSEC_ADD(113); /* clock_gettime */
        }
        if (caps & KSEC_AFFINITY) {
            KSEC_ADD(123); /* sched_getaffinity */
        }
    }
#undef KSEC_ADD
    /* Deduplicate */
    int w = 0;
    for (int i = 0; i < n; i++) {
        int dup = 0;
        for (int j = 0; j < w; j++) if (out[j] == out[i]) { dup = 1; break; }
        if (!dup) out[w++] = out[i];
    }
    return w;
}

static inline int ksec_emit_bpf(KSockFilter *insns, int max_insns, int is_x64, uint32_t caps) {
    uint32_t allow[48];
    int n_allow = ksec_build_allowlist(allow, 48, is_x64, caps);
    int k = 0;
    if (max_insns < n_allow + 5) return -1;
    /* 0: load seccomp_data.arch */
    insns[k++] = (KSockFilter){ K_BPF_LD_W_ABS, 0, 0, 4u };
    /* 1: verify arch == expected, else jump to KILL */
    insns[k++] = (KSockFilter){ K_BPF_JMP_JEQ_K, 1, 0, is_x64 ? K_AUDIT_ARCH_X86_64 : K_AUDIT_ARCH_AARCH64 };
    /* 2: KILL wrong arch */
    insns[k++] = (KSockFilter){ K_BPF_RET_K, 0, 0, K_SECCOMP_RET_KILL };
    /* 3: load seccomp_data.nr */
    insns[k++] = (KSockFilter){ K_BPF_LD_W_ABS, 0, 0, 0u };
    /* 4..4+n_allow-1: check allowed syscalls; ALLOW is at index 4+n_allow+1 */
    for (int i = 0; i < n_allow; i++) {
        int dist_to_allow = (n_allow - i); /* skips remaining checks + KILL */
        insns[k++] = (KSockFilter){ K_BPF_JMP_JEQ_K, (uint8_t)dist_to_allow, 0, allow[i] };
    }
    /* default KILL */
    insns[k++] = (KSockFilter){ K_BPF_RET_K, 0, 0, K_SECCOMP_RET_KILL };
    /* ALLOW */
    insns[k++] = (KSockFilter){ K_BPF_RET_K, 0, 0, K_SECCOMP_RET_ALLOW };
    return k;
}

#endif /* JYTRON_SECCOMP_H */
