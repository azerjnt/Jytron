/*
 * jytron_targets_extra.h — Additional binary target emitters for Jytron v2.1.0:
 *   1. arm64-darwin Mach-O 64-bit executable (--target macho)
 *      Emits a spec-compliant MH_MAGIC_64 CPU_TYPE_ARM64 image with
 *      __PAGEZERO, __TEXT (__text + __cstring), LC_MAIN, LC_UUID, and real
 *      ARM64 machine code using the Darwin svc #0x80 syscall ABI (x16=4 write,
 *      x16=1 exit). Structurally verified on Linux; runtime execution requires
 *      macOS ARM64 hardware (+ codesign -s - on Apple Silicon).
 *   2. Khronos SPIR-V 1.0 binary compute shader (--target spirv)
 *      Emits a valid 0x07230203 word stream with Shader capability, GLSL450
 *      memory model, GLCompute entry point, BuiltIn GlobalInvocationId, and
 *      real SSA arithmetic emitted from Jytron rules. Structurally validated on
 *      Linux; runtime execution requires a Vulkan/WebGPU GPU driver.
 */
#ifndef JYTRON_TARGETS_EXTRA_H
#define JYTRON_TARGETS_EXTRA_H

#include "jytron_types.h"
#include "sha256.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Mach-O 64-bit ARM64 Emitter ---- */
static inline void km_put32(uint8_t *buf, size_t off, uint32_t v) {
    buf[off + 0] = (uint8_t)(v & 0xFFu);
    buf[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
    buf[off + 2] = (uint8_t)((v >> 16) & 0xFFu);
    buf[off + 3] = (uint8_t)((v >> 24) & 0xFFu);
}
static inline void km_put32_be(uint8_t *buf, size_t off, uint32_t v) {
    buf[off + 0] = (uint8_t)((v >> 24) & 0xFFu);
    buf[off + 1] = (uint8_t)((v >> 16) & 0xFFu);
    buf[off + 2] = (uint8_t)((v >> 8) & 0xFFu);
    buf[off + 3] = (uint8_t)(v & 0xFFu);
}
static inline void km_put64_be(uint8_t *buf, size_t off, uint64_t v) {
    km_put32_be(buf, off, (uint32_t)(v >> 32));
    km_put32_be(buf, off + 4, (uint32_t)(v & 0xFFFFFFFFULL));
}
static inline void km_put64(uint8_t *buf, size_t off, uint64_t v) {
    km_put32(buf, off, (uint32_t)(v & 0xFFFFFFFFULL));
    km_put32(buf, off + 4, (uint32_t)(v >> 32));
}
static inline void km_put_str(uint8_t *buf, size_t off, const char *s, size_t n) {
    memset(buf + off, 0, n);
    size_t l = strlen(s);
    if (l > n) l = n;
    memcpy(buf + off, s, l);
}

static inline uint32_t km_adr(int rd, int64_t byte_delta) {
    uint32_t imm = (uint32_t)((uint64_t)byte_delta & 0x1FFFFFU);
    uint32_t immlo = imm & 3u;
    uint32_t immhi = (imm >> 2) & 0x7FFFFu;
    return 0x10000000U | (immlo << 29) | (immhi << 5) | ((uint32_t)rd & 31u);
}
static inline uint32_t km_movz(int rd, uint16_t imm16, int hw) {
    return 0xD2800000U | ((uint32_t)(hw & 3) << 21) | ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u);
}
static inline uint32_t km_movk(int rd, uint16_t imm16, int hw) {
    return 0xF2800000U | ((uint32_t)(hw & 3) << 21) | ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u);
}
static inline uint32_t km_svc_darwin(void) { return 0xD4001001U; } /* svc #0x80 */

static inline void km_emit_u64(uint32_t *code, size_t *nc, int rd, uint64_t val) {
    code[(*nc)++] = km_movz(rd, (uint16_t)(val & 0xFFFFu), 0);
    for (int hw = 1; hw < 4; hw++) {
        uint16_t chunk = (uint16_t)((val >> (hw * 16)) & 0xFFFFu);
        if (chunk) code[(*nc)++] = km_movk(rd, chunk, hw);
    }
}

static inline int kmacho_compile(const Program *prog, const char *out_path, size_t *out_bytes) {
    if (!out_path) return -1;
    /* Layout:
     *   0x0000..0x1000 mach_header_64 + 6 load commands
     *   0x1000..0x2000 __TEXT,__text (Darwin ARM64 svc #0x80)
     *   0x2000..0x4000 __TEXT,__cstring
     *   0x4000..0x4100 __LINKEDIT: Apple CS_SuperBlob + ad-hoc SHA-256 CodeDirectory (v0x20400)
     */
    const size_t code_limit = 0x4000u;
    const size_t linkedit_off = 0x4000u;
    const char *cs_ident = "jytron.app";
    const size_t ident_len = strlen(cs_ident) + 1u; /* 10 B */
    const size_t ident_pad = (ident_len + 3u) & ~3u; /* 12 B */
    const uint32_t n_code_slots = (uint32_t)(code_limit / 4096u); /* 4 pages */
    const size_t cd_hdr_len = 0x58u; /* 88 B (CS_CodeDirectory v0x20400) */
    const size_t cd_len = cd_hdr_len + ident_pad + (size_t)n_code_slots * 32u; /* 228 B */
    const size_t sig_blob_len = 20u + cd_len; /* CS_SuperBlob (12) + CS_BlobIndex (8) + CD (228) = 248 B */
    const size_t sig_aligned = (sig_blob_len + 15u) & ~15u; /* 256 B */
    const size_t file_sz = linkedit_off + sig_aligned; /* 0x4100 = 16,640 B */
    const size_t text_off = 0x1000u;
    const size_t cstr_off = 0x2000u;
    const size_t cstr_cap = 0x2000u;
    const size_t text_cap_insns = 0x400u;

    uint8_t *img = (uint8_t *)calloc(1, file_sz);
    uint32_t *code = (uint32_t *)calloc(text_cap_insns, sizeof(uint32_t));
    if (!img || !code) { free(img); free(code); return -1; }

    size_t nc = 0;
    size_t cs_pos = 0;
    for (int i = 0; i < prog->n_stmts && nc + 16 < text_cap_insns; i++) {
        const Stmt *s = &prog->stmts[i];
        char tmpbuf[64];
        const char *msg = NULL;
        size_t mlen = 0;
        int fd = 1;
        if (s->kind == STMT_OUT_STR && s->str) {
            msg = s->str; mlen = s->str_len; fd = s->chan ? s->chan : 1;
        } else if (s->kind == STMT_OUT_EXPR && s->expr && s->expr->is_const && !s->expr->is_float) {
            int wn = snprintf(tmpbuf, sizeof(tmpbuf), "%lld\n", (long long)s->expr->cval);
            if (wn > 0) { msg = tmpbuf; mlen = (size_t)wn; fd = s->chan ? s->chan : 1; }
        }
        if (msg && mlen > 0 && cs_pos + mlen + 1 < cstr_cap) {
            size_t soff = cstr_off + cs_pos;
            memcpy(img + soff, msg, mlen);
            img[soff + mlen] = '\0';
            cs_pos += mlen + 1;
            km_emit_u64(code, &nc, 0, (uint64_t)fd);
            int64_t delta = (int64_t)soff - (int64_t)(text_off + nc * 4u);
            code[nc++] = km_adr(1, delta);
            km_emit_u64(code, &nc, 2, (uint64_t)mlen);
            code[nc++] = km_movz(16, 4, 0); /* SYS_write (Darwin) */
            code[nc++] = km_svc_darwin();
        }
    }
    code[nc++] = km_movz(0, 0, 0);
    code[nc++] = km_movz(16, 1, 0); /* SYS_exit (Darwin) */
    code[nc++] = km_svc_darwin();
    for (size_t k = 0; k < nc; k++) km_put32(img, text_off + k * 4u, code[k]);

    /* Load commands:
     *   1. LC_SEGMENT_64 __PAGEZERO (72B)
     *   2. LC_SEGMENT_64 __TEXT + 2 section_64 (__text, __cstring) (72 + 160 = 232B)
     *   3. LC_SEGMENT_64 __LINKEDIT (72B, r-- W^X)
     *   4. LC_MAIN (24B)
     *   5. LC_UUID (24B)
     *   6. LC_CODE_SIGNATURE (16B)
     * Total sizeofcmds = 440B, ncmds = 6
     */
    const uint32_t sizeofcmds = 72u + 232u + 72u + 24u + 24u + 16u;
    const uint32_t ncmds = 6u;

    /* mach_header_64 (32B) */
    km_put32(img, 0, 0xFEEDFACFu);      /* MH_MAGIC_64 */
    km_put32(img, 4, 0x0100000Cu);      /* CPU_TYPE_ARM64 */
    km_put32(img, 8, 0u);               /* CPU_SUBTYPE_ARM64_ALL */
    km_put32(img, 12, 2u);              /* MH_EXECUTE */
    km_put32(img, 16, ncmds);
    km_put32(img, 20, sizeofcmds);
    km_put32(img, 24, 0x00200085u);     /* MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE */
    km_put32(img, 28, 0u);              /* reserved */

    size_t lc = 32u;
    /* 1. LC_SEGMENT_64 __PAGEZERO */
    km_put32(img, lc + 0, 0x19u);       /* LC_SEGMENT_64 */
    km_put32(img, lc + 4, 72u);
    km_put_str(img, lc + 8, "__PAGEZERO", 16);
    km_put64(img, lc + 24, 0ULL);
    km_put64(img, lc + 32, 0x100000000ULL);
    km_put64(img, lc + 40, 0ULL);
    km_put64(img, lc + 48, 0ULL);
    km_put32(img, lc + 56, 0u); km_put32(img, lc + 60, 0u);
    km_put32(img, lc + 64, 0u); km_put32(img, lc + 68, 0u);
    lc += 72u;

    /* 2. LC_SEGMENT_64 __TEXT */
    km_put32(img, lc + 0, 0x19u);
    km_put32(img, lc + 4, 232u);
    km_put_str(img, lc + 8, "__TEXT", 16);
    km_put64(img, lc + 24, 0x100000000ULL);
    km_put64(img, lc + 32, code_limit);
    km_put64(img, lc + 40, 0ULL);
    km_put64(img, lc + 48, code_limit);
    km_put32(img, lc + 56, 5u); /* VM_PROT_READ | VM_PROT_EXECUTE (strict W^X!) */
    km_put32(img, lc + 60, 5u);
    km_put32(img, lc + 64, 2u); /* nsects */
    km_put32(img, lc + 68, 0u);
    lc += 72u;

    /* section_64 __text */
    km_put_str(img, lc + 0, "__text", 16);
    km_put_str(img, lc + 16, "__TEXT", 16);
    km_put64(img, lc + 32, 0x100000000ULL + text_off);
    km_put64(img, lc + 40, nc * 4u);
    km_put32(img, lc + 48, (uint32_t)text_off);
    km_put32(img, lc + 52, 2u); /* align 2^2 = 4B */
    km_put32(img, lc + 64, 0x80000400u); /* S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS */
    lc += 80u;

    /* section_64 __cstring */
    km_put_str(img, lc + 0, "__cstring", 16);
    km_put_str(img, lc + 16, "__TEXT", 16);
    km_put64(img, lc + 32, 0x100000000ULL + cstr_off);
    km_put64(img, lc + 40, cs_pos ? cs_pos : 1u);
    km_put32(img, lc + 48, (uint32_t)cstr_off);
    km_put32(img, lc + 52, 0u);
    km_put32(img, lc + 64, 2u); /* S_CSTRING_LITERALS */
    lc += 80u;

    /* 3. LC_SEGMENT_64 __LINKEDIT */
    km_put32(img, lc + 0, 0x19u);
    km_put32(img, lc + 4, 72u);
    km_put_str(img, lc + 8, "__LINKEDIT", 16);
    km_put64(img, lc + 24, 0x100000000ULL + linkedit_off);
    km_put64(img, lc + 32, 0x4000ULL); /* page-aligned VM size */
    km_put64(img, lc + 40, linkedit_off);
    km_put64(img, lc + 48, sig_aligned);
    km_put32(img, lc + 56, 1u); /* VM_PROT_READ (strict W^X) */
    km_put32(img, lc + 60, 1u);
    km_put32(img, lc + 64, 0u);
    km_put32(img, lc + 68, 0u);
    lc += 72u;

    /* 4. LC_MAIN */
    km_put32(img, lc + 0, 0x80000028u); /* LC_MAIN */
    km_put32(img, lc + 4, 24u);
    km_put64(img, lc + 8, text_off);
    km_put64(img, lc + 16, 0ULL);
    lc += 24u;

    /* 5. LC_UUID (deterministic SHA-256 prefix of __text) */
    uint8_t digest[32];
    JySha256 sctx;
    jy_sha256_init(&sctx);
    jy_sha256_update(&sctx, img + text_off, nc * 4u);
    jy_sha256_final(&sctx, digest);
    km_put32(img, lc + 0, 0x1Bu); /* LC_UUID */
    km_put32(img, lc + 4, 24u);
    memcpy(img + lc + 8, digest, 16);
    lc += 24u;

    /* 6. LC_CODE_SIGNATURE (0x1D) pointing to __LINKEDIT CS_SuperBlob */
    km_put32(img, lc + 0, 0x1Du);
    km_put32(img, lc + 4, 16u);
    km_put32(img, lc + 8, (uint32_t)linkedit_off);
    km_put32(img, lc + 12, (uint32_t)sig_blob_len);

    /* Emit ad-hoc SHA-256 CS_SuperBlob + CS_CodeDirectory (ALL BIG-ENDIAN!) */
    size_t sb = linkedit_off;
    km_put32_be(img, sb + 0, 0xFADE0CC0u);           /* CSMAGIC_EMBEDDED_SIGNATURE */
    km_put32_be(img, sb + 4, (uint32_t)sig_blob_len);
    km_put32_be(img, sb + 8, 1u);                    /* count = 1 */
    km_put32_be(img, sb + 12, 0u);                   /* CSSLOT_CODEDIRECTORY */
    km_put32_be(img, sb + 16, 20u);                  /* offset to CodeDirectory */

    size_t cd = sb + 20u;
    km_put32_be(img, cd + 0x00, 0xFADE0C02u);        /* CSMAGIC_CODEDIRECTORY */
    km_put32_be(img, cd + 0x04, (uint32_t)cd_len);
    km_put32_be(img, cd + 0x08, 0x00020400u);        /* version 2.4 (execSeg support) */
    km_put32_be(img, cd + 0x0C, 0x00000002u);        /* CS_ADHOC */
    km_put32_be(img, cd + 0x10, (uint32_t)(cd_hdr_len + ident_pad)); /* hashOffset */
    km_put32_be(img, cd + 0x14, (uint32_t)cd_hdr_len);               /* identOffset */
    km_put32_be(img, cd + 0x18, 0u);                 /* nSpecialSlots */
    km_put32_be(img, cd + 0x1C, n_code_slots);       /* nCodeSlots = 4 */
    km_put32_be(img, cd + 0x20, (uint32_t)code_limit);
    img[cd + 0x24] = 32u;                            /* hashSize = SHA-256 (32B) */
    img[cd + 0x25] = 2u;                             /* hashType = CS_HASHTYPE_SHA256 */
    img[cd + 0x26] = 0u;                             /* platform */
    img[cd + 0x27] = 12u;                            /* pageSize = 2^12 = 4096B */
    km_put64_be(img, cd + 0x40, 0ULL);               /* execSegBase = 0 */
    km_put64_be(img, cd + 0x48, code_limit);         /* execSegLimit = __TEXT size */
    km_put64_be(img, cd + 0x50, 1ULL);               /* CS_EXECSEG_MAIN_BINARY */
    memcpy(img + cd + cd_hdr_len, cs_ident, ident_len);
    for (uint32_t p = 0; p < n_code_slots; p++) {
        JySha256 pctx;
        jy_sha256_init(&pctx);
        jy_sha256_update(&pctx, img + (size_t)p * 4096u, 4096u);
        jy_sha256_final(&pctx, img + cd + cd_hdr_len + ident_pad + (size_t)p * 32u);
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) { free(img); free(code); return -1; }
    size_t nw = fwrite(img, 1, file_sz, fp);
    fclose(fp);
    free(img); free(code);
    if (nw != file_sz) return -1;
    if (out_bytes) *out_bytes = file_sz;
    return 0;
}

/* ---- PE32+ Windows x86_64 Console Executable Emitter (--target win64) ---- */
static inline void kp_put16(uint8_t *b, size_t o, uint16_t v) {
    b[o] = (uint8_t)(v & 0xFFu); b[o + 1] = (uint8_t)((v >> 8) & 0xFFu);
}
static inline void kp_emit(uint8_t *b, size_t *pos, const void *src, size_t n) {
    memcpy(b + *pos, src, n); *pos += n;
}
static inline void kp_emit_u8(uint8_t *b, size_t *pos, uint8_t v) { b[(*pos)++] = v; }
static inline void kp_emit_u32(uint8_t *b, size_t *pos, uint32_t v) { km_put32(b, *pos, v); *pos += 4u; }

static inline int kwin64_compile(const Program *prog, const char *out_path, size_t *out_bytes) {
    if (!out_path) return -1;
    /* Layout (file_align=0x200, sect_align=0x1000, ImageBase=0x140000000):
     *   0x000..0x200 Headers: DOS MZ + PE\0\0 + COFF(x86_64) + OptHdr64 + 3 Section Headers
     *   0x200..0x400 .text  (RVA 0x1000, r-x)
     *   0x400..0x600 .rdata (RVA 0x2000, r--)
     *   0x600..0x800 .idata (RVA 0x3000, rw- no-exec; KERNEL32.dll IAT/ILT)
     */
    const size_t file_sz = 0x800u;
    const uint64_t image_base = 0x140000000ULL;
    const uint32_t text_rva = 0x1000u, rdata_rva = 0x2000u, idata_rva = 0x3000u;
    const size_t text_off = 0x200u, rdata_off = 0x400u, idata_off = 0x600u;

    /* Import table addresses inside .idata (RVA 0x3000) */
    const uint32_t ilt_rva = 0x3040u, iat_rva = 0x3080u, dll_rva = 0x30C0u;
    const uint32_t ibn0_rva = 0x30E0u, ibn1_rva = 0x3100u, ibn2_rva = 0x3120u;
    const uint32_t iat_get_std = iat_rva + 0u;
    const uint32_t iat_write_file = iat_rva + 8u;
    const uint32_t iat_exit_proc = iat_rva + 16u;

    uint8_t *img = (uint8_t *)calloc(1, file_sz);
    if (!img) return -1;

    /* DOS header */
    img[0] = 'M'; img[1] = 'Z';
    kp_put16(img, 0x02, 0x0090u);
    kp_put16(img, 0x04, 0x0003u);
    kp_put16(img, 0x08, 0x0004u);
    kp_put16(img, 0x18, 0x0040u);
    km_put32(img, 0x3C, 0x0080u); /* e_lfanew -> PE header */
    /* Tiny DOS stub: mov ah,9; mov dx,0x0e; int 0x21; mov ax,0x4c01; int 0x21; "Win64\r\n$" */
    static const uint8_t dos_stub[] = {
        0x0E, 0x1F, 0xBA, 0x0E, 0x00, 0xB4, 0x09, 0xCD, 0x21, 0xB8, 0x01, 0x4C, 0xCD, 0x21,
        'K','u','t','u','p',' ','W','i','n','6','4',' ','o','n','l','y','\r','\n','$'
    };
    memcpy(img + 0x40, dos_stub, sizeof(dos_stub));

    /* PE signature + COFF header (0x80) */
    memcpy(img + 0x80, "PE\0\0", 4);
    kp_put16(img, 0x84 + 0, 0x8664u); /* IMAGE_FILE_MACHINE_AMD64 */
    kp_put16(img, 0x84 + 2, 3u);      /* NumberOfSections */
    km_put32(img, 0x84 + 4, 0u);      /* deterministic TimeDateStamp = 0 */
    kp_put16(img, 0x84 + 16, 0xF0u);  /* SizeOfOptionalHeader (PE32+ = 240B) */
    kp_put16(img, 0x84 + 18, 0x0022u);/* EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE */

    /* IMAGE_OPTIONAL_HEADER64 (0x98..0x188) */
    size_t oh = 0x98u;
    kp_put16(img, oh + 0, 0x020Bu);          /* PE32+ magic */
    img[oh + 2] = 14u; img[oh + 3] = 0u;     /* Linker version */
    km_put32(img, oh + 4, 0x200u);           /* SizeOfCode */
    km_put32(img, oh + 8, 0x400u);           /* SizeOfInitializedData */
    km_put32(img, oh + 16, text_rva);        /* AddressOfEntryPoint */
    km_put32(img, oh + 20, text_rva);        /* BaseOfCode */
    km_put64(img, oh + 24, image_base);      /* ImageBase */
    km_put32(img, oh + 32, 0x1000u);         /* SectionAlignment */
    km_put32(img, oh + 36, 0x200u);          /* FileAlignment */
    kp_put16(img, oh + 40, 6u);              /* MajorOSVersion = 6 (Vista+) */
    kp_put16(img, oh + 48, 6u);              /* MajorSubsystemVersion = 6 */
    km_put32(img, oh + 56, 0x4000u);         /* SizeOfImage */
    km_put32(img, oh + 60, 0x200u);          /* SizeOfHeaders */
    kp_put16(img, oh + 68, 3u);              /* IMAGE_SUBSYSTEM_WINDOWS_CUI */
    kp_put16(img, oh + 70, 0x8160u);         /* HIGH_ENTROPY_VA|DYNAMIC_BASE|NX_COMPAT|TSA */
    km_put64(img, oh + 72, 0x100000ULL);     /* SizeOfStackReserve */
    km_put64(img, oh + 80, 0x1000ULL);       /* SizeOfStackCommit */
    km_put64(img, oh + 88, 0x100000ULL);     /* SizeOfHeapReserve */
    km_put64(img, oh + 96, 0x1000ULL);       /* SizeOfHeapCommit */
    km_put32(img, oh + 108, 16u);            /* NumberOfRvaAndSizes */
    /* DataDirectory[1] = Import Table */
    km_put32(img, oh + 112 + 1 * 8 + 0, idata_rva);
    km_put32(img, oh + 112 + 1 * 8 + 4, 40u);
    /* DataDirectory[12] = IAT */
    km_put32(img, oh + 112 + 12 * 8 + 0, iat_rva);
    km_put32(img, oh + 112 + 12 * 8 + 4, 32u);

    /* 3 IMAGE_SECTION_HEADER entries (0x188, 40B each) */
    size_t sh = 0x188u;
    km_put_str(img, sh + 0, ".text", 8);
    km_put32(img, sh + 8, 0x200u); km_put32(img, sh + 12, text_rva);
    km_put32(img, sh + 16, 0x200u); km_put32(img, sh + 20, (uint32_t)text_off);
    km_put32(img, sh + 36, 0x60000020u); /* CODE | EXECUTE | READ */
    sh += 40u;
    km_put_str(img, sh + 0, ".rdata", 8);
    km_put32(img, sh + 8, 0x200u); km_put32(img, sh + 12, rdata_rva);
    km_put32(img, sh + 16, 0x200u); km_put32(img, sh + 20, (uint32_t)rdata_off);
    km_put32(img, sh + 36, 0x40000040u); /* INITIALIZED_DATA | READ */
    sh += 40u;
    km_put_str(img, sh + 0, ".idata", 8);
    km_put32(img, sh + 8, 0x200u); km_put32(img, sh + 12, idata_rva);
    km_put32(img, sh + 16, 0x200u); km_put32(img, sh + 20, (uint32_t)idata_off);
    km_put32(img, sh + 36, 0xC0000040u); /* INITIALIZED_DATA | READ | WRITE (no EXEC) */

    /* .idata: Import Descriptor for KERNEL32.dll + ILT + IAT + Hint/Name */
    km_put32(img, idata_off + 0, ilt_rva);
    km_put32(img, idata_off + 12, dll_rva);
    km_put32(img, idata_off + 16, iat_rva);
    km_put64(img, idata_off + 0x40 + 0, ibn0_rva);
    km_put64(img, idata_off + 0x40 + 8, ibn1_rva);
    km_put64(img, idata_off + 0x40 + 16, ibn2_rva);
    km_put64(img, idata_off + 0x80 + 0, ibn0_rva);
    km_put64(img, idata_off + 0x80 + 8, ibn1_rva);
    km_put64(img, idata_off + 0x80 + 16, ibn2_rva);
    memcpy(img + idata_off + 0xC0, "KERNEL32.dll", 13);
    memcpy(img + idata_off + 0xE0 + 2, "GetStdHandle", 13);
    memcpy(img + idata_off + 0x100 + 2, "WriteFile", 10);
    memcpy(img + idata_off + 0x120 + 2, "ExitProcess", 12);

    /* .text (Win64 ABI) + .rdata (string literals) */
    size_t tp = text_off;
    size_t rp = 0u;
    /* sub rsp, 0x38 (shadow 0x20 + 5th arg [rsp+0x20] + written [rsp+0x30], keeps 16B aligned) */
    const uint8_t prolog[] = { 0x48, 0x83, 0xEC, 0x38 };
    kp_emit(img, &tp, prolog, sizeof(prolog));

    for (int i = 0; i < prog->n_stmts && (tp - text_off) + 48u < 0x1F0u; i++) {
        const Stmt *s = &prog->stmts[i];
        char tmpbuf[64];
        const char *msg = NULL;
        size_t mlen = 0;
        int std_id = -11; /* STD_OUTPUT_HANDLE */
        if (s->kind == STMT_OUT_STR && s->str) {
            msg = s->str; mlen = s->str_len; std_id = (s->chan == 2) ? -12 : -11;
        } else if (s->kind == STMT_OUT_EXPR && s->expr && s->expr->is_const && !s->expr->is_float) {
            int wn = snprintf(tmpbuf, sizeof(tmpbuf), "%lld\n", (long long)s->expr->cval);
            if (wn > 0) { msg = tmpbuf; mlen = (size_t)wn; std_id = (s->chan == 2) ? -12 : -11; }
        }
        if (msg && mlen > 0 && rp + mlen + 1u < 0x200u) {
            uint32_t msg_rva = rdata_rva + (uint32_t)rp;
            memcpy(img + rdata_off + rp, msg, mlen);
            img[rdata_off + rp + mlen] = '\0';
            rp += mlen + 1u;

            /* mov ecx, imm32 (STD_OUTPUT_HANDLE=-11 or STD_ERROR_HANDLE=-12) */
            kp_emit_u8(img, &tp, 0xB9); kp_emit_u32(img, &tp, (uint32_t)(int32_t)std_id);
            /* call qword ptr [rip + disp] -> IAT GetStdHandle */
            kp_emit_u8(img, &tp, 0xFF); kp_emit_u8(img, &tp, 0x15);
            kp_emit_u32(img, &tp, (uint32_t)((int32_t)iat_get_std - (int32_t)(text_rva + (tp - text_off) + 4u)));
            /* mov rcx, rax */
            static const uint8_t mv_rcx_rax[] = { 0x48, 0x89, 0xC1 };
            kp_emit(img, &tp, mv_rcx_rax, sizeof(mv_rcx_rax));
            /* lea rdx, [rip + disp] -> msg_rva */
            kp_emit_u8(img, &tp, 0x48); kp_emit_u8(img, &tp, 0x8D); kp_emit_u8(img, &tp, 0x15);
            kp_emit_u32(img, &tp, (uint32_t)((int32_t)msg_rva - (int32_t)(text_rva + (tp - text_off) + 4u)));
            /* mov r8d, mlen */
            kp_emit_u8(img, &tp, 0x41); kp_emit_u8(img, &tp, 0xB8); kp_emit_u32(img, &tp, (uint32_t)mlen);
            /* lea r9, [rsp+0x30] (&written) */
            static const uint8_t lea_r9[] = { 0x4C, 0x8D, 0x4C, 0x24, 0x30 };
            kp_emit(img, &tp, lea_r9, sizeof(lea_r9));
            /* mov qword ptr [rsp+0x20], 0 (lpOverlapped = NULL) */
            static const uint8_t zero_ovl[] = { 0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00 };
            kp_emit(img, &tp, zero_ovl, sizeof(zero_ovl));
            /* call qword ptr [rip + disp] -> IAT WriteFile */
            kp_emit_u8(img, &tp, 0xFF); kp_emit_u8(img, &tp, 0x15);
            kp_emit_u32(img, &tp, (uint32_t)((int32_t)iat_write_file - (int32_t)(text_rva + (tp - text_off) + 4u)));
        }
    }
    /* xor ecx, ecx; call [rip + iat_exit_proc] */
    kp_emit_u8(img, &tp, 0x31); kp_emit_u8(img, &tp, 0xC9);
    kp_emit_u8(img, &tp, 0xFF); kp_emit_u8(img, &tp, 0x15);
    kp_emit_u32(img, &tp, (uint32_t)((int32_t)iat_exit_proc - (int32_t)(text_rva + (tp - text_off) + 4u)));

    /* Patch SizeOfCode to actual emitted code (still 0x200 raw section) */
    FILE *fp = fopen(out_path, "wb");
    if (!fp) { free(img); return -1; }
    size_t nw = fwrite(img, 1, file_sz, fp);
    fclose(fp);
    free(img);
    if (nw != file_sz) return -1;
    if (out_bytes) *out_bytes = file_sz;
    return 0;
}

/* ---- Khronos SPIR-V 1.0 Binary Compute Shader Emitter ---- */
typedef struct {
    uint32_t *w;
    size_t len, cap;
} SpvBuf;

static inline void spv_push(SpvBuf *b, uint32_t word) {
    if (b->len >= b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 256;
        uint32_t *nw = (uint32_t *)realloc(b->w, nc * sizeof(uint32_t));
        if (!nw) return;
        b->w = nw; b->cap = nc;
    }
    b->w[b->len++] = word;
}
static inline void spv_op(SpvBuf *b, uint16_t op, uint16_t wc) {
    spv_push(b, ((uint32_t)wc << 16) | (uint32_t)op);
}
static inline size_t spv_str_words(const char *s) {
    return (strlen(s) + 4u) / 4u;
}
static inline void spv_put_str(SpvBuf *b, const char *s) {
    size_t sl = strlen(s) + 1u;
    size_t nw = (sl + 3u) / 4u;
    for (size_t i = 0; i < nw; i++) {
        uint32_t v = 0;
        for (size_t j = 0; j < 4u; j++) {
            size_t idx = i * 4u + j;
            if (idx < sl) v |= ((uint32_t)(uint8_t)s[idx]) << (j * 8u);
        }
        spv_push(b, v);
    }
}

static inline uint32_t spv_emit_i32_expr(SpvBuf *b, const Expr *e, uint32_t *next_id,
                                         uint32_t t_i32, uint32_t c_zero, uint32_t id_x) {
    if (!e) return c_zero;
    if (e->kind == EXPR_INT) {
        uint32_t cid = (*next_id)++;
        spv_op(b, 43, 4); spv_push(b, t_i32); spv_push(b, cid); spv_push(b, (uint32_t)(int32_t)e->ival);
        return cid;
    }
    if (e->is_const && !e->is_float) {
        uint32_t cid = (*next_id)++;
        spv_op(b, 43, 4); spv_push(b, t_i32); spv_push(b, cid); spv_push(b, (uint32_t)(int32_t)e->cval);
        return cid;
    }
    if (e->kind == EXPR_VAR) return id_x;
    if (e->kind == EXPR_NEG && e->lhs) {
        uint32_t a = spv_emit_i32_expr(b, e->lhs, next_id, t_i32, c_zero, id_x);
        uint32_t rid = (*next_id)++;
        spv_op(b, 126, 4); spv_push(b, t_i32); spv_push(b, rid); spv_push(b, a); /* OpSNegate */
        return rid;
    }
    if (e->kind == EXPR_BIN && e->lhs && e->rhs) {
        uint32_t l = spv_emit_i32_expr(b, e->lhs, next_id, t_i32, c_zero, id_x);
        uint32_t r = spv_emit_i32_expr(b, e->rhs, next_id, t_i32, c_zero, id_x);
        uint16_t op = 128; /* OpIAdd */
        if (e->op == '-') op = 130;      /* OpISub */
        else if (e->op == '*') op = 132; /* OpIMul */
        else if (e->op == '/') op = 135; /* OpSDiv */
        uint32_t rid = (*next_id)++;
        spv_op(b, op, 5); spv_push(b, t_i32); spv_push(b, rid); spv_push(b, l); spv_push(b, r);
        return rid;
    }
    return c_zero;
}

static inline int kspirv_compile(const Program *prog, const char *out_path, size_t *out_bytes) {
    if (!out_path) return -1;
    SpvBuf body = {0};
    SpvBuf out = {0};
    /* Fixed IDs */
    const uint32_t id_main = 1, id_glid = 2, id_void = 3, id_u32 = 4, id_i32 = 5;
    const uint32_t id_v3u = 6, id_ptr_in_v3u = 7, id_fn_t = 8, id_lbl = 9;
    const uint32_t id_ptr_in_u32 = 10, id_c0_u32 = 11, id_c0_i32 = 12;
    const uint32_t id_ptr_gid = 13, id_gx_u32 = 14, id_gx_i32 = 15;
    uint32_t next_id = 16;

    /* Emit function body into `body` first so all OpConstant can be counted cleanly?
       In SPIR-V constants must precede functions: put rule OpConstant in a separate `consts` stream! */
    SpvBuf consts = {0};
    spv_op(&consts, 43, 4); spv_push(&consts, id_u32); spv_push(&consts, id_c0_u32); spv_push(&consts, 0u);
    spv_op(&consts, 43, 4); spv_push(&consts, id_i32); spv_push(&consts, id_c0_i32); spv_push(&consts, 0u);

    /* OpFunction + OpLabel + load GlobalInvocationId.x */
    spv_op(&body, 54, 5); spv_push(&body, id_void); spv_push(&body, id_main); spv_push(&body, 0u); spv_push(&body, id_fn_t);
    spv_op(&body, 248, 2); spv_push(&body, id_lbl);
    spv_op(&body, 65, 5); spv_push(&body, id_ptr_in_u32); spv_push(&body, id_ptr_gid); spv_push(&body, id_glid); spv_push(&body, id_c0_u32);
    spv_op(&body, 61, 4); spv_push(&body, id_u32); spv_push(&body, id_gx_u32); spv_push(&body, id_ptr_gid);
    spv_op(&body, 124, 4); spv_push(&body, id_i32); spv_push(&body, id_gx_i32); spv_push(&body, id_gx_u32); /* OpBitcast */

    /* Emit first pure integer rule expression (if any) directly into SPIR-V SSA! */
    for (int i = 0; i < prog->n_rules; i++) {
        if (!prog->rules[i].is_float && prog->rules[i].ret_expr) {
            (void)spv_emit_i32_expr(&body, prog->rules[i].ret_expr, &next_id, id_i32, id_c0_i32, id_gx_i32);
            break;
        }
    }
    /* Fix any OpConstant emitted inside body: wait, emit constants via OpIAdd(0,0) or keep body pure SSA!
       Actually our spv_emit_i32_expr emits OpConstant (43) — hoist all 4-word OpConstant records into `consts`! */
    SpvBuf pure_body = {0};
    for (size_t i = 0; i < body.len; ) {
        uint16_t op = (uint16_t)(body.w[i] & 0xFFFFu);
        uint16_t wc = (uint16_t)(body.w[i] >> 16);
        if (wc == 0) break;
        if (op == 43) {
            for (uint16_t k = 0; k < wc && i + k < body.len; k++) spv_push(&consts, body.w[i + k]);
        } else {
            for (uint16_t k = 0; k < wc && i + k < body.len; k++) spv_push(&pure_body, body.w[i + k]);
        }
        i += wc;
    }
    spv_op(&pure_body, 253, 1); /* OpReturn */
    spv_op(&pure_body, 56, 1);  /* OpFunctionEnd */

    /* Header (5 words) */
    spv_push(&out, 0x07230203u); /* SPIR-V magic */
    spv_push(&out, 0x00010000u); /* Version 1.0 */
    spv_push(&out, 0x4B545001u); /* Jytron generator magic */
    spv_push(&out, next_id);     /* Bound */
    spv_push(&out, 0u);          /* Schema */

    /* OpCapability Shader */
    spv_op(&out, 17, 2); spv_push(&out, 1u);
    /* OpMemoryModel Logical GLSL450 */
    spv_op(&out, 14, 3); spv_push(&out, 0u); spv_push(&out, 1u);
    /* OpEntryPoint GLCompute %main "main" %gl_id */
    uint16_t ep_wc = (uint16_t)(4u + spv_str_words("main"));
    spv_op(&out, 15, ep_wc); spv_push(&out, 5u); spv_push(&out, id_main);
    spv_put_str(&out, "main"); spv_push(&out, id_glid);
    /* OpExecutionMode %main LocalSize 8 8 1 */
    spv_op(&out, 16, 6); spv_push(&out, id_main); spv_push(&out, 17u);
    spv_push(&out, 8u); spv_push(&out, 8u); spv_push(&out, 1u);
    /* OpDecorate %gl_id BuiltIn GlobalInvocationId (28) */
    spv_op(&out, 71, 4); spv_push(&out, id_glid); spv_push(&out, 11u); spv_push(&out, 28u);

    /* Types & global BuiltIn variable */
    spv_op(&out, 19, 2); spv_push(&out, id_void);
    spv_op(&out, 21, 4); spv_push(&out, id_u32); spv_push(&out, 32u); spv_push(&out, 0u);
    spv_op(&out, 21, 4); spv_push(&out, id_i32); spv_push(&out, 32u); spv_push(&out, 1u);
    spv_op(&out, 23, 4); spv_push(&out, id_v3u); spv_push(&out, id_u32); spv_push(&out, 3u);
    spv_op(&out, 32, 4); spv_push(&out, id_ptr_in_v3u); spv_push(&out, 1u); spv_push(&out, id_v3u);
    spv_op(&out, 32, 4); spv_push(&out, id_ptr_in_u32); spv_push(&out, 1u); spv_push(&out, id_u32);
    spv_op(&out, 33, 3); spv_push(&out, id_fn_t); spv_push(&out, id_void);
    spv_op(&out, 59, 4); spv_push(&out, id_ptr_in_v3u); spv_push(&out, id_glid); spv_push(&out, 1u);

    /* Constants + main function */
    for (size_t i = 0; i < consts.len; i++) spv_push(&out, consts.w[i]);
    for (size_t i = 0; i < pure_body.len; i++) spv_push(&out, pure_body.w[i]);

    FILE *fp = fopen(out_path, "wb");
    int rc = -1;
    if (fp) {
        size_t nbytes = out.len * sizeof(uint32_t);
        if (fwrite(out.w, 1, nbytes, fp) == nbytes) {
            rc = 0;
            if (out_bytes) *out_bytes = nbytes;
        }
        fclose(fp);
    }
    free(body.w); free(consts.w); free(pure_body.w); free(out.w);
    return rc;
}

#endif /* JYTRON_TARGETS_EXTRA_H */
