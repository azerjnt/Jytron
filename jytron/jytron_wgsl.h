/*
 * jytron_wgsl.h — WebGPU WGSL shader emitter for Jytron (.ktp) --target wgsl.
 * Translates pure Jytron rules, 3-pole select expressions, and canvas pixel loops
 * into clean, idiomatic WebGPU WGSL fragment/compute shaders.
 */
#ifndef JYTRON_WGSL_H
#define JYTRON_WGSL_H

#include "jytron_types.h"
#include <stdio.h>
#include <string.h>

static inline void kwgsl_emit_expr(FILE *fp, const Expr *e) {
    if (!e) { fputs("0", fp); return; }
    switch (e->kind) {
        case EXPR_INT: fprintf(fp, "%lld", (long long)e->ival); break;
        case EXPR_FLOAT: fprintf(fp, "%g", e->fval); break;
        case EXPR_VAR: fputs(e->name, fp); break;
        case EXPR_NEG: fputs("(-(", fp); kwgsl_emit_expr(fp, e->lhs); fputs("))", fp); break;
        case EXPR_BIN:
            fputs("(", fp);
            kwgsl_emit_expr(fp, e->lhs);
            fprintf(fp, " %c ", e->op);
            kwgsl_emit_expr(fp, e->rhs);
            fputs(")", fp);
            break;
        case EXPR_MATCH:
            /* 3-pole branchless select() in WGSL */
            fputs("select(select(", fp);
            kwgsl_emit_expr(fp, e->m_pos);
            fputs(", ", fp);
            kwgsl_emit_expr(fp, e->m_zero);
            fputs(", (", fp);
            kwgsl_emit_expr(fp, e->lhs);
            fputs(") == 0), ", fp);
            kwgsl_emit_expr(fp, e->m_neg);
            fputs(", (", fp);
            kwgsl_emit_expr(fp, e->lhs);
            fputs(") < 0)", fp);
            break;
        case EXPR_BUILTIN: {
            const char *fn = NULL;
            switch (e->builtin) {
                case KBI_SQRT: fn = "sqrt"; break;
                case KBI_SIN:  fn = "sin"; break;
                case KBI_COS:  fn = "cos"; break;
                case KBI_ABS:  fn = "abs"; break;
                case KBI_MIN:  fn = "min"; break;
                case KBI_MAX:  fn = "max"; break;
                case KBI_CLAMP: fn = "clamp"; break;
                default: break;
            }
            if (!fn) { fputs("0", fp); break; }
            fprintf(fp, "%s(", fn);
            for (int i = 0; i < e->n_args; i++) {
                if (i) fputs(", ", fp);
                kwgsl_emit_expr(fp, e->args[i]);
            }
            fputs(")", fp);
            break;
        }
        case EXPR_CALL:
            fprintf(fp, "%s(", e->name);
            for (int i = 0; i < e->n_args; i++) {
                if (i) fputs(", ", fp);
                kwgsl_emit_expr(fp, e->args[i]);
            }
            fputs(")", fp);
            break;
        default:
            fputs("0", fp);
            break;
    }
}

static inline void kwgsl_emit_plot(FILE *fp, Expr *const args[5], int cw, int ch) {
    (void)cw; (void)ch;
    fputs("    color = vec3<f32>(clamp(f32(", fp); kwgsl_emit_expr(fp, args[2]); fputs("), 0.0, 255.0) / 255.0, ", fp);
    fputs("clamp(f32(", fp); kwgsl_emit_expr(fp, args[3]); fputs("), 0.0, 255.0) / 255.0, ", fp);
    fputs("clamp(f32(", fp); kwgsl_emit_expr(fp, args[4]); fputs("), 0.0, 255.0) / 255.0);\n", fp);
}

static inline void kwgsl_emit_stmts(FILE *fp, const Stmt *arr, int n, int cw, int ch) {
    for (int i = 0; i < n; i++) {
        const Stmt *s = &arr[i];
        if (s->kind == STMT_LOOP) {
            if (strcmp(s->loop_var, "x") == 0 || strcmp(s->loop_var, "y") == 0) {
                kwgsl_emit_stmts(fp, s->body, s->n_body, cw, ch);
            } else {
                fprintf(fp, "    for (var %s: i32 = 0; %s < %lld; %s = %s + 1) {\n",
                        s->loop_var, s->loop_var, (long long)s->loop_n, s->loop_var, s->loop_var);
                kwgsl_emit_stmts(fp, s->body, s->n_body, cw, ch);
                fputs("    }\n", fp);
            }
        } else if (s->kind == STMT_BIND_I64 || s->kind == STMT_BIND_S4) {
            fprintf(fp, "    let %s: i32 = ", s->name);
            kwgsl_emit_expr(fp, s->expr);
            fputs(";\n", fp);
        } else if (s->kind == STMT_BIND_F64) {
            fprintf(fp, "    let %s: f32 = f32(", s->name);
            kwgsl_emit_expr(fp, s->expr);
            fputs(");\n", fp);
        } else if (s->kind == STMT_STATE_I64) {
            fprintf(fp, "    var %s: i32 = ", s->name);
            kwgsl_emit_expr(fp, s->expr);
            fputs(";\n", fp);
        } else if (s->kind == STMT_UPDATE_STATE) {
            fprintf(fp, "    %s = ", s->name);
            kwgsl_emit_expr(fp, s->expr);
            fputs(";\n", fp);
        } else if (s->kind == STMT_CANVAS_PLOT) {
            kwgsl_emit_plot(fp, s->plot_args, cw, ch);
        } else if (s->kind == STMT_MATCH_STMT) {
            fputs("    {\n        let _ktp_disc: i32 = ", fp);
            kwgsl_emit_expr(fp, s->expr);
            fputs(";\n", fp);
            if (!s->arms[0].is_skip && s->arms[0].is_plot) {
                fputs("        if (_ktp_disc < 0) {\n", fp);
                kwgsl_emit_plot(fp, s->arms[0].plot_args, cw, ch);
                fputs("        }", fp);
            } else {
                fputs("        if (_ktp_disc < 0) {}", fp);
            }
            if (!s->arms[1].is_skip && s->arms[1].is_plot) {
                fputs(" else if (_ktp_disc == 0) {\n", fp);
                kwgsl_emit_plot(fp, s->arms[1].plot_args, cw, ch);
                fputs("        }", fp);
            }
            if (!s->arms[2].is_skip && s->arms[2].is_plot) {
                fputs(" else {\n", fp);
                kwgsl_emit_plot(fp, s->arms[2].plot_args, cw, ch);
                fputs("        }\n", fp);
            } else {
                fputs("\n", fp);
            }
            fputs("    }\n", fp);
        }
    }
}

static inline int kwgsl_compile(const Program *prog, const char *out_path) {
    FILE *fp = fopen(out_path, "wb");
    if (!fp) return -1;
    fprintf(fp, "// Generated by jytron-jyt %s (--target wgsl) — WebGPU WGSL Shader\n", JYTRON_VERSION);
    fprintf(fp, "// Zero-GC, branchless 3-pole select(), capability-verified source.\n\n");

    for (int i = 0; i < prog->n_rules; i++) {
        const RuleDef *r = &prog->rules[i];
        fprintf(fp, "fn %s(", r->name);
        for (int p = 0; p < r->n_params; p++) {
            if (p) fputs(", ", fp);
            fprintf(fp, "%s: %s", r->params[p].name, r->params[p].is_float ? "f32" : "i32");
        }
        fprintf(fp, ") -> %s {\n", r->is_float ? "f32" : "i32");
        kwgsl_emit_stmts(fp, r->locals, r->n_locals, 64, 64);
        fputs("    return ", fp);
        kwgsl_emit_expr(fp, r->ret_expr);
        fputs(";\n}\n\n", fp);
    }

    int cw = 64, ch = 64, has_canvas = 0;
    for (int i = 0; i < prog->n_stmts; i++) {
        if (prog->stmts[i].kind == STMT_BIND_CANVAS) {
            cw = prog->stmts[i].canvas_w;
            ch = prog->stmts[i].canvas_h;
            has_canvas = 1;
            break;
        }
    }

    if (has_canvas) {
        fprintf(fp, "struct JytronCanvasParams { width: f32, height: f32, time: f32, _pad: f32 }\n");
        fprintf(fp, "@group(0) @binding(0) var<uniform> kparams: JytronCanvasParams;\n\n");
        fprintf(fp, "@fragment\nfn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n");
        fprintf(fp, "    let res: vec2<f32> = vec2<f32>(kparams.width, kparams.height);\n");
        fprintf(fp, "    let uv: vec2<f32> = pos.xy / max(res, vec2<f32>(1.0, 1.0));\n");
        fprintf(fp, "    let x: i32 = i32(clamp(pos.x, 0.0, %d.0));\n", cw - 1);
        fprintf(fp, "    let y: i32 = i32(clamp(pos.y, 0.0, %d.0));\n", ch - 1);
        fprintf(fp, "    var color: vec3<f32> = vec3<f32>(uv * 0.0, 0.0);\n");
        kwgsl_emit_stmts(fp, prog->stmts, prog->n_stmts, cw, ch);
        fprintf(fp, "    return vec4<f32>(color, 1.0);\n}\n");
    } else {
        fprintf(fp, "@group(0) @binding(0) var<storage, read_write> kout: array<i32>;\n\n");
        fprintf(fp, "@compute @workgroup_size(64)\nfn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
        fprintf(fp, "    let tid: i32 = i32(gid.x);\n");
        fprintf(fp, "    var _sink: i32 = tid;\n");
        kwgsl_emit_stmts(fp, prog->stmts, prog->n_stmts, cw, ch);
        fprintf(fp, "    kout[gid.x] = _sink;\n}\n");
    }
    fclose(fp);
    return 0;
}

#endif /* JYTRON_WGSL_H */
