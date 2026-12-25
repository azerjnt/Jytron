/*
 * jytron_wayland.c — Minimal zero-external-library Linux Wayland AF_UNIX wire client.
 * Speaks the binary Wayland protocol directly over UNIX domain sockets + SCM_RIGHTS:
 *   1. wl_display.get_registry (obj 1, op 1, new_id 2)
 *   2. wl_display.sync         (obj 1, op 0, new_id 3)
 *   3. Parse wl_registry.global events (wl_compositor, wl_shm, xdg_wm_base)
 *   4. wl_registry.bind for wl_compositor (id 4) & wl_shm (id 5)
 *   5. wl_compositor.create_surface (id 6)
 *   6. Allocate anonymous shared-memory framebuffer (memfd_create / tmpfile), fill ARGB8888
 *   7. wl_shm.create_pool (id 7) sending fd via SCM_RIGHTS ancillary cmsg
 *   8. wl_shm_pool.create_buffer (id 8, WL_SHM_FORMAT_ARGB8888 = 0)
 *   9. wl_surface.attach (id 6 -> id 8, 0, 0) + wl_surface.commit (id 6)
 *  10. Final wl_display.sync (id 9) and wait for wl_callback.done
 *
 * Designed for direct use against any Wayland compositor (or headless mock compositor
 * when WAYLAND_DISPLAY points to an AF_UNIX socket inside XDG_RUNTIME_DIR).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static void put32(uint8_t *b, size_t off, uint32_t v) {
    memcpy(b + off, &v, 4);
}
static uint32_t get32(const uint8_t *b, size_t off) {
    uint32_t v = 0;
    memcpy(&v, b + off, 4);
    return v;
}
static size_t wl_pad4(size_t n) { return (n + 3u) & ~3u; }

static int wl_send_msg(int fd, uint32_t obj_id, uint16_t opcode,
                       const uint8_t *payload, size_t plen, int pass_fd) {
    size_t total = 8u + plen;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -1;
    put32(buf, 0, obj_id);
    put32(buf, 4, ((uint32_t)total << 16) | (uint32_t)opcode);
    if (plen) memcpy(buf + 8, payload, plen);

    struct iovec iov = { .iov_base = buf, .iov_len = total };
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    uint8_t cbuf[CMSG_SPACE(sizeof(int))];
    if (pass_fd >= 0) {
        memset(cbuf, 0, sizeof(cbuf));
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type = SCM_RIGHTS;
        cm->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
    }
    ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
    free(buf);
    return (n == (ssize_t)total) ? 0 : -1;
}

static ssize_t wl_recv_exact(int fd, uint8_t *dst, size_t want) {
    size_t got = 0;
    while (got < want) {
        ssize_t n = recv(fd, dst + got, want - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return (ssize_t)got;
        got += (size_t)n;
    }
    return (ssize_t)got;
}

static size_t wl_append_str(uint8_t *p, size_t pos, const char *s) {
    uint32_t sl = (uint32_t)(strlen(s) + 1u);
    put32(p, pos, sl); pos += 4u;
    size_t pad = wl_pad4(sl);
    memset(p + pos, 0, pad);
    memcpy(p + pos, s, sl);
    return pos + pad;
}

static int wl_bind_global(int fd, uint32_t reg_id, uint32_t name,
                          const char *iface, uint32_t ver, uint32_t new_id) {
    uint8_t p[128];
    size_t pos = 0;
    put32(p, pos, name); pos += 4u;
    pos = wl_append_str(p, pos, iface);
    put32(p, pos, ver); pos += 4u;
    put32(p, pos, new_id); pos += 4u;
    return wl_send_msg(fd, reg_id, 0 /* bind */, p, pos, -1);
}

static int make_shm_fd(size_t sz) {
    int fd = -1;
#ifdef MFD_CLOEXEC
    fd = memfd_create("jytron-wl-shm", MFD_CLOEXEC);
#endif
    if (fd < 0) {
        char tmpl[] = "/tmp/jytron-wl-XXXXXX";
        fd = mkstemp(tmpl);
        if (fd >= 0) unlink(tmpl);
    }
    if (fd >= 0 && ftruncate(fd, (off_t)sz) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int wl_connect_socket(void) {
    const char *disp = getenv("WAYLAND_DISPLAY");
    const char *xrd = getenv("XDG_RUNTIME_DIR");
    if (!disp || !*disp) disp = "wayland-0";
    char path[256];
    if (disp[0] == '/') snprintf(path, sizeof(path), "%s", disp);
    else if (xrd && *xrd) snprintf(path, sizeof(path), "%s/%s", xrd, disp);
    else snprintf(path, sizeof(path), "/tmp/%s", disp);

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return -1; }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "wayland socket path too long: %s\n", path);
        close(fd);
        return -1;
    }
    strcpy(addr.sun_path, path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "wayland connect(%s) failed: %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

int main(int argc, char **argv) {
    int width = 16, height = 16;
    if (argc >= 3) { width = atoi(argv[1]); height = atoi(argv[2]); }
    if (width <= 0 || height <= 0 || width > 1024 || height > 1024) {
        fprintf(stderr, "invalid dimensions %dx%d\n", width, height);
        return 2;
    }

    int fd = wl_connect_socket();
    if (fd < 0) return 1;

    const uint32_t obj_display = 1, obj_registry = 2, obj_sync1 = 3;
    const uint32_t obj_compositor = 4, obj_shm = 5, obj_surface = 6;
    const uint32_t obj_pool = 7, obj_buffer = 8, obj_sync2 = 9;

    uint8_t p[64];
    put32(p, 0, obj_registry);
    if (wl_send_msg(fd, obj_display, 1 /* get_registry */, p, 4, -1) != 0) return 1;
    put32(p, 0, obj_sync1);
    if (wl_send_msg(fd, obj_display, 0 /* sync */, p, 4, -1) != 0) return 1;

    uint32_t comp_name = 0, comp_ver = 0, shm_name = 0, shm_ver = 0, xdg_name = 0;
    int got_comp = 0, got_shm = 0, got_xdg = 0, sync_done = 0;

    while (!sync_done) {
        uint8_t hdr[8];
        if (wl_recv_exact(fd, hdr, 8) != 8) { fprintf(stderr, "wayland EOF during registry\n"); close(fd); return 1; }
        uint32_t sender = get32(hdr, 0);
        uint32_t word = get32(hdr, 4);
        uint32_t msz = word >> 16;
        uint16_t mop = (uint16_t)(word & 0xFFFFu);
        if (msz < 8 || msz > 4096) { fprintf(stderr, "bad msg size %u\n", msz); close(fd); return 1; }
        size_t plen = msz - 8;
        uint8_t body[4096];
        if (plen && wl_recv_exact(fd, body, plen) != (ssize_t)plen) { close(fd); return 1; }

        if (sender == obj_registry && mop == 0 /* global */ && plen >= 12) {
            uint32_t gname = get32(body, 0);
            uint32_t slen = get32(body, 4);
            size_t spad = wl_pad4(slen);
            if (slen > 0 && 8 + spad + 4 <= plen) {
                char iface[128];
                size_t cl = slen - 1 < sizeof(iface) - 1 ? slen - 1 : sizeof(iface) - 1;
                memcpy(iface, body + 8, cl); iface[cl] = '\0';
                uint32_t gver = get32(body, 8 + spad);
                if (strcmp(iface, "wl_compositor") == 0) { got_comp = 1; comp_name = gname; comp_ver = gver; }
                else if (strcmp(iface, "wl_shm") == 0) { got_shm = 1; shm_name = gname; shm_ver = gver; }
                else if (strcmp(iface, "xdg_wm_base") == 0) { got_xdg = 1; xdg_name = gname; }
            }
        } else if (sender == obj_sync1 && mop == 0 /* done */) {
            sync_done = 1;
        } else if (sender == obj_display && mop == 0 /* error */) {
            fprintf(stderr, "wl_display.error received\n"); close(fd); return 1;
        }
    }

    if (!got_comp || !got_shm) {
        fprintf(stderr, "missing globals: wl_compositor=%d wl_shm=%d\n", got_comp, got_shm);
        close(fd);
        return 1;
    }

    if (wl_bind_global(fd, obj_registry, comp_name, "wl_compositor", comp_ver < 4 ? comp_ver : 4, obj_compositor) != 0) return 1;
    if (wl_bind_global(fd, obj_registry, shm_name, "wl_shm", shm_ver < 1 ? shm_ver : 1, obj_shm) != 0) return 1;

    put32(p, 0, obj_surface);
    if (wl_send_msg(fd, obj_compositor, 0 /* create_surface */, p, 4, -1) != 0) return 1;

    size_t stride = (size_t)width * 4u;
    size_t buf_sz = stride * (size_t)height;
    int shm_fd = make_shm_fd(buf_sz);
    if (shm_fd < 0) { perror("make_shm_fd"); close(fd); return 1; }
    uint32_t *pix = (uint32_t *)mmap(NULL, buf_sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (pix == MAP_FAILED) { perror("mmap"); close(shm_fd); close(fd); return 1; }
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t r = (uint8_t)((x * 255) / (width > 1 ? width - 1 : 1));
            uint8_t g = (uint8_t)((y * 255) / (height > 1 ? height - 1 : 1));
            uint8_t b = 0x5Au;
            pix[y * width + x] = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
    }
    munmap(pix, buf_sz);

    /* wl_shm.create_pool(new_id, fd [via SCM_RIGHTS], size) */
    put32(p, 0, obj_pool);
    put32(p, 4, (uint32_t)buf_sz);
    if (wl_send_msg(fd, obj_shm, 0 /* create_pool */, p, 8, shm_fd) != 0) { close(shm_fd); close(fd); return 1; }
    close(shm_fd);

    /* wl_shm_pool.create_buffer(new_id, offset=0, width, height, stride, format=ARGB8888(0)) */
    put32(p, 0, obj_buffer);
    put32(p, 4, 0u);
    put32(p, 8, (uint32_t)width);
    put32(p, 12, (uint32_t)height);
    put32(p, 16, (uint32_t)stride);
    put32(p, 20, 0u); /* WL_SHM_FORMAT_ARGB8888 */
    if (wl_send_msg(fd, obj_pool, 0 /* create_buffer */, p, 24, -1) != 0) { close(fd); return 1; }

    /* wl_surface.attach(buffer, 0, 0) + wl_surface.commit() */
    put32(p, 0, obj_buffer);
    put32(p, 4, 0u);
    put32(p, 8, 0u);
    if (wl_send_msg(fd, obj_surface, 1 /* attach */, p, 12, -1) != 0) { close(fd); return 1; }
    if (wl_send_msg(fd, obj_surface, 6 /* commit */, NULL, 0, -1) != 0) { close(fd); return 1; }

    /* Final roundtrip sync */
    put32(p, 0, obj_sync2);
    if (wl_send_msg(fd, obj_display, 0 /* sync */, p, 4, -1) != 0) { close(fd); return 1; }
    int final_done = 0;
    while (!final_done) {
        uint8_t hdr[8];
        if (wl_recv_exact(fd, hdr, 8) != 8) break;
        uint32_t sender = get32(hdr, 0);
        uint32_t word = get32(hdr, 4);
        uint32_t msz = word >> 16;
        uint16_t mop = (uint16_t)(word & 0xFFFFu);
        size_t plen = msz > 8 ? msz - 8 : 0;
        uint8_t body[4096];
        if (plen && plen <= sizeof(body)) wl_recv_exact(fd, body, plen);
        if (sender == obj_sync2 && mop == 0) final_done = 1;
    }

    close(fd);
    printf("WL_CLIENT_OK comp=%u shm=%u xdg=%d(%u) %dx%d buf=%zu sync2=%d\n",
           comp_name, shm_name, got_xdg, xdg_name, width, height, buf_sz, final_done);
    return final_done ? 0 : 1;
}
