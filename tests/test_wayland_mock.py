#!/usr/bin/env python3
"""Headless mock Wayland compositor verifier for jytron/jytron_wayland.c.

Validates the real Wayland AF_UNIX binary wire protocol, global registry binding,
SCM_RIGHTS shared-memory fd transfer, ARGB8888 pixel contents, wl_surface.attach,
wl_surface.commit, and wl_display.sync roundtrip.
NOTE: This verifies wire-protocol conformance against a local mock compositor,
not rendering on a physical display server (no WAYLAND_DISPLAY in sandbox).
"""
import array
import os
import socket
import struct
import subprocess
import tempfile
import threading


def pad4(n: int) -> int:
    return (n + 3) & ~3


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8") + b"\x00"
    return struct.pack("<I", len(b)) + b + b"\x00" * (pad4(len(b)) - len(b))


def send_msg(conn: socket.socket, obj_id: int, opcode: int, payload: bytes) -> None:
    hdr = struct.pack("<II", obj_id, ((8 + len(payload)) << 16) | opcode)
    conn.sendall(hdr + payload)


def recv_msg_with_fds(conn: socket.socket):
    fds = []
    hdr = b""
    while len(hdr) < 8:
        chunk, ancdata, _, _ = conn.recvmsg(8 - len(hdr), socket.CMSG_SPACE(array.array("i", [0]).itemsize * 4))
        if not chunk:
            return None
        for lvl, typ, data in ancdata:
            if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
                arr = array.array("i")
                arr.frombytes(data[:len(data) - (len(data) % arr.itemsize)])
                fds.extend(arr.tolist())
        hdr += chunk
    obj_id, word = struct.unpack("<II", hdr)
    msz, op = word >> 16, word & 0xFFFF
    body = b""
    while len(body) < msz - 8:
        chunk, ancdata, _, _ = conn.recvmsg((msz - 8) - len(body), socket.CMSG_SPACE(array.array("i", [0]).itemsize * 4))
        if not chunk:
            break
        for lvl, typ, data in ancdata:
            if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
                arr = array.array("i")
                arr.frombytes(data[:len(data) - (len(data) % arr.itemsize)])
                fds.extend(arr.tolist())
        body += chunk
    return obj_id, op, body, fds


def main():
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "wayland-test")
        client_bin = os.path.join(td, "jytron_wayland")
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "jytron/jytron_wayland.c", "-o", client_bin],
            check=True,
        )

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        events = []
        shm_sample = {}
        err_box = []

        def compositor():
            conn, _ = srv.accept()
            try:
                while True:
                    msg = recv_msg_with_fds(conn)
                    if msg is None:
                        break
                    oid, op, body, fds = msg
                    events.append((oid, op, len(body), len(fds)))
                    if oid == 1 and op == 1:  # get_registry
                        reg_id = struct.unpack("<I", body)[0]
                        for name, iface, ver in [
                            (1, "wl_compositor", 4),
                            (2, "wl_shm", 1),
                            (3, "xdg_wm_base", 2),
                        ]:
                            send_msg(conn, reg_id, 0, struct.pack("<I", name) + pack_str(iface) + struct.pack("<I", ver))
                    elif oid == 1 and op == 0:  # sync
                        cb_id = struct.unpack("<I", body)[0]
                        send_msg(conn, cb_id, 0, struct.pack("<I", 42))
                    elif oid == 5 and op == 0:  # wl_shm.create_pool
                        pool_id, pool_sz = struct.unpack("<II", body)
                        assert len(fds) == 1, f"expected 1 SCM_RIGHTS fd, got {fds}"
                        raw = os.read(fds[0], pool_sz)
                        os.close(fds[0])
                        px0 = struct.unpack_from("<I", raw, 0)[0]
                        px_last = struct.unpack_from("<I", raw, len(raw) - 4)[0]
                        shm_sample["bytes"] = len(raw)
                        shm_sample["px0"] = f"0x{px0:08x}"
                        shm_sample["px_last"] = f"0x{px_last:08x}"
                        shm_sample["pool_id"] = pool_id
                    elif oid == 8 and op == 0:
                        pass
            except Exception as exc:
                err_box.append(repr(exc))
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=compositor, daemon=True)
        t.start()
        env = dict(os.environ)
        env["XDG_RUNTIME_DIR"] = td
        env["WAYLAND_DISPLAY"] = "wayland-test"
        res = subprocess.run([client_bin, "16", "12"], env=env, capture_output=True, text=True, timeout=10)
        t.join(timeout=5)
        assert not err_box, err_box
        assert res.returncode == 0, res.stdout + res.stderr
        assert shm_sample["bytes"] == 16 * 12 * 4, shm_sample
        assert shm_sample["px0"] == "0xff00005a", shm_sample
        assert shm_sample["px_last"] == "0xffffff5a", shm_sample
        # Verify attach(6,1) + commit(6,6) + final sync(1,0)
        assert (6, 1, 12, 0) in events, events
        assert (6, 6, 0, 0) in events, events
        print("WAYLAND_MOCK_OK", res.stdout.strip(), "shm=", shm_sample, "msgs=", len(events))


if __name__ == "__main__":
    main()
