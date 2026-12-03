#!/usr/bin/env python3
"""Tiny HTTP CONNECT proxy whose outgoing sockets are bound to a chosen network interface.

Dev-box helper only (never used in images): the wired NIC of the dev host is throttled, so
`HTTPS_PROXY=http://127.0.0.1:18888` routes pip / huggingface_hub traffic out through Wi-Fi
without changing system routes. Usage: netproxy.py <interface> [port]
"""
import asyncio
import socket
import sys

IFACE = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18888


async def pipe(r, w):
    try:
        while data := await r.read(1 << 16):
            w.write(data)
            await w.drain()
    except Exception:
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(cr, cw):
    try:
        head = await cr.readuntil(b"\r\n\r\n")
        method, target, _ = head.split(b"\r\n", 1)[0].decode().split(" ", 2)
        if method != "CONNECT":
            cw.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            await cw.drain(); cw.close(); return
        host, port = target.rsplit(":", 1)
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(host, int(port), family=socket.AF_INET, type=socket.SOCK_STREAM)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, IFACE.encode())
        sock.setblocking(False)
        await loop.sock_connect(sock, infos[0][4])
        sr, sw = await asyncio.open_connection(sock=sock)
        cw.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await cw.drain()
        await asyncio.gather(pipe(cr, sw), pipe(sr, cw))
    except Exception:
        cw.close()


async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", PORT)
    print(f"netproxy on 127.0.0.1:{PORT} via {IFACE}", flush=True)
    async with srv:
        await srv.serve_forever()


asyncio.run(main())
