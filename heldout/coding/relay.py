"""Runs in the forwarder container: a plain TCP relay from 0.0.0.0:8081 (the one port published to the host, on
127.0.0.1) to `opencode serve` at opencode:4096 on the internal network. The system container has no published port
and no route out; this relay is how the host adapter reaches its HTTP API.

    python /relay.py [listen_port] [target_host] [target_port]
"""
import socket
import sys
import threading


def pipe(src, dst):
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def serve(client, host, port):
    try:
        remote = socket.create_connection((host, port), timeout=10)
    except OSError:
        client.close()
        return
    remote.settimeout(None)
    threading.Thread(target=pipe, args=(remote, client), daemon=True).start()
    pipe(client, remote)


def main():
    listen, host, port = int(sys.argv[1]) if len(sys.argv) > 1 else 8081, sys.argv[2] if len(sys.argv) > 2 else "opencode", \
        int(sys.argv[3]) if len(sys.argv) > 3 else 4096
    srv = socket.create_server(("0.0.0.0", listen), reuse_port=False)
    while True:
        client, _ = srv.accept()
        threading.Thread(target=serve, args=(client, host, port), daemon=True).start()


if __name__ == "__main__":
    main()
