"""TCP relay in the forwarder's container: the host reaches DeerFlow's Gateway through a port published on this
container, because the system container sits on an --internal network that publishes nothing.

    python relay.py LISTEN_PORT TARGET_HOST TARGET_PORT
"""
import socket
import sys
import threading


def pipe(src: socket.socket, dst: socket.socket) -> None:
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


def serve(client: socket.socket, target: tuple[str, int]) -> None:
    try:
        upstream = socket.create_connection(target, timeout=10)
    except OSError:
        client.close()
        return
    upstream.settimeout(None)
    threading.Thread(target=pipe, args=(upstream, client), daemon=True).start()
    pipe(client, upstream)


def main() -> None:
    port, target = int(sys.argv[1]), (sys.argv[2], int(sys.argv[3]))
    srv = socket.create_server(("0.0.0.0", port))
    while True:
        client, _ = srv.accept()
        threading.Thread(target=serve, args=(client, target), daemon=True).start()


if __name__ == "__main__":
    main()
