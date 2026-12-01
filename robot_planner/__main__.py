"""Run the Robot Planner service using an application-local Python runtime."""

import argparse
import os
from pathlib import Path
import uvicorn

from .api import create_app, default_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--https", action="store_true")
    parser.add_argument("--data", type=Path, default=default_data())
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--engine", choices=["dora", "in-process"], default="dora")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    # OS-held lock prevents two API processes from dispatching against one data directory.
    lock = (args.data / "service.lock").open("a+b")
    lock.seek(0)
    lock.write(b"1")
    lock.flush()
    lock.seek(0)
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Robot Planner is already running for this data directory")
    ssl_options = {}
    if args.https:
        from .tls import ensure_tls

        certificate, key, _ = ensure_tls(args.data)
        ssl_options = {"ssl_certfile": str(certificate), "ssl_keyfile": str(key)}
    uvicorn.run(
        create_app(
            args.data,
            args.frontend,
            dora=args.engine == "dora",
            telemetry=True,
        ),
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        **ssl_options,
    )
    lock.close()


if __name__ == "__main__":
    main()
