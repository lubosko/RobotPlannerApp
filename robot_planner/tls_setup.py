"""Provision Robot Planner HTTPS material before service installation."""

import argparse
from pathlib import Path

from .api import default_data
from .tls import ensure_tls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_data())
    args = parser.parse_args()
    certificate, key, authority = ensure_tls(args.data)
    print(authority)
    print(certificate)
    print(key)


if __name__ == "__main__":
    main()
