# SPDX-License-Identifier: Apache-2.0
"""Load even the fake SDK only after the protocol has reserved stdout."""

from rp_driver_kit import serve


def create_driver():
    from implementation import FakeDriver
    return FakeDriver()


if __name__ == "__main__":
    serve(create_driver)
