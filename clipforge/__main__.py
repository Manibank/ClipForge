"""
ClipForge entry point: python -m clipforge [flags]
"""
from __future__ import annotations

import sys


def main() -> None:
    from clipforge.launcher import run
    run(sys.argv[1:])


if __name__ == "__main__":
    main()
