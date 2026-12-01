"""
ClipForge entry point: python -m clipforge [command] [flags]
Commands: doctor [--quick|--full], repair, eval, or default REPL launch.
"""
from __future__ import annotations

import sys


def main() -> None:
    from clipforge.launcher import run
    code = run(sys.argv[1:])
    if isinstance(code, int) and code != 0:
        sys.exit(code)


if __name__ == "__main__":
    main()
