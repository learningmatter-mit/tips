"""python -m tips.fit FIT [ARGS ...], FIT being base, r2scan, experimental or alloy."""

import importlib
import sys

FITS = ("base", "r2scan", "experimental", "alloy")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in FITS:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    return importlib.import_module(f"tips.fit.{argv[0]}").main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
