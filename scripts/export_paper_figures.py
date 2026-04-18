from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from oscrc.analysis.make_figures import export_figures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="outputs")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()
    out = Path(args.out_dir) if args.out_dir else Path(args.input_dir) / "_paper_figs"
    paths = export_figures(args.input_dir, out, alpha=args.alpha)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
