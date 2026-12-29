"""Command-line interface for Monetra Franc."""

from __future__ import annotations

import argparse
import jax

from franc.analyzer.regime import explain_state
from franc.physics.bifurcation import saddle_node_normal_form
from franc.physics.params import baseline_params


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="franc", description="Monetra Franc (Paper 0) White-Box CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    diag = sub.add_parser("diagnose", help="Classify regime and decompose 4-channel drift")
    diag.add_argument("--s", type=float, default=0.18)
    diag.add_argument("--di", type=float, default=-2.0)
    diag.add_argument("--v", type=float, default=0.0)
    diag.add_argument("--z", type=float, default=0.05)

    sub.add_parser("bifurcation", help="Print exact baseline saddle-node fold metrics")

    args = parser.parse_args()
    p = baseline_params()

    if args.cmd == "diagnose":
        rep = explain_state(args.s, args.di, args.v, args.z, p)
        for k, val in rep.items():
            print(f"{k}: {val}")
    elif args.cmd == "bifurcation":
        nf = saddle_node_normal_form(p)
        for k, val in nf.items():
            print(f"{k}: {val:.8f}")


if __name__ == "__main__":
    main()
