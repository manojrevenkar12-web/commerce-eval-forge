"""forge dev | heldout --confirm | report | check | serve | hub build | hub push --namespace <user>"""
from __future__ import annotations

import argparse
import json
import sys

from .paths import REPORTS


def _write(name: str, data: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="forge", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev", help="every release candidate through every design on the development quarters")
    h = sub.add_parser("heldout", help="run once on the held-out quarters and lock the result")
    h.add_argument("--confirm", action="store_true")
    sub.add_parser("report", help="regenerate README.md and the console data from reports/")
    sub.add_parser("check", help="check the claims, the task specs and the held-out lock")
    s = sub.add_parser("serve", help="run the HTTP service (uvicorn)")
    s.add_argument("--port", type=int, default=8080)
    hb = sub.add_parser("hub", help="build or upload the Hugging Face dataset, model and Space")
    hsub = hb.add_subparsers(dest="hub_cmd", required=True)
    hsub.add_parser("build", help="write hub_build/{dataset,model,space} and reports/hub.json")
    hp = hsub.add_parser("push", help="upload hub_build/ with the token from `hf auth login`")
    hp.add_argument("--namespace", default="Manoj241991", help="your Hugging Face username or organisation")
    hp.add_argument("--private", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "dev":
        from .lab.study import run_split
        _write("dev.json", run_split("dev"))
    elif args.cmd == "heldout":
        from .lab import lock
        from .lab.study import run_split
        if (REPORTS / "heldout.lock").exists():
            print("held-out already ran; see docs/HELDOUT_LOG.md", file=sys.stderr)
            return 1
        if not args.confirm:
            print("held-out runs once. Re-run with --confirm after configs/evals.yml is final.", file=sys.stderr)
            return 1
        _write("heldout.json", run_split("heldout"))
        lock.write()
    elif args.cmd == "report":
        from .lab.report import render
        render()
    elif args.cmd == "check":
        from .lab.report import check
        return check()
    elif args.cmd == "hub":
        from .hub import publish
        if args.hub_cmd == "build":
            s = publish.build_all()
            print(json.dumps({"counts": s["counts"], "model": s["model"]}, indent=1), file=sys.stderr)
        else:
            publish.push(args.namespace, private=args.private)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("forge.service.app:app", host="0.0.0.0", port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
