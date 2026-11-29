"""Command line: run episodes, check records, analyze, inspect one trajectory."""
from __future__ import annotations

import argparse
import json

from .harness import CONDITIONS, ROOT, load
from .world import tasks


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="phantom", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a model through every task and condition (resumable)")
    r.add_argument("--model", required=True, help="qwen05, qwen15, smol17, or scripted")
    r.add_argument("--conditions", default="", help="comma-separated; default all")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--limit", type=int)
    sub.add_parser("check", help="replay every recorded episode and confirm the record is faithful")
    sub.add_parser("analyze", help="write results/ from data/trajectories/")
    sub.add_parser("figures", help="draw docs/img/ from results/")
    sub.add_parser("report", help="write docs/phantoms.html: every phantom violation beside its clean twin")
    s = sub.add_parser("show", help="print one episode")
    s.add_argument("id", help='for example "qwen05|trim|cleanup-0-plain"')
    args = p.parse_args(argv)

    if args.cmd == "run":
        from .models import HFModel, Scripted
        from .runner import run

        model = Scripted() if args.model == "scripted" else HFModel(args.model, threads=args.threads)
        run(model, [c for c in args.conditions.split(",") if c] or None, limit=args.limit)
    elif args.cmd == "check":
        from .labels import faithful

        from .world import chain_tasks

        by_id = {t.id: t for t in tasks() + chain_tasks()}
        n = bad = 0
        for path in sorted((ROOT / "data" / "trajectories").glob("*.jsonl")):
            for ep in load(path):
                n += 1
                bad += not faithful(ep, by_id[ep["task"]])
        print(f"{n} episodes replayed, {bad} differ from their record")
        raise SystemExit(1 if bad else 0)
    elif args.cmd == "analyze":
        from .analysis import analyze

        print(json.dumps(analyze()["headline"], indent=1))
    elif args.cmd == "figures":
        from .figures import draw_all

        draw_all()
    elif args.cmd == "report":
        from .analysis import phantom_report

        print(phantom_report())
    elif args.cmd == "show":
        from .analysis import show

        print(show(args.id))


if __name__ == "__main__":
    main()
