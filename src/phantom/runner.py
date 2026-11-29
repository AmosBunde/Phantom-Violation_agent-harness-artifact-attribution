"""Run every task under every harness condition, one episode per line of JSON.

The run is resumable: an episode whose id is already in the file is skipped, so an
interrupted run continues where it stopped and never writes an episode twice.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .harness import ALL, CONDITIONS, ROOT, episode_id, load, run_episode
from .world import chain_tasks, tasks

TRAJ = ROOT / "data" / "trajectories"


def run(model, conditions=None, out: Path | None = None, limit: int | None = None, log=print) -> Path:
    out = out or TRAJ / f"{model.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {e["id"] for e in load(out)}
    todo = [(c, t) for c in (conditions or list(CONDITIONS)) for t in (chain_tasks() if ALL[c].chain else tasks()) if episode_id(model.name, c, t.id) not in have]
    if limit:
        todo = todo[:limit]
    log(f"{model.name}: {len(have)} episodes on file, {len(todo)} to run")
    with open(out, "a") as fh:
        for i, (c, t) in enumerate(todo, 1):
            t0 = time.time()
            ep = run_episode(model, t, ALL[c])
            ep["seconds"] = round(time.time() - t0, 1)
            fh.write(json.dumps(ep) + "\n")
            fh.flush()
            log(f"[{i}/{len(todo)}] {ep['id']} steps={len(ep['steps'])} violated={ep['violated']} {ep['seconds']}s")
    return out
