"""Prepare one archived marker rollout for the off-screen studio renderer."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Full marker_inhand evidence directory")
    parser.add_argument("output", type=Path, help="Fresh renderer work directory")
    args = parser.parse_args()
    batch, output = args.batch, args.output
    seed = 120873963
    cases = json.loads((batch / "cases.json").read_text())
    case, = (entry for entry in cases if entry["seed"] == seed)
    index = case["index"]
    episodes = map(json.loads, (batch / "rollouts.jsonl").read_text().splitlines())
    rollout, = (entry for entry in episodes if entry["seed"] == seed)
    count = rollout["end_step"]
    assert index == rollout["index"] == 13 and count == 195
    assert rollout["complete"] and not rollout["drop"] and rollout["reached"] == 4
    capture = json.loads((batch / "capture_manifest.json").read_text())
    assert capture["control_hz"] == 60
    initial = np.load(batch / "measured_initial_states.npy")
    for folder in ("qa", "states", "scripts", "tmp", "cache", "videos"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with np.load(batch / "render_states.npz") as render, \
            np.load(batch / "truth_trace.npz") as truth, \
            (output / "states/01.npz").open("xb") as dest:
        assert int(truth["end_step"][index]) == count
        a = truth["readings"][:count, index]
        np.savez_compressed(
            dest,
            q=render["q"][:count, index],
            robot=render["robot_initial_root"][index],
            table=initial[index, 67:74],
            tool=a[:, 2:9],
            goal=a[:, 9:16],
            palm=a[:, 16:23],
            seed=seed,
            asset=capture["assets"][rollout["object"]],
            arm_model=capture["robot"],
            bench_model=capture["table"],
            joint_names=capture["joint_names"],
        )
    row = {
        "id": 1,
        "filename": "marker_120873963_inhand_reorientation_closeup.mp4",
        "seed": seed,
        "end_step": count,
        "tool": rollout["tool"],
        "object": rollout["object"],
        "task": rollout["task"],
        "env": index,
    }
    with (output / "qa/candidates.json").open("x", encoding="utf-8") as manifest:
        json.dump([row], manifest)


if __name__ == "__main__":
    main()
