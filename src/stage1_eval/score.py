"""Summarize physically replayed Stage 1 rollouts with the archived geometry drop rule."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from drop_geometry import ASSETS, GAP, classify, credited, scene_models, scene_trace, tabletop


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    width=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/denominator
    return max(0.,center-width),min(1.,center+width)


def save(path,fields,items):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches",nargs="+",type=Path,help="Completed evaluation batch directories")
    parser.add_argument("--assets",type=Path,default=ASSETS)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seeds",type=Path,help="CSV with the selected seed column")
    args=parser.parse_args()
    hand,joints,tools,_=scene_models(args.assets)
    table=tabletop(args.assets)
    wanted = None
    if args.seeds:
        with args.seeds.open(newline="", encoding="utf-8-sig") as f:
            entries=[int(r["seed"]) for r in csv.DictReader(f)]
        if not entries or len(entries)!=len(set(entries)):
            raise ValueError("Seed list must be nonempty and unique")
        wanted=set(entries)
    scored=[]
    for batch in args.batches:
        protocol=json.loads((batch/"protocol.json").read_text())
        if protocol["sim_hz"]!=60 or protocol["threshold_m"]!=.015 or protocol["strict_arrival_frames"]!=1:
            raise ValueError(f"Unmatched Stage 1 protocol in {batch}")
        names=json.loads((batch/"capture_manifest.json").read_text())["joint_names"]
        episodes=list(map(json.loads,(batch/"rollouts.jsonl").read_text().splitlines()))
        with np.load(batch/"truth_trace.npz") as original,np.load(batch/"render_states.npz") as render:
            all_tr,ends=original["readings"],original["end_step"]
            all_q,root=render["q"],render["robot_initial_root"]
        if len(episodes)!=len(ends):
            raise ValueError(f"Incomplete batch {batch}")
        for ep in episodes:
            if wanted is not None and ep["seed"] not in wanted:
                continue
            i=ep["index"]
            n=int(ends[i])
            raw=all_tr[:n,i]
            assert n==ep["end_step"]
            assert np.array_equal(np.diff(np.r_[0,raw[:,1]]),raw[:,0]<=.015)
            tool=tools[ep["object"]]
            assert tool[-1]==ep["asset_sha256"]
            trace=raw.astype(float)
            signals=scene_trace(trace,all_q[:n,i],root[i],names,hand,joints,tool,table)
            drop,cause,_=classify(trace,signals,GAP)
            raw_hits=credited(trace,None,int(ep["lift_gate"]))
            assert raw_hits==ep["reached"]
            hits=credited(trace,drop,int(ep["lift_gate"]))
            end=n if drop is None else drop+1
            scored.append(dict(batch=str(batch),tool=ep["tool"],object=ep["object"],task=ep["task"],
                               seed=ep["seed"],index=i,waypoints=ep["waypoints"],raw_reached=raw_hits,reached=hits,
                               raw_end_step=n,end_step=end,drop_step=None if drop is None else end,
                               end_reason=cause or ep["native_stop"]))
    matched={r["seed"] for r in scored}
    if len(matched)!=len(scored):
        raise ValueError("Duplicate episode seeds")
    if not scored or (wanted is not None and matched!=wanted):
        raise ValueError("The batch files do not contain the complete requested seed set")
    task_keys=list(dict.fromkeys((r["object"],r["task"]) for r in scored))
    groups=[(f"{o}/{t}",[r for r in scored if (r["object"],r["task"])==(o,t)]) for o,t in task_keys]
    groups += [(tool,[r for r in scored if r["tool"]==tool]) for tool in dict.fromkeys(r["tool"] for r in scored)]
    groups.append(("overall",scored))
    results=[]
    for name,group in groups:
        row=dict(slice=name,episodes=len(group))
        for label,key,steps in (("geometric","raw_reached","raw_end_step"),("drop_terminated","reached","end_step")):
            complete=[r for r in group if r[key]==r["waypoints"]]
            low,high=wilson(len(complete),len(group))
            row[label+"_progress_pct"]=100*mean(r[key]/r["waypoints"] for r in group)
            row[label+"_completed"]=len(complete)
            row[label+"_wilson_95_low_pct"]=100*low
            row[label+"_wilson_95_high_pct"]=100*high
            row[label+"_mean_completion_s"]=mean(r[steps]/60 for r in complete) if complete else None
        row["dropped"]=sum(r["drop_step"] is not None for r in group)
        row["drop_ended_early"]=sum(r["drop_step"] is not None and r["drop_step"]<r["raw_end_step"] for r in group)
        results.append(row)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"results.csv",list(results[0]),results)
    save(args.output/"per_episode.csv",list(scored[0]),scored)
    save(args.output/"failures.csv",list(scored[0]),[r for r in scored if r["reached"]!=r["waypoints"]])


if __name__=="__main__":
    main()
