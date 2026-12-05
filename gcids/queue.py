"""Resumable job queue for a shared multi-GPU machine (revision round 2).

A *plan* (YAML) lists experiment groups; each group expands into chunks = (group, dataset, modifier, seed), and a chunk
runs all its variants in one ``gcids.run`` subprocess. Workers claim chunks through lock files, write one results file
per worker, and treat a (dataset, seed, variant) record found in ANY results file of the plan as done. Therefore:

* ``touch runs/<plan>/STOP``  -> every worker stops cleanly after its current VARIANT (minutes), nothing is lost;
* ``kill`` / reboot           -> at most the variant in progress is lost (DDPM training also resumes from a checkpoint);
* run the same command again  -> stale locks are cleared and the queue continues where it stopped.

Usage::

    python -m gcids.queue run    --plan plans/round2.yaml --gpus 0 --per-gpu 2 [--groups scarce sweep]
    python -m gcids.queue status --plan plans/round2.yaml
    python -m gcids.queue pack   --plan plans/round2.yaml          # zip results + logs for backup / sending
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

from .data import available
from .utils import done_keys

HOST = socket.gethostname()


def load_plan(path: str | Path) -> dict:
    with open(path) as f:
        plan = yaml.safe_load(f)
    plan.setdefault("name", Path(path).stem)
    plan.setdefault("data_root", "data")
    plan["_root"] = Path(plan.get("run_dir", "runs")) / plan["name"]
    return plan


def _variant_name(v: str, mod: dict) -> str:
    return v + mod.get("suffix", "")


def expand(plan: dict) -> list[dict]:
    """All chunks of the plan in execution order (group order, then seed-major so results grow evenly)."""
    root = plan["_root"]
    chunks = []
    for g in plan["groups"]:
        mods = g.get("modifiers", [{}])
        vdef = {}
        for m, v in itertools.product(mods, g["variants"]):
            spec = {"method": v}
            spec.update({k: val for k, val in m.items() if k != "suffix"})
            vdef[_variant_name(v, m)] = spec
        vfile = root / "configs" / f"variants_{g['name']}.yaml"
        vfile.parent.mkdir(parents=True, exist_ok=True)
        with open(vfile, "w") as f:
            yaml.safe_dump({"variants": vdef, "cache_dir": str(root / "cache"), "results_dir": str(root / "results")}, f)
        for seed, ds, m in itertools.product(g["seeds"], g["datasets"], mods):
            names = [_variant_name(v, m) for v in g["variants"]]
            dsc = [f"configs/{ds}.yaml"] if Path(f"configs/{ds}.yaml").exists() else []
            cfgs = ["configs/base.yaml", *dsc, g.get("budget", "configs/fast.yaml"), *g.get("extra_configs", []),
                    str(vfile)]
            cid = f"{g['name']}__{ds}__{m.get('suffix', '') or 'base'}__{seed}".replace("@", "").replace("/", "_")
            chunks.append({"id": cid, "group": g["name"], "dataset": ds, "seed": seed, "variants": names,
                           "configs": cfgs})
    keys = [(c["dataset"], c["seed"], v) for c in chunks for v in c["variants"]]
    dup = {k for k in keys if keys.count(k) > 1} if len(keys) < 20000 else set()
    if dup:
        raise ValueError(f"plan has duplicate (dataset, seed, variant) keys - give the groups distinct suffixes: {sorted(dup)[:5]}")
    return chunks


def _usable(plan: dict, chunks: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop chunks whose dataset files are not in data_root (e.g. CIC-IDS2017 not downloaded yet)."""
    ok, missing = [], set()
    for c in chunks:
        if available(c["dataset"], plan["data_root"]):
            ok.append(c)
        else:
            missing.add(c["dataset"])
    return ok, sorted(missing)


def _fails(root: Path) -> dict:
    d = root / "fails"
    out = {}
    for f in d.glob("*.json") if d.exists() else []:
        try:
            out[f.stem] = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return out


def _add_fail(root: Path, cid: str, rc: int) -> int:
    d = root / "fails"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{cid}.json"
    info = _fails(root).get(cid, {"n": 0, "rc": []})
    info["n"] += 1
    info["rc"].append(rc)
    info["last"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    tmp.replace(f)
    return info["n"]


def _done(plan: dict) -> set:
    d = set()
    for f in (plan["_root"] / "results" / "raw").glob("*.jsonl"):
        d |= done_keys(f)
    return d


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _clean_stale(lockdir: Path) -> None:
    for lock in lockdir.glob("*.lock"):
        try:
            info = json.loads(lock.read_text())
            if info.get("host") == HOST and not _pid_alive(int(info.get("pid", -1))):
                lock.unlink(missing_ok=True)
        except (json.JSONDecodeError, ValueError, OSError):
            lock.unlink(missing_ok=True)


def _claim(lockdir: Path, cid: str) -> bool:
    lock = lockdir / f"{cid}.lock"
    if lock.exists():
        try:
            info = json.loads(lock.read_text())
            if info.get("host") == HOST and not _pid_alive(int(info.get("pid", -1))):
                lock.unlink(missing_ok=True)          # stale lock of a killed worker
        except (json.JSONDecodeError, ValueError, OSError):
            lock.unlink(missing_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"host": HOST, "pid": os.getpid(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return True


def worker(plan_path: str, gpu: str, wid: str, groups: list[str] | None) -> None:
    plan = load_plan(plan_path)
    root = plan["_root"]
    lockdir, stop = root / "locks", root / "STOP"
    lockdir.mkdir(parents=True, exist_ok=True)
    out = root / "results" / "raw" / f"w{wid}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    max_att = int(plan.get("max_attempts", 2))
    while not stop.exists():
        done = _done(plan)
        fails = _fails(root)
        chunks, _ = _usable(plan, expand(plan))
        todo = [c for c in chunks if (groups is None or c["group"] in groups)
                and fails.get(c["id"], {}).get("n", 0) < max_att
                and any((c["dataset"], c["seed"], v) not in done for v in c["variants"])]
        claimed = None
        for c in todo:
            if _claim(lockdir, c["id"]):
                claimed = c
                break
        if claimed is None:
            print(f"[w{wid}] nothing left to claim", flush=True)
            return
        c = claimed
        cmd = [sys.executable, "-u", "-m", "gcids.run", "--dataset", c["dataset"], "--config", *c["configs"],
               "--seeds", str(c["seed"]), "--variants", *c["variants"], "--device", plan.get("device", "cuda"), "--data-root",
               plan["data_root"], "--out", str(out), "--done-from", str(out.parent), "--stop-file", str(stop)]
        print(f"[w{wid}] {time.strftime('%H:%M:%S')} start {c['id']} ({len(c['variants'])} variants)", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, env=env)
        (lockdir / f"{c['id']}.lock").unlink(missing_ok=True)
        print(f"[w{wid}] {time.strftime('%H:%M:%S')} end   {c['id']} rc={r.returncode} {time.time() - t0:.0f}s", flush=True)
        if not stop.exists():
            done = _done(plan)
            left = [v for v in c["variants"] if (c["dataset"], c["seed"], v) not in done]
            if left:   # a crash or a failed variant (logged by gcids.run): count it, give up after max_attempts
                n = _add_fail(root, c["id"], r.returncode)
                print(f"[w{wid}] chunk {c['id']} incomplete ({left}); attempt {n}/{max_att}", flush=True)
                time.sleep(10)
    print(f"[w{wid}] STOP file found, exiting", flush=True)


def status(plan_path: str) -> None:
    plan = load_plan(plan_path)
    done = _done(plan)
    tot: dict = {}
    usable, missing = _usable(plan, expand(plan))
    uids = {c["id"] for c in usable}
    for c in expand(plan):
        if c["id"] not in uids:
            continue
        t = tot.setdefault(c["group"], [0, 0])
        for v in c["variants"]:
            t[1] += 1
            t[0] += (c["dataset"], c["seed"], v) in done
    for g, (d, n) in tot.items():
        print(f"{g:24s} {d:5d} / {n:5d} done ({100 * d / max(n, 1):5.1f}%)")
    (plan["_root"] / "locks").mkdir(parents=True, exist_ok=True)
    _clean_stale(plan["_root"] / "locks")
    locks = list((plan["_root"] / "locks").glob("*.lock"))
    print(f"running chunks: {[l.stem for l in locks]}")
    if missing:
        print(f"skipped (dataset files not in {plan['data_root']}/): {missing}")
    max_att = int(plan.get("max_attempts", 2))
    bad = {k: v for k, v in _fails(plan["_root"]).items() if v.get("n", 0) >= max_att}
    if bad:
        print(f"GAVE UP after {max_att} attempts (see logs/; retry with: queue run ... --retry-failed): {sorted(bad)}")
    print("STOP file present" if (plan["_root"] / "STOP").exists() else "no STOP file")


def check(plan_path: str) -> int:
    """Exit code 0 if every chunk whose data exist is complete and none was given up; prints the counts."""
    plan = load_plan(plan_path)
    done = _done(plan)
    usable, _ = _usable(plan, expand(plan))
    left = sum(1 for c in usable for v in c["variants"] if (c["dataset"], c["seed"], v) not in done)
    tot = sum(len(c["variants"]) for c in usable)
    max_att = int(plan.get("max_attempts", 2))
    bad = [k for k, v in _fails(plan["_root"]).items() if v.get("n", 0) >= max_att]
    print(f"{tot - left}/{tot} runs done, {len(bad)} chunk(s) given up")
    return 0 if left == 0 and not bad else 1


def pack(plan_path: str) -> None:
    plan = load_plan(plan_path)
    root = plan["_root"]
    z = root.parent / f"{plan['name']}_results_{time.strftime('%Y%m%d_%H%M')}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in ("results", "logs", "configs", "analysis", "fails"):
            for f in (root / sub).rglob("*"):
                if f.is_file() and f.suffix not in (".npz", ".pt", ".pkl", ".tmp"):
                    zf.write(f, f.relative_to(root.parent))
    print(z)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status", "pack", "check", "_worker"])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=None)
    ap.add_argument("--wid", default="0")
    ap.add_argument("--retry-failed", action="store_true", help="forget the failure counts of given-up chunks")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per worker (0 = cores / workers)")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        return status(a.plan)
    if a.cmd == "pack":
        return pack(a.plan)
    if a.cmd == "check":
        sys.exit(check(a.plan))
    if a.cmd == "_worker":
        return worker(a.plan, a.gpus[0], a.wid, a.groups)
    plan = load_plan(a.plan)
    (plan["_root"] / "STOP").unlink(missing_ok=True)
    if a.retry_failed and (plan["_root"] / "fails").exists():
        for f in (plan["_root"] / "fails").glob("*.json"):
            f.unlink()
    _, missing = _usable(plan, expand(plan))
    if missing:
        print(f"note: datasets not found in {plan['data_root']}/ are skipped: {missing}", flush=True)
    nthr = a.threads or max(1, (os.cpu_count() or 2) // max(1, len(a.gpus) * a.per_gpu))
    logs = plan["_root"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for gpu in a.gpus:
        for k in range(a.per_gpu):
            wid = f"{HOST}_g{gpu}_{k}"
            cmd = [sys.executable, "-u", "-m", "gcids.queue", "_worker", "--plan", a.plan, "--gpus", str(gpu), "--wid", wid]
            if a.groups:
                cmd += ["--groups", *a.groups]
            wenv = dict(os.environ)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                wenv.setdefault(k, str(nthr))
            procs.append(subprocess.Popen(cmd, stdout=open(logs / f"w{wid}.log", "a"), stderr=subprocess.STDOUT, env=wenv))
            time.sleep(2)
    print(f"started {len(procs)} workers; logs in {logs}; stop cleanly with: touch {plan['_root'] / 'STOP'}", flush=True)
    for p in procs:
        p.wait()
    status(a.plan)


if __name__ == "__main__":
    main()
