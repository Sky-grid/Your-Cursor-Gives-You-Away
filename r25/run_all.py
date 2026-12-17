"""Run R25, paired LDA scaling checks, and cross-task probe matching locally."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "validation"), str(ROOT / "code")]
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(condition, msg):
    if not condition:
        raise SystemExit(msg)


def invoke(script, *args):
    try:
        subprocess.run(
            [sys.executable, "-B", "-u", str(ROOT / script), *map(str, args)],
            check=True,
            cwd=ROOT,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"{script} stopped ({exc.returncode}). Check the preceding error or logs/."
        )


def job_args():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check inputs and test with synthetic records only",
    )
    mode.add_argument("--run", action="store_true", help="Compute or resume stages 1-3")
    mode.add_argument(
        "--summary",
        action="store_true",
        help="Rebuild final tables from all completed stages",
    )
    p.add_argument(
        "--zip", type=Path, help="Original unmodified mouseandtouchinput-master.zip"
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument(
        "--reuse",
        type=Path,
        help="Read a trusted, complete R25_home_PC run directory (including private/) without changing it",
    )
    p.add_argument(
        "--plan",
        choices=["core", "extended", "full"],
        help="Stage 1 only. Defaults to core for new runs.",
    )
    a = p.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        p.error("Use Python 3.11+ without -O. Tested on 3.13.")
    if a.reuse and a.zip:
        p.error("Supply either --reuse or --zip.")
    if a.run and not a.reuse and not a.zip:
        candidate = ROOT / "mouseandtouchinput-master.zip"
        if not candidate.exists():
            p.error(
                "Supply --zip or place mouseandtouchinput-master.zip next to this script."
            )
        a.zip = candidate
    if (
        a.check
        and not a.reuse
        and not a.zip
        and (ROOT / "mouseandtouchinput-master.zip").is_file()
    ):
        a.zip = ROOT / "mouseandtouchinput-master.zip"
    return a


def read_meta(old):
    path = old / "run_manifest.json"
    ensure(
        path.is_file(),
        "Stage 1 manifest missing. Select the completed folder containing run_manifest.json and private/.",
    )
    return json.loads(path.read_text(encoding="utf-8"))


def check_base(old, meta):
    import base as b
    import summarize as sm
    import torch
    from analysis import CORE, SEEDS

    from run_r25 import EXPECTED

    assert meta["plan"] in ("core", "extended", "full")
    ensure(meta["archive_sha256"] == EXPECTED, "Different dataset.")
    ensure(
        meta["runner_sha256"] == sha(ROOT / "run_r25.py"),
        "Different baseline runner. Check the original R25_home_PC version.",
    )
    required = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for d in ("code", "reference", "audit")
        for p in (ROOT / d).glob("*")
        if p.is_file()
    }
    ensure(
        all(meta["files"].get(k) == v for k, v in required.items()),
        "Baseline implementation differs.",
    )
    for k in ["torch", "numpy", "scipy", "scikit-learn", "threadpoolctl"]:
        ensure(
            meta["packages"][k] == version(k),
            "Use the original stage 1 Python environment. Mismatch: " + k,
        )
    ensure(meta["device"] == os.environ["DEVICE"], "Use the stage 1 device.")
    if meta["device"] == "cuda":
        ensure(
            torch.cuda.is_available() and torch.cuda.get_device_name(0) == meta["gpu"],
            "CUDA device differs from stage 1.",
        )
    if meta["device"] == "mps":
        ensure(torch.backends.mps.is_available(), "MPS unavailable.")
    progress = b.read(old / "tables/progress.csv")
    total = {"core": 24, "extended": 32, "full": 35}[meta["plan"]]
    ensure(
        len(progress) == total
        and all(r["finished_splits"] == r["required_splits"] == "5" for r in progress),
        "Stage 1 incomplete. Finish the old run in its own directory before --reuse.",
    )
    values = b.read(old / "tables/R25.csv")
    keys = {(v["protocol"], v["run"], v["rule"]) for v in values}
    assert len(keys) == len(values) == (36 if total == 24 else 48)
    assert all((p, c, r) in keys for p in sm.protos for c in CORE for r in sm.rules)
    names = ["source.pkl"]
    for c in CORE:
        names.append(f"features-{c}.npy")
        for s in SEEDS:
            names.extend(f"{m}-{c}-{s}.pkl" for m in sm.models)
            names.extend(f"{m}-{c}-{s}.pt" for m in ("neural", "fcn"))
    for n in names:
        ensure(
            (old / "private" / n).is_file(),
            "Missing private/"
            + n
            + ". The tables alone cannot be used for stages 2 and 3.",
        )
    for n in [
        "model_ties",
        "score_cells",
        "model_by_split",
        "paired_5000",
        "historical_empty_only",
    ]:
        ensure((old / "tables" / (n + ".csv")).exists(), "Missing base table " + n)
    return names


def bind(old, names, cache, folder):
    import platform

    files = [ROOT / "run_all.py", *(ROOT / "validation").glob("*.py")]
    # Only aggregate digests are exported. Paths and per-probe contents stay local.
    signature = hashlib.sha256()
    for name in sorted(names):
        signature.update(name.encode())
        signature.update(sha(old / "private" / name).encode())
    meta = {
        "version": "three-1.0",
        "base_manifest_sha256": sha(old / "run_manifest.json"),
        "private_inputs_digest": signature.hexdigest(),
        "r25_sha256": sha(old / "tables/R25.csv"),
        "sensitivity_code": {f.relative_to(ROOT).as_posix(): sha(f) for f in files},
        "python": platform.python_version(),
        "bootstrap_replicates": 5000,
        "bootstrap_seed": 20261215,
        "paired_unit": "evaluation participant",
        "scope": "six core conditions",
    }
    name = ROOT / "validation_manifest.json"
    if name.exists():
        ensure(
            json.loads(name.read_text(encoding="utf-8")) == meta,
            "Stage 1 inputs or validation code changed. Use a fresh extraction to avoid mixing estimates.",
        )
    else:
        ensure(
            not any(cache.iterdir()) and not any(folder.iterdir()),
            "Untracked validation outputs. Use a fresh extraction.",
        )
        tmp = name.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(name)


def main():
    args = job_args()
    old = ROOT if not args.reuse else args.reuse.resolve()
    known = (
        read_meta(old)
        if (args.reuse or args.summary or (old / "run_manifest.json").exists())
        else {}
    )
    plan = args.plan or known.get("plan", "core")
    if known:
        ensure(plan == known["plan"], "Different plan. Reuse the original --plan.")
    requested = known.get("device", "auto") if args.device == "auto" else args.device
    if known:
        ensure(requested == known["device"], "Use the same device as stage 1.")
    opts = ["--plan", plan, "--device", requested]
    if args.zip:
        opts.extend(["--zip", str(args.zip.resolve())])
    if args.check:
        invoke("run_r25.py", "--check", *opts)
        if not args.zip and not args.reuse:
            print(
                "No archive supplied. Logic-only checks. The archive is required for a new run."
            )
        if args.reuse:
            os.environ["DEVICE"] = requested
            check_base(old, known)
            print("Complete baseline inputs and signatures OK.")
        invoke("selftest.py")
        invoke("test_extra.py")
        print("CHECKS PASSED. No participant models trained. Use --run to calculate.")
        return
    bound = (ROOT / "validation_manifest.json").exists()
    if bound and not args.reuse and not known:
        raise SystemExit(
            "This directory used --reuse. Supply the original --reuse folder again."
        )
    if bound and args.zip:
        from run_r25 import EXPECTED

        ensure(
            args.zip.is_file() and sha(args.zip) == EXPECTED,
            "Archive changed since the first run.",
        )
    if not args.summary and not args.reuse and not bound:
        print("[1/3] Run or resume R25", plan, flush=True)
        invoke("run_r25.py", "--run", *opts)
    elif args.reuse:
        print("[1/3] Read existing results. No baseline refit.", flush=True)
    meta = read_meta(old)
    os.environ["DEVICE"] = meta["device"]
    import analysis as A
    import base as b
    import report
    from threadpoolctl import threadpool_limits

    names = check_base(old, meta)
    folder, cache = ROOT / "sensitivity_tables", ROOT / "private_extra"
    for path in [folder, cache]:
        path.mkdir(exist_ok=True)
    print("Validating input hashes...", flush=True)
    bind(old, names, cache, folder)

    def progress():
        n = report.progress(cache, folder)
        print(f"Additional split evaluations complete: {n}/60", flush=True)
        return n

    done = progress()
    if args.summary:
        ensure(done == 60, "Incomplete results. Use --run to resume.")
    legacy = old / "private"
    with threadpool_limits(limits=1):
        if done < 60:
            src = b.load(legacy / "source.pkl")
            assert len(src[0]) == 84752 and len(src[1]) == 414
            print("[2/3] LDA scaling", flush=True)
            A.step2(legacy, cache, src, progress)
            print("[3/3] Matched cross-task protocols using saved models", flush=True)
            A.step3(legacy, cache, src, progress)
            del src
        print(
            "Checking 5,000 participant resamples and all result tables...", flush=True
        )
        report.report(cache, folder, legacy, old / "tables")
        report.share(ROOT, old, folder)
    print("ALL THREE COMPLETE | verified RESULTS_FOR_PAPER.zip", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Resume with the same command.")
