"""Portable four-family R25 re-evaluation. No training without --run."""

import argparse, hashlib, json, os, platform, subprocess, sys, time, csv
from pathlib import Path
from importlib.metadata import version

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "code"))
EXPECTED = "30f96af575bc097f581f629159c2d2e17a15d6607ce07c247528711f8d4bc019"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--check",
        action="store_true",
        help="No training. Check environment, logic and optional ZIP checksum.",
    )
    modes.add_argument(
        "--run",
        action="store_true",
        help="Train and score, resuming local split outputs.",
    )
    modes.add_argument(
        "--summary",
        action="store_true",
        help="Summarize completed splits in this directory only.",
    )
    p.add_argument(
        "--zip", type=Path, help="Path to the unmodified mouseandtouchinput-master.zip"
    )
    p.add_argument("--plan", choices=["core", "extended", "full"], default="core")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    a = p.parse_args()
    if not __debug__:
        p.error("Assertions are required. Do not use python -O.")
    if sys.version_info < (3, 11):
        p.error("Python 3.11+ required")
    if a.run and not a.zip:
        p.error("--run requires --zip")
    if a.zip:
        if not a.zip.is_file() or digest(a.zip) != EXPECTED:
            p.error("ZIP missing or SHA-256 mismatch. Use the exact reference archive.")
        os.environ["CURSOR_ZIP"] = str(a.zip.resolve())
        print("ZIP SHA-256 OK")
    os.environ["R25_PLAN"] = a.plan
    os.environ["PYTHONUTF8"] = "1"
    import torch

    available = ["cpu"]
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    if torch.backends.mps.is_available():
        available.insert(0, "mps")
    device = available[0] if a.device == "auto" else a.device
    if device not in available:
        p.error("Requested accelerator is unavailable. Check the PyTorch installation.")
    os.environ["DEVICE"] = device
    import summarize as sm
    import classic, deep
    import numpy as np
    from base import private, tables, split, design, parts

    sm.test()
    assert len(set().union(*(set(split(i)[1]) for i in range(1, 6)))) == 379
    assert all(
        len(split(i)[0]) == 248
        and len(split(i)[1]) == 166
        and set(split(i)[0]).isdisjoint(split(i)[1])
        for i in range(1, 6)
    )
    # Artificial records only. No fit or score calculation on research data.
    who = split(1)[1][0]
    toy = np.array(
        [(who, t, b, j) for t in range(4) for b in (0, 1) for j in range(30)]
    )
    for merged, expected in [(True, 1), (False, 2)]:
        cells = list(design(parts(toy), np.arange(414), 1, merged=merged))
        assert len(cells) == 8
        for proto, t, gal, keys, draws in cells:
            assert len(keys) == (1 if proto == "within" else expected)
            assert len(draws) == 3 and all(
                len(np.unique(v)) == 25 for draw in draws for v in draw
            )
            assert not set(np.concatenate(gal[who])).intersection(
                np.concatenate(draws[0])
            )
    assert deep.event_blocks([np.zeros((127, 2))]).shape[0] == 0
    assert deep.event_blocks([np.zeros((129, 2))]).shape == (1, 2, 128)
    assert classic.ccs_block_features(
        [classic.angle_metrics(np.arange(5), np.arange(5), np.arange(5))]
    ).shape == (26,)
    with torch.no_grad():
        assert deep.Fcn(2).eval().to(device).features(
            torch.zeros(2, 2, 128, device=device)
        ).shape == (2, 128)
        assert deep.Encoder().eval().to(device)(
            torch.zeros(2, 96, 6, device=device), torch.tensor([10, 96], device=device)
        ).shape == (2, 128)
    cases = sm.standard[:6] if a.plan == "core" else sm.standard
    jobs = [(m, c) for c in cases for m in sm.models]
    if a.plan == "full":
        jobs.extend(("fcn", c) for c in ["count_i", "long_gaps_i", "original_n"])
    print(
        f"CHECK OK | {a.plan} | {len(jobs)*5} splits | device={device} | torch={torch.__version__}",
        flush=True,
    )
    if a.check:
        return

    def call(name, *args):
        cmd = [sys.executable, "-u", str(root / "code" / (name + ".py")), *args]
        print(time.strftime("%Y-%m-%d %H:%M:%S"), name, *args, flush=True)
        with (root / "logs" / (name + ".log")).open("a", encoding="utf-8") as f:
            f.write(time.ctime() + " " + name + " " + " ".join(args) + "\n")
            f.flush()
            r = subprocess.run(cmd, cwd=root, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f"{name} failed. See logs/{name}.log")

    def refresh():
        call("summarize")
        if (tables / "model_ties.csv").is_file():
            call("verify")

    manifest = root / "run_manifest.json"
    meta = {
        "plan": a.plan,
        "device": device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch_cuda": torch.version.cuda,
        "packages": {
            n: version(n)
            for n in ["torch", "numpy", "scipy", "scikit-learn", "threadpoolctl"]
        },
        "archive_sha256": EXPECTED,
        "runner_sha256": digest(Path(__file__).resolve()),
        "files": {
            f.relative_to(root).as_posix(): digest(f)
            for d in ("code", "audit", "reference")
            for f in sorted((root / d).glob("*"))
            if f.is_file()
        },
    }
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != meta:
            p.error(
                "Run signature differs. Use a fresh directory to prevent mixing runs."
            )
    elif a.summary:
        p.error("No local run manifest. Select an existing run directory.")
    elif any(private.iterdir()) or any(tables.iterdir()):
        p.error("Untracked local results. Use a fresh directory.")
    else:
        manifest.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if a.summary:
        if a.plan == "full" and not (tables / "fig3_inputs.csv").exists():
            p.error("Missing full-plan input audit. Resume --run first.")
        refresh()
        return
    if not (private / "source.pkl").exists():
        call("base")
    if a.plan == "full" and not (tables / "fig3_inputs.csv").exists():
        call("lengths")
    for i, (m, c) in enumerate(jobs):
        seeds = [s for s in range(1, 6) if not (private / f"{m}-{c}-{s}.pkl").exists()]
        if not seeds:
            continue
        print(f"{i+1}/{len(jobs)} {m} {c}", flush=True)
        for s in seeds:
            os.environ["LAST_SEED"] = str(s)
            call("classic" if m in ("lda", "ccs") else "deep", m, c)
            assert (private / f"{m}-{c}-{s}.pkl").exists()
        refresh()
    refresh()
    with (tables / "R25.csv").open(encoding="utf-8-sig") as f:
        rr = list(csv.DictReader(f))
    assert len(rr) == 6 * len(cases)
    print("COMPLETE. See tables/R25.csv and tables/paired_5000.csv")


if __name__ == "__main__":
    run()
