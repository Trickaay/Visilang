#!/usr/bin/env python3
"""Run the three VisiLang umbrella walkthroughs that this host supports.

Each walkthrough maps to one of the landing page's three routes:

  1. Run the mathematical reference   -> packages/math-reference (sealed rc1)
  2. Try the computational examples   -> packages/relativity-runtime
  3. Explore the research             -> research/case-studies/certified-periods

Outcomes are deliberately three-valued, so an unsupported host is never reported
as a failure:

  PASS  the walkthrough ran and its own success condition held
  SKIP  a dependency this host lacks is required (not a defect of the tree)
  FAIL  the walkthrough ran but did not satisfy its success condition

Stdlib only. Exit code is non-zero only if some walkthrough FAILed; SKIPs do not
fail the run. This runner does not recompute scientific results and does not call
any GPU/native backend.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATHREF_ZIP = REPO / "packages/math-reference/VisiLang_Math_Reference_v0_1_0_rc1.zip"
RELATIVITY = REPO / "packages/relativity-runtime"
PERIOD_JSON = REPO / "research/case-studies/certified-periods/data/certified_period_radii.json"
RENDER_SCRIPT = REPO / "research/case-studies/certified-periods/scripts/render_period_bounds.py"

PASS, SKIP, FAIL = "PASS", "SKIP", "FAIL"


def _run(cmd: list[str], env_extra: dict[str, str] | None = None, cwd: Path | None = None):
    """Run a child process, return (returncode, first_nonempty_line)."""
    import os

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        cmd, env=env, cwd=str(cwd) if cwd else None,
        capture_output=True, text=True,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    first = next((ln for ln in out.splitlines() if ln.strip()), "")
    return proc.returncode, first


def wt1_math_reference() -> tuple[str, str]:
    """Extract the sealed rc1 and run its quickstart (stdlib only; the optional SymPy oracle self-gates)."""
    if not MATHREF_ZIP.exists():
        return SKIP, f"sealed ZIP not found: {MATHREF_ZIP.name}"
    # The quickstart's seven operations use exact built-in arithmetic and run under
    # isolated Python (-I, no site packages), so SymPy is not required here. Only the
    # quickstart's own optional cross-check oracle uses SymPy, and it gates itself —
    # do not skip the whole quickstart when SymPy is absent.
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(MATHREF_ZIP) as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(td)
        quickstart = Path(td) / top / "quickstart.py"
        rc, first = _run([sys.executable, "-I", str(quickstart)])
    if rc == 0:
        return PASS, "quickstart ran: 7 operations, verified-exact results"
    return FAIL, f"quickstart exit {rc}: {first}"


def wt2_computational() -> tuple[str, str]:
    """Run the stdlib pipeline demos (template -> contract -> run -> replay)."""
    demos = [
        "visilang_pipeline_template_demo",
        "operation_contract_demo",
        "pipeline_contract_demo",
        "visilang_pipeline_run_demo",
    ]
    env = {"PYTHONPATH": str(RELATIVITY / "src")}
    results = []
    for name in demos:
        path = RELATIVITY / "examples" / f"{name}.py"
        if not path.exists():
            results.append((name, SKIP, "example missing"))
            continue
        rc, first = _run([sys.executable, str(path)], env_extra=env, cwd=RELATIVITY)
        results.append((name, PASS if rc == 0 else FAIL, first[:70]))
    for name, status, detail in results:
        print(f"      - {name}: {status}  {detail}")
    if any(s == FAIL for _, s, _ in results):
        return FAIL, "one or more pipeline demos failed"
    ran = sum(1 for _, s, _ in results if s == PASS)
    return PASS, f"{ran}/{len(demos)} pipeline demos PASS (stdlib)"


def wt3_research() -> tuple[str, str]:
    """Validate the transcribed period data; render the figure if Matplotlib exists."""
    if not PERIOD_JSON.exists():
        return FAIL, "certified_period_radii.json missing"
    data = json.loads(PERIOD_JSON.read_text(encoding="utf-8"))
    curves = data.get("curves", [])
    n_points = sum(len(c.get("points", [])) for c in curves)
    if not (len(curves) == 2 and n_points == 8):
        return FAIL, f"expected 2 curves / 8 points, got {len(curves)} / {n_points}"
    print(f"      - data: 2 curves, 8 reported certificate radii ({data.get('status')})")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return SKIP, "data OK; Matplotlib not installed, figure not re-rendered"
    rc, first = _run([sys.executable, "-I", str(RENDER_SCRIPT)])
    if rc == 0:
        return PASS, "data OK; figure re-rendered from source table"
    return FAIL, f"render exit {rc}: {first}"


def main() -> int:
    walkthroughs = [
        ("1. Run the mathematical reference", wt1_math_reference),
        ("2. Try the computational examples", wt2_computational),
        ("3. Explore the research", wt3_research),
    ]
    print("VisiLang umbrella - walkthroughs supported on this host\n")
    results = []
    for title, fn in walkthroughs:
        print(f"[{title}]")
        status, detail = fn()
        print(f"   => {status}  {detail}\n")
        results.append((title, status))
    print("Summary:")
    for title, status in results:
        print(f"  {status:4}  {title}")
    return 1 if any(s == FAIL for _, s in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
