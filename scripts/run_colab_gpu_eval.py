"""Execute `notebooks/photon2_colab_32k_eval.ipynb` end-to-end on a remote Colab GPU via `colab run`.

Usage:
    colab --config /tmp/photon2-colab.json run --gpu A100 -s photon2-a100 scripts/run_colab_gpu_eval.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    # Avoid 10s Colab UI vault timeouts when running headless via `colab run`
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    repo_dir = Path("/content/photon2")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/wrong-nebula/photon2.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    nb_path = repo_dir / "notebooks" / "photon2_colab_32k_eval.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    print(f"[runner] Executing {len(code_cells)} code cells from {nb_path} ...", flush=True)

    ns: dict[str, object] = {"__name__": "__main__"}
    t_total = time.perf_counter()
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        print(f"\n{'=' * 78}\n[runner] >>> CELL {idx}/{len(code_cells)} <<<\n{'=' * 78}", flush=True)
        t0 = time.perf_counter()
        exec(compile(src, f"colab_cell_{idx}.py", "exec"), ns)  # noqa: S102
        print(f"\n[runner] <<< CELL {idx} finished in {time.perf_counter() - t0:.1f}s >>>", flush=True)

    res_path = Path("/content/photon2_colab_results.json")
    if res_path.exists():
        print("\n=== PHOTON2_COLAB_JSON_START ===", flush=True)
        print(res_path.read_text(encoding="utf-8"), flush=True)
        print("=== PHOTON2_COLAB_JSON_END ===", flush=True)
    print(f"\n[runner] All cells completed in {time.perf_counter() - t_total:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
