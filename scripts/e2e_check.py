"""Kiểm thử End-to-End toàn hệ thống (T-08).

Chạy tuần tự:
1. `main.py --save-best-models` (hoặc `--only-available --save-best-models` nếu truyền `--only-available`)
2. `scripts/error_analysis.py --model-source pkl`
3. Nạp `models/d1_best_pipeline.pkl` & `models/d2_best_pipeline.pkl`, kiểm tra `TransformedTargetRegressor` & thang gốc
4. Smoke test Streamlit (`streamlit run app.py --server.headless true` -> HTTP 200)
5. `pytest` các bộ test của Hùng (`test_main.py`, `test_app.py`, `test_error_analysis.py`, `test_neural_boost_contract.py`, `test_plots_and_trees.py`)
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app


def _run_cmd(cmd: list[str], cwd: str = ROOT_DIR) -> tuple[bool, str]:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:])
    return proc.returncode == 0, f"exit={proc.returncode} | {tail}"


def _check_pkl_original_scale() -> tuple[bool, str]:
    checks = [
        ("d1", os.path.join(ROOT_DIR, "models", "d1_best_pipeline.pkl"), 10_000.0, 50_000_000.0),
        ("d2", os.path.join(ROOT_DIR, "models", "d2_best_pipeline.pkl"), 1.0, 10_000.0),
    ]
    details: list[str] = []
    for key, pkl_path, low, high in checks:
        if not os.path.exists(pkl_path):
            return False, f"Thiếu file {pkl_path}"
        model = joblib.load(pkl_path)
        if not isinstance(model, TransformedTargetRegressor):
            return False, f"{pkl_path} không bọc TransformedTargetRegressor"
        cfg = app.MARKET_CONFIGS[key]
        df_test = pd.read_csv(cfg["test_path"], nrows=3)
        dtypes_map = {c: df_test[c].dtype for c in cfg["feature_cols"]}
        pred = app.predict_single_house(
            model, df_test.iloc[0][cfg["feature_cols"]].to_dict(), cfg["feature_cols"], dtypes_map
        )
        if not (np.isfinite(pred) and low < pred < high):
            return False, f"{key} pred={pred} nằm ngoài thang gốc ({low}, {high})"
        details.append(f"{key}={pred:.2f}")
    return True, ", ".join(details)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _smoke_streamlit() -> tuple[bool, str]:
    port = _find_free_port()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        os.path.join(ROOT_DIR, "app.py"),
        "--server.headless",
        "true",
        "--server.gatherUsageStats",
        "false",
        "--server.port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}/"
        for _ in range(30):
            if proc.poll() is not None:
                return False, f"Streamlit thoát sớm (exit={proc.returncode})"
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return True, f"HTTP 200 tại {url}"
            except Exception:
                time.sleep(1)
        return False, f"Timeout chờ Streamlit HTTP 200 tại {url}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy kiểm thử End-to-End toàn hệ thống.")
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Truyền --only-available cho main.py (dùng khi chưa có neural_boost.py)",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Bỏ qua bước smoke test Streamlit (ghi trạng thái SKIPPED thay vì PASS/FAIL)",
    )
    args = parser.parse_args()

    main_cmd = [sys.executable, os.path.join(ROOT_DIR, "main.py"), "--save-best-models"]
    if args.only_available:
        main_cmd.append("--only-available")

    steps = [
        ("1. main.py --save-best-models", lambda: _run_cmd(main_cmd)),
        (
            "2. error_analysis.py --model-source pkl",
            lambda: _run_cmd(
                [sys.executable, os.path.join(ROOT_DIR, "scripts", "error_analysis.py"), "--model-source", "pkl"]
            ),
        ),
        ("3. Kiểm tra .pkl & thang gốc", _check_pkl_original_scale),
        ("4. Smoke test Streamlit (HTTP 200)", _smoke_streamlit),
        (
            "5. Pytest nhóm Hùng",
            lambda: _run_cmd(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    os.path.join(ROOT_DIR, "tests", "test_main.py"),
                    os.path.join(ROOT_DIR, "tests", "test_app.py"),
                    os.path.join(ROOT_DIR, "tests", "test_error_analysis.py"),
                    os.path.join(ROOT_DIR, "tests", "test_neural_boost_contract.py"),
                    os.path.join(ROOT_DIR, "tests", "test_plots_and_trees.py"),
                    "-q",
                ]
            ),
        ),
    ]

    results: list[tuple[str, str, str]] = []
    for name, fn in steps:
        if args.skip_smoke and name.startswith("4."):
            results.append((name, "SKIPPED", "Bỏ qua theo cờ --skip-smoke (cần kiểm chứng thủ công ngoài sandbox)"))
            print(f"[SKIPPED] {name}: Bỏ qua theo cờ --skip-smoke", flush=True)
            continue
        print(f"[RUN] {name} ...", flush=True)
        ok, detail = fn()
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"[{status}] {name}: {detail}", flush=True)

    print("\n=== TỔNG KẾT E2E CHECK ===")
    print("| Bước | Trạng thái | Chi tiết |")
    print("| --- | --- | --- |")
    for name, status, detail in results:
        short_detail = detail.replace("\n", " ")[:120]
        print(f"| {name} | {status} | {short_detail} |")

    has_fail = any(status == "FAIL" for _, status, _ in results)
    return 1 if has_fail else 0


if __name__ == "__main__":
    sys.exit(main())
