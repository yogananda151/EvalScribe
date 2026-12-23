"""Phase 6 (P6.1): Lightweight MLflow + portable JSONL experiment tracker.

Logs hyperparameters, dataset split hashes, evaluation metrics (CER, WER, ECE,
Macro-F1, MAE, RMSE, QWK), and checkpoint artifacts. Uses real MLflow when installed,
and always persists a portable JSON record under mlruns/ so runs stay auditable offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Mapping, Sequence


def compute_split_hash(items: Sequence[str], length: int = 16) -> str:
    """Compute a deterministic SHA-256 fingerprint for a train/val/test ID list."""
    digest = hashlib.sha256()
    for item in sorted(str(x) for x in items):
        digest.update(item.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:length]


class ExperimentTracker(AbstractContextManager["ExperimentTracker"]):
    """Dual-backend experiment logger: MLflow (when available) + portable JSONL log."""

    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        tracking_dir: Path | str = "mlruns",
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_dir = Path(tracking_dir)
        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or self.tracking_dir.resolve().as_uri()
        self._mlflow: Any = None
        self._mlflow_run: Any = None
        self._started_at: float = 0.0
        self.run_id: str = ""
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}
        self.step_metrics: list[dict[str, Any]] = []
        self.artifacts: list[str] = []
        self.tags: dict[str, str] = {}

    def __enter__(self) -> "ExperimentTracker":
        self._started_at = time.time()
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(self._started_at))
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.run_name)
        self.run_id = f"{stamp}_{safe_name}"

        try:
            import mlflow  # type: ignore[import-not-found]

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._mlflow = mlflow
            self._mlflow_run = mlflow.start_run(run_name=self.run_name)
            if self._mlflow_run is not None:
                self.run_id = str(self._mlflow_run.info.run_id)
        except Exception:
            # Fall back gracefully to portable JSONL tracking when MLflow isn't installed
            self._mlflow = None
            self._mlflow_run = None

        return self

    def log_params(self, params: Mapping[str, Any]) -> None:
        clean = {str(k): v for k, v in params.items()}
        self.params.update(clean)
        if self._mlflow is not None:
            try:
                self._mlflow.log_params({k: str(v) for k, v in clean.items()})
            except Exception:
                pass

    def set_tags(self, tags: Mapping[str, str]) -> None:
        clean = {str(k): str(v) for k, v in tags.items()}
        self.tags.update(clean)
        if self._mlflow is not None:
            try:
                self._mlflow.set_tags(clean)
            except Exception:
                pass

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        clean = {str(k): round(float(v), 6) for k, v in metrics.items()}
        if step is None:
            self.metrics.update(clean)
        else:
            self.step_metrics.append({"step": int(step), **clean})
            self.metrics.update(clean)

        if self._mlflow is not None:
            try:
                self._mlflow.log_metrics(clean, step=step)
            except Exception:
                pass

    def log_artifact(self, path: Path | str) -> None:
        p = Path(path)
        self.artifacts.append(str(p).replace("\\", "/"))
        if self._mlflow is not None and p.exists():
            try:
                if p.is_dir():
                    self._mlflow.log_artifacts(str(p))
                else:
                    self._mlflow.log_artifact(str(p))
            except Exception:
                pass

    def save_record(self) -> Path:
        """Persist structured run summary as JSON + append to JSONL index."""
        runs_dir = self.tracking_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        elapsed = round(max(0.0, time.time() - self._started_at), 2)
        payload = {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "run_id": self.run_id,
            "mlflow_enabled": self._mlflow is not None,
            "elapsed_sec": elapsed,
            "tags": self.tags,
            "params": self.params,
            "metrics": self.metrics,
            "step_metrics": self.step_metrics,
            "artifacts": self.artifacts,
        }
        run_path = runs_dir / f"{self.run_id}.json"
        run_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        index_path = self.tracking_dir / "local_experiment_log.jsonl"
        with index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        return run_path

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.tags["status"] = f"failed: {exc_type.__name__}"
        else:
            self.tags.setdefault("status", "finished")
        self.save_record()
        if self._mlflow is not None:
            try:
                self._mlflow.end_run(status="FAILED" if exc_type is not None else "FINISHED")
            except Exception:
                pass
