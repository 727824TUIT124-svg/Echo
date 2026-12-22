"""
Thin wrapper around the official `adaption` Python SDK (v0.21.0 verified).
Never hardcodes credentials and never blocks offline local EchoTrace inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.integrations.adaption.config import AdaptionConfig


class AdaptionUnavailableError(RuntimeError):
    """Raised when the Adaption SDK or ADAPTION_API_KEY is unavailable."""


class EchoTraceAdaptionClient:
    """Safe facade over `adaption.Adaption` for Adaptive Data and AutoScientist."""

    def __init__(self, config: AdaptionConfig | None = None) -> None:
        self.config = config or AdaptionConfig.from_env()
        self._client: Any = None

    def is_sdk_installed(self) -> bool:
        try:
            import adaption  # noqa: F401
            return True
        except ImportError:
            return False

    def is_configured(self) -> bool:
        return self.is_sdk_installed() and self.config.api_key_present

    def status_summary(self) -> dict[str, Any]:
        return {
            "sdk_installed": self.is_sdk_installed(),
            "api_key_configured": self.config.api_key_present,
            "estimate_only_default": self.config.estimate_only,
            "training_method": self.config.default_training_method,
            "ready_for_cloud_calls": self.is_configured(),
        }

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_sdk_installed():
            raise AdaptionUnavailableError("Official 'adaption' SDK is not installed. Run: pip install adaption")
        try:
            api_key = self.config.get_api_key()
        except RuntimeError as exc:
            raise AdaptionUnavailableError(str(exc)) from exc

        from adaption import Adaption

        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": self.config.timeout_s}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        self._client = Adaption(**kwargs)
        return self._client

    def upload_dataset(self, file_path: Path) -> Any:
        client = self._ensure_client()
        return client.datasets.upload_file(str(file_path))

    def get_dataset_status(self, dataset_id: str) -> Any:
        client = self._ensure_client()
        return client.datasets.get_status(dataset_id)

    def adapt_dataset(
        self,
        dataset_id: str,
        *,
        column_mapping: dict[str, Any] | None = None,
        job_specification: dict[str, Any] | None = None,
        estimate: bool | None = None,
    ) -> Any:
        """Call `client.datasets.adapt(...)` defaulting to estimate mode to protect credits."""
        client = self._ensure_client()
        use_estimate = self.config.estimate_only if estimate is None else estimate
        kwargs: dict[str, Any] = {"estimate": use_estimate}
        if column_mapping is not None:
            kwargs["column_mapping"] = column_mapping
        if job_specification is not None:
            kwargs["job_specification"] = job_specification
        return client.datasets.adapt(dataset_id, **kwargs)

    def wait_and_download_dataset(self, dataset_id: str, output_path: Path, file_format: str = "parquet") -> Path:
        client = self._ensure_client()
        client.datasets.wait_for_completion(dataset_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        resp = client.datasets.download(dataset_id, file_format=file_format)
        resp.write_to_file(str(output_path))
        return output_path

    def list_autoscientist_models(self) -> Any:
        client = self._ensure_client()
        return client.autoscientist.list_models()

    def recommend_hyperparams(self, **kwargs: Any) -> Any:
        client = self._ensure_client()
        return client.autoscientist.recommend_hyperparams(**kwargs)

    def start_autoscientist_run(
        self,
        dataset_id: str,
        *,
        model: str | None = None,
        training_method: str | None = None,
        max_iterations: int | None = None,
        target_win_rate: float | None = None,
        column_mapping: dict[str, Any] | None = None,
    ) -> Any:
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "dataset_id": dataset_id,
            "training_method": training_method or self.config.default_training_method,
            "max_iterations": float(max_iterations or self.config.max_iterations),
            "target_win_rate": float(target_win_rate or self.config.target_win_rate),
        }
        if model:
            kwargs["model"] = model
        if column_mapping:
            kwargs["column_mapping"] = column_mapping
        return client.autoscientist.create(**kwargs)

    def get_autoscientist_status(self, experiment_id: str) -> Any:
        client = self._ensure_client()
        return client.autoscientist.get(experiment_id)

    def download_autoscientist_model(self, experiment_id: str, output_path: Path) -> Path:
        client = self._ensure_client()
        client.autoscientist.wait_for_completion(experiment_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        resp = client.autoscientist.download(experiment_id)
        resp.write_to_file(str(output_path))
        return output_path
