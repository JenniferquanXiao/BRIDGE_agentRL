"""BILEVEL_ETA_GPU gating for the dedicated leaf eta actor."""

from verl_tool.bilevel_rag.trainer.eta_gpu_env import bilevel_eta_gpu_env_vars


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("BILEVEL_ETA_GPU", raising=False)
    assert bilevel_eta_gpu_env_vars() is None


def test_explicit_off_values(monkeypatch):
    for value in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("BILEVEL_ETA_GPU", value)
        assert bilevel_eta_gpu_env_vars() is None, value


def test_enabled_returns_noset_and_device(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "1")
    monkeypatch.delenv("BILEVEL_ETA_GPU_DEVICE", raising=False)
    assert bilevel_eta_gpu_env_vars() == {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }


def test_device_override(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "true")
    monkeypatch.setenv("BILEVEL_ETA_GPU_DEVICE", "3")
    assert bilevel_eta_gpu_env_vars()["CUDA_VISIBLE_DEVICES"] == "3"


def test_blank_device_falls_back_to_zero(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "yes")
    monkeypatch.setenv("BILEVEL_ETA_GPU_DEVICE", "  ")
    assert bilevel_eta_gpu_env_vars()["CUDA_VISIBLE_DEVICES"] == "0"


def test_serialized_config_does_not_depend_on_ray_worker_env(monkeypatch):
    monkeypatch.delenv("BILEVEL_ETA_GPU", raising=False)
    monkeypatch.delenv("BILEVEL_ETA_GPU_DEVICE", raising=False)
    assert bilevel_eta_gpu_env_vars(enabled=True, device=2) == {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": "2",
    }


def test_serialized_config_overrides_legacy_env(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "1")
    monkeypatch.setenv("BILEVEL_ETA_GPU_DEVICE", "3")
    assert bilevel_eta_gpu_env_vars(enabled=False, device=2) is None
