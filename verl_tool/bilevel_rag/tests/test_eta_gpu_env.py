"""BILEVEL_ETA_GPU gating for the TaskRunner runtime env."""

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
    env = bilevel_eta_gpu_env_vars()
    assert env == {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }


def test_device_override(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "true")
    monkeypatch.setenv("BILEVEL_ETA_GPU_DEVICE", "3")
    env = bilevel_eta_gpu_env_vars()
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_blank_device_falls_back_to_zero(monkeypatch):
    monkeypatch.setenv("BILEVEL_ETA_GPU", "yes")
    monkeypatch.setenv("BILEVEL_ETA_GPU_DEVICE", "  ")
    env = bilevel_eta_gpu_env_vars()
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
