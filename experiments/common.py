"""Shared harness for Cosmos Policy profiling experiments.

Run every script with the upstream venv, from any directory:

    third_party/cosmos-policy/.venv/bin/python experiments/<script>.py

The harness never edits upstream code. It wraps model methods at runtime to record
stage timings (CUDA events + NVTX ranges) and call counts.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "cosmos-policy"
OUTPUTS = ROOT / "outputs"
PINNED_COMMIT = "18a2accadf4e7a3531e56754102af5a24d2316da"

# No system CUDA toolkit on this machine: transformer_engine looks for libnvrtc under
# CUDA_HOME, so point it at the pip-installed NVIDIA libs inside the venv.
_PIP_NVIDIA = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
if "CUDA_HOME" not in os.environ and _PIP_NVIDIA.is_dir():
    os.environ["CUDA_HOME"] = str(_PIP_NVIDIA)

# Keep LIBERO's config inside the project (its first import otherwise asks for input and
# writes ~/.libero). Created once with the default paths; see experiments/README.md.
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "third_party" / "libero_config"))

# Upstream resolves config files and sample data relative to its repo root.
os.chdir(UPSTREAM)
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

import numpy as np  # noqa: E402
import torch  # noqa: E402

LIBERO_SAMPLE_OBS = UPSTREAM / "cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl"
LIBERO_SAMPLE_TASK = "put both the alphabet soup and the tomato sauce in the basket"


# --------------------------------------------------------------------------------------
# Model / config
# --------------------------------------------------------------------------------------
def libero_cfg(**overrides):
    """Official LIBERO inference config from the upstream README Quick Start."""
    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig

    kwargs = dict(
        config="cosmos_predict2_2b_480p_libero__inference_only",
        ckpt_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        config_file="cosmos_policy/config/config.py",
        dataset_stats_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json",
        t5_text_embeddings_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl",
        use_wrist_image=True,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        chunk_size=16,
        num_open_loop_steps=16,
        trained_with_image_aug=True,
        use_jpeg_compression=True,
        flip_images=True,
        num_denoising_steps_action=5,
        num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
    )
    kwargs.update(overrides)
    return PolicyEvalConfig(**kwargs)


def load_libero(cfg=None):
    """Load model, dataset stats and T5 cache. Returns (cfg, model, dataset_stats)."""
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_model,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )

    cfg = cfg or libero_cfg()
    dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    return cfg, model, dataset_stats


def load_sample_observation() -> tuple[dict, str]:
    with open(LIBERO_SAMPLE_OBS, "rb") as f:
        obs = pickle.load(f)
    return obs, LIBERO_SAMPLE_TASK


def describe_model(model) -> dict:
    net = model.net
    blocks = getattr(net, "blocks", [])
    b0 = blocks[0] if len(blocks) else None
    params = list(net.parameters())
    info = {
        "model_class": type(model).__name__,
        "net_class": type(net).__name__,
        "num_blocks": len(blocks),
        "model_channels": getattr(net, "model_channels", None),
        "num_heads": getattr(net, "num_heads", None),
        "patch_spatial": getattr(net, "patch_spatial", None),
        "patch_temporal": getattr(net, "patch_temporal", None),
        "atten_backend_cfg": getattr(net, "atten_backend", None),
        "self_attn_backend": getattr(getattr(b0, "self_attn", None), "backend", None),
        "cross_attn_backend": getattr(getattr(b0, "cross_attn", None), "backend", None),
        "self_attn_op": type(getattr(getattr(b0, "self_attn", None), "attn_op", None)).__name__,
        "net_param_count": sum(p.numel() for p in params),
        "net_param_dtypes": sorted({str(p.dtype) for p in params}),
        "tensor_kwargs": {k: str(v) for k, v in getattr(model, "tensor_kwargs", {}).items()},
        "use_torch_compile": getattr(model.config, "use_torch_compile", None),
        "state_t": getattr(model.config, "state_t", None),
        "min_num_conditional_frames": getattr(model.config, "min_num_conditional_frames", None),
        "sampler_class": type(model.sampler).__name__,
    }
    tok = getattr(model, "tokenizer", None)
    if tok is not None:
        info["tokenizer_class"] = type(tok).__name__
        info["tokenizer_spatial_compression"] = getattr(tok, "spatial_compression_factor", None)
        info["tokenizer_temporal_compression"] = getattr(tok, "temporal_compression_factor", None)
    # Any T5 / text encoder resident on GPU?
    t5_like = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__.lower()
        if "t5" in cls or "umt5" in cls:
            t5_like.append(f"{name}:{type(mod).__name__}")
    info["t5_modules_in_model"] = t5_like[:10]
    return info


# --------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------
@dataclass
class StageTimer:
    """Records nested stages with CUDA events (GPU span) and perf_counter (host span)."""

    enabled: bool = True
    _gpu: dict = field(default_factory=lambda: defaultdict(list))
    _host: dict = field(default_factory=lambda: defaultdict(list))
    counts: dict = field(default_factory=lambda: defaultdict(int))

    @contextlib.contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        self.counts[name] += 1
        torch.cuda.nvtx.range_push(name)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        try:
            yield
        finally:
            end.record()
            torch.cuda.nvtx.range_pop()
            self._host[name].append(time.perf_counter() - t0)
            self._gpu[name].append((start, end))

    def reset(self):
        self._gpu.clear()
        self._host.clear()
        self.counts.clear()

    def collect(self) -> dict[str, dict[str, list[float]]]:
        """Return {stage: {"gpu_ms": [...], "host_ms": [...]}}; synchronizes the device."""
        torch.cuda.synchronize()
        out = {}
        for name in self._gpu:
            out[name] = {
                "gpu_ms": [s.elapsed_time(e) for s, e in self._gpu[name]],
                "host_ms": [h * 1e3 for h in self._host[name]],
            }
        return out


def wrap_method(obj: Any, attr: str, stage: str, timer: StageTimer) -> Callable[[], None]:
    """Wrap obj.attr so each call is recorded as `stage`. Returns an undo function."""
    orig = getattr(obj, attr)
    had_instance_attr = attr in vars(obj)

    def wrapped(*args, **kwargs):
        with timer.stage(stage):
            return orig(*args, **kwargs)

    setattr(obj, attr, wrapped)

    def undo():
        if had_instance_attr:
            setattr(obj, attr, orig)
        else:
            delattr(obj, attr)

    return undo


def instrument_model(model, timer: StageTimer) -> Callable[[], None]:
    """Time VAE encode/decode and every DiT forward. Returns an undo function."""
    undos = [
        wrap_method(model, "encode", "vae_encode", timer),
        wrap_method(model, "decode", "vae_decode", timer),
        wrap_method(model.net, "forward", "dit_forward", timer),
    ]

    def undo():
        for u in reversed(undos):
            u()

    return undo


def summarize(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


# --------------------------------------------------------------------------------------
# Environment record
# --------------------------------------------------------------------------------------
def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"<error: {e}>"


def gpu_snapshot() -> str:
    return _sh(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,"
            "temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks.mem",
            "--format=csv,noheader",
        ]
    )


def gpu_processes() -> str:
    return _sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])


def env_info() -> dict:
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(0),
        "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "upstream_commit": _sh(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"]),
        "upstream_commit_expected": PINNED_COMMIT,
        "gpu_snapshot": gpu_snapshot(),
        "gpu_compute_processes": gpu_processes(),
    }


def out_dir(name: str) -> Path:
    d = OUTPUTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj: Any, path: Path) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default))
