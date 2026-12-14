"""X0（跨硬體 E0）：記錄完整執行環境，並確認關鍵 kernel 在這張 GPU 上真的能跑。

輸出 outputs/x0/<run>/environment.json：
  GPU（型號、VRAM、compute capability、driver、clock／power limit）、CPU、OS、
  torch／CUDA runtime／cuDNN／flash-attn／transformer-engine／natten 版本與編譯的 arch list、
  TF32／cudnn.benchmark／deterministic 的預設值、git commit（本 repo 與官方 submodule）、
  checkpoint 檔案的 sha256（只對已下載的檔案）。
kernel_check：在 GPU 上實際呼叫 bf16 matmul、SDPA、flash_attn_func、TE Linear，
  每個比對 fp32 參考；任一失敗就記錄錯誤（不靜默 fallback）。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x0_env_record.py --run r5090
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import traceback
from pathlib import Path

import common  # noqa: F401  （設定 CUDA_HOME）
import torch

from common import OUTPUTS, ROOT, UPSTREAM, _sh, env_info, out_dir, save_json

CKPT_REPOS = (
    "nvidia/Cosmos-Predict2-2B-Video2World",
    "nvidia/Cosmos-Policy-ALOHA-Predict2-2B",
    "nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B",
    "nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
    "nvidia/Cosmos-Policy-RoboCasa-Predict2-2B",
)


def pkg_versions() -> dict:
    names = ("torch", "torchvision", "flash-attn", "flash_attn", "transformer-engine", "transformer_engine",
             "transformer_engine_torch", "transformer_engine_cu12", "natten", "triton", "xformers", "numpy",
             "huggingface-hub", "mujoco", "dm-control", "robosuite", "nvidia-cudnn-cu12", "nvidia-cublas-cu12",
             "nvidia-cuda-runtime-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-nccl-cu12")
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            pass
    return out


def sha256(path: Path, bufsize=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hashes() -> dict:
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    out = {}
    for repo in CKPT_REPOS:
        d = hub / ("models--" + repo.replace("/", "--"))
        snaps = sorted((d / "snapshots").glob("*")) if d.exists() else []
        if not snaps:
            out[repo] = None
            continue
        files = {}
        for p in sorted(snaps[-1].rglob("*")):
            if p.is_file() and p.suffix in (".pt", ".pth", ".safetensors", ".bin", ".ckpt"):
                files[str(p.relative_to(snaps[-1]))] = {"bytes": p.stat().st_size, "sha256": sha256(p.resolve())}
        out[repo] = {"revision": snaps[-1].name, "files": files}
    return out


def kernel_check() -> dict:
    dev = "cuda"
    res = {}

    def run(name, fn):
        try:
            res[name] = {"ok": True, **fn()}
        except Exception as e:  # 不 fallback：記錄錯誤
            res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}

    g = torch.Generator(device="cpu").manual_seed(0)

    def mm():
        a = torch.randn(1024, 1024, generator=g).to(dev, torch.bfloat16)
        b = torch.randn(1024, 1024, generator=g).to(dev, torch.bfloat16)
        c = (a @ b).float()
        ref = a.float() @ b.float()
        return {"max_rel_err": ((c - ref).abs().max() / ref.abs().max()).item()}

    def sdpa():
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # 參考值：bf16 輸入在 CPU 上以 fp64 精確計算（GPU 的 fp32 SDPA 本身就有 ~0.2 的誤差，不能當參考）
        q, k, v = (torch.randn(2, 16, 512, 128, generator=g).to(dev, torch.bfloat16) for _ in range(3))
        ref = torch.nn.functional.scaled_dot_product_attention(q.double().cpu(), k.double().cpu(), v.double().cpu())
        out = {}
        for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION):
            try:
                with sdpa_kernel(be):
                    o = torch.nn.functional.scaled_dot_product_attention(q, k, v).double().cpu()
                out[be.name] = {"ok": True, "max_abs_err": (o - ref).abs().max().item(),
                                "rel_rms_err": ((o - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()}
            except Exception as e:
                out[be.name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        return {"backends": out}

    def fa():
        from flash_attn import flash_attn_func
        q, k, v = (torch.randn(2, 512, 16, 128, generator=g).to(dev, torch.bfloat16) for _ in range(3))
        o = flash_attn_func(q, k, v).double().cpu()
        ref = torch.nn.functional.scaled_dot_product_attention(
            *(t.transpose(1, 2).double().cpu() for t in (q, k, v))).transpose(1, 2)
        return {"max_abs_err": (o - ref).abs().max().item(),
                "rel_rms_err": ((o - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()}

    def te():
        import transformer_engine.pytorch as tep
        lin = tep.Linear(1024, 1024, params_dtype=torch.bfloat16).to(dev)
        x = torch.randn(64, 1024, generator=g).to(dev, torch.bfloat16)
        y = lin(x).float()
        ref = x.float() @ lin.weight.float().t() + lin.bias.float()
        return {"max_abs_err": (y - ref).abs().max().item()}

    run("bf16_matmul", mm)
    run("sdpa", sdpa)
    run("flash_attn_func", fa)
    run("transformer_engine_linear", te)
    torch.cuda.synchronize()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r5090")
    ap.add_argument("--no-hash", action="store_true", help="跳過 checkpoint sha256（較快）")
    args = ap.parse_args()
    d = out_dir(f"x0/{args.run}")

    props = torch.cuda.get_device_properties(0)
    rec = {
        **env_info(),
        "venv": sys.prefix,
        "argv": sys.argv,
        "os": platform.platform(),
        "kernel": platform.release(),
        "cpu": _sh(["bash", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Socket'"]),
        "ram": _sh(["bash", "-c", "free -g | head -2"]),
        "gpu": {
            "name": props.name,
            "total_memory_GiB": props.total_memory / 2**30,
            "multi_processor_count": props.multi_processor_count,
            "capability": f"{props.major}.{props.minor}",
            "nvidia_smi": _sh(["nvidia-smi", "--query-gpu=name,driver_version,vbios_version,pcie.link.gen.max,"
                               "pcie.link.width.max,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem,"
                               "persistence_mode,display_active", "--format=csv"]),
        },
        "torch_arch_list": torch.cuda.get_arch_list(),
        "torch_backends": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark_default": torch.backends.cudnn.benchmark,
            "cudnn_deterministic_default": torch.backends.cudnn.deterministic,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "packages": pkg_versions(),
        "nvcc_on_path": _sh(["bash", "-c", "command -v nvcc && nvcc --version | tail -1 || echo none"]),
        "CUDA_HOME": os.environ.get("CUDA_HOME"),
        "repo_commit": _sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "repo_dirty": _sh(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]),
        "submodules": _sh(["git", "-C", str(ROOT), "submodule", "status"]),
        "upstream_dirty": _sh(["git", "-C", str(UPSTREAM), "status", "--porcelain", "--untracked-files=no"]),
        "env_vars": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE",
                                                    "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF")},
        "kernel_check": kernel_check(),
    }
    if not args.no_hash:
        rec["checkpoints"] = checkpoint_hashes()
    # The records are published with the code: write paths under the home directory as ~/... (no user names).
    home = str(Path.home())
    rec = json.loads(json.dumps(rec).replace(home + "/", "~/"))
    save_json(rec, d / "environment.json")
    ok = {k: v["ok"] for k, v in rec["kernel_check"].items()}
    print(f"GPU {props.name} sm_{props.major}{props.minor}  torch {torch.__version__}  arch {torch.cuda.get_arch_list()}")
    print("packages:", rec["packages"])
    print("kernel_check:", ok)
    for k, v in rec["kernel_check"].items():
        if not v["ok"]:
            print(f"  {k}: {v['error']}")
    print("SDPA backends:", {k: v["ok"] for k, v in rec["kernel_check"]["sdpa"].get("backends", {}).items()})
    print("→", d / "environment.json")


if __name__ == "__main__":
    main()
