"""Populate the cache only after obtaining permission for the NVIDIA models."""
from huggingface_hub import snapshot_download, hf_hub_download


if __name__ == "__main__":
    for name in ("tokenizer/tokenizer.pth", "model-480p-16fps.pt"):
        hf_hub_download("nvidia/Cosmos-Predict2-2B-Video2World", filename=name)
    for model in ("nvidia/Cosmos-Policy-ALOHA-Predict2-2B", "nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B"):
        snapshot_download(model, max_workers=4)
    snapshot_download("nvidia/ALOHA-Cosmos-Policy", repo_type="dataset", max_workers=2)
