"""AR12：CRN 的泛化——RoboCasa、同 checkpoint 的 AR value，雜訊結構與選擇是否也是共模主導。

推論模式：**AR（同 checkpoint）**，`Cosmos-Policy-RoboCasa-Predict2-2B`（RoboCasa 沒有官方 planning model）。
候選 action 來自 parallel decoding（5 步，seed 195..202，與 H0／C0 相同，在 C0 的 42 個存檔點上）；AR 階段以
每個候選的 action 為條件生成 future（1 步）再生成 value（1 步），與 H0 的 values_ar 同設定。

每個候選的成員（future＋value 一對，各 1 步；future 與 value 用同一個 seed，同 H0 的呼叫方式）：
  ind：seed = 候選 seed + 1000·(1 + m)        （各候選不同，像官方）
  crn：seed = 300000 + 1000·m                  （所有候選共用）
m = k + K·r，k 是組內第 k 個成員、r 是第 r 組重複。每個候選 2 種 × R 組 × K 個成員。

分析（--analyze）：
  - 各 scheme 的候選相對雜訊變異（K 成員平均、單一成員），單一成員的共模比例；
  - 換一組 seed 選同一個候選的比例；
  - 用 H0 的真實結果（每個候選 2 次後續）看選中候選的成功率 vs 隨機（成敗混合點）——預期都等於隨機（條件 A）。

輸出 outputs/ar12/<run>/members.npz、index.json、summary.json
    RC=third_party/cosmos-policy/.venv-robocasa/bin/python
    HF_HUB_OFFLINE=1 $RC experiments/ar12_robocasa_crn.py --run main          # 生成，約 40 分鐘
    $RC experiments/ar12_robocasa_crn.py --run main --analyze
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import itertools
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import OUTPUTS, env_info, out_dir, save_json  # noqa: E402

import numpy as np  # noqa: E402

K, R = 4, 3
SCHEMES = ("ind", "crn")


def seed_of(scheme, cand_seed, m):
    return cand_seed + 1000 * (1 + m) if scheme == "ind" else 300000 + 1000 * m


@contextlib.contextmanager
def no_future_decode():
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    orig = CU.get_future_images_from_generated_samples
    CU.get_future_images_from_generated_samples = lambda *a, **k: {}
    try:
        yield
    finally:
        CU.get_future_images_from_generated_samples = orig


def generate(args, out, index, h0):
    import torch

    from cosmos_policy.experiments.robot.cosmos_utils import (get_future_state_prediction, get_model,
                                                              get_value_prediction, init_t5_text_embeddings_cache,
                                                              load_dataset_stats)
    from cosmos_policy.utils.utils import set_seed_everywhere
    from geobon_ar_robocasa import get_langs
    from h0_robocasa import Policy, robocasa_cfg

    cfg = robocasa_cfg()
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    langs = get_langs(cfg, sorted({(r["task"], r["episode"]) for r in index}))
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    torch.backends.cudnn.benchmark = False  # AR11：關掉 benchmark 才能跨 process 重現
    torch.backends.cudnn.deterministic = True
    pol = Policy(cfg, model, stats)
    c0 = OUTPUTS / "c0" / args.c0_run
    V = np.zeros((len(index), 8, len(SCHEMES), R, K))
    t_start = time.time()
    with torch.inference_mode(), no_future_decode():
        for n, rec in enumerate(index):
            d = np.load(c0 / f"{rec['name']}.npz")
            s = h0[(rec["task"], rec["episode"], rec["decision"])]
            obs = dict(primary_image=d["cur_primary"], secondary_image=d["cur_secondary"],
                       wrist_image=d["cur_wrist"], proprio=d["proprio"])
            lang = langs[(rec["task"], rec["episode"])]
            pol.cache.reset()
            with pol.cache.active():
                for i, cs in enumerate(s["seeds"]):
                    r = pol._query(obs, lang, cs)
                    li = r["latent_indices"]
                    base = dict(r["data_batch"])
                    for a, scheme in enumerate(SCHEMES):
                        for rep in range(R):
                            for k in range(K):
                                sd = seed_of(scheme, cs, k + K * rep)
                                db = dict(base)
                                fs = get_future_state_prediction(
                                    cfg, model=model, data_batch=db, generated_latent_with_action=r["generated_latent"],
                                    orig_clean_latent_frames=r["orig_clean_latent_frames"],
                                    future_proprio_latent_idx=li["future_proprio_latent_idx"],
                                    future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                                    future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                                    future_image_latent_idx=li["future_image_latent_idx"],
                                    future_image2_latent_idx=li["future_image2_latent_idx"],
                                    seed=sd, num_denoising_steps_future_state=cfg.num_denoising_steps_future_state)
                                v = get_value_prediction(cfg, model=model, data_batch=db,
                                                         future_state_samples_list=fs["future_state_samples_list"],
                                                         seed=sd, num_denoising_steps_value=cfg.num_denoising_steps_value)
                                V[n, i, a, rep, k] = float(v["value_prediction"])
            np.savez(out / "members.npz", V=V, n_done=n + 1)
            el = time.time() - t_start
            print(f"[ar12] {n + 1}/{len(index)} {rec['name']}：累計 {el / 60:.1f} 分鐘", flush=True)


def outcomes_matrix(s):
    oc = s["outcomes"]
    if isinstance(oc, str):
        oc = ast.literal_eval(oc)
    return np.array([[float(x["success"]) for x in cand] for cand in oc])  # (8, 2)


def analyze(out, index, h0):
    z = np.load(out / "members.npz")
    V = z["V"][: int(z["n_done"])]
    idx = index[: len(V)]
    res = {"n_snapshots": len(V)}
    for a, scheme in enumerate(SCHEMES):
        X = V[:, :, a]  # (S, 8, R, K)
        M = X.mean(-1)  # K 成員平均 (S, 8, R)
        rel = M - M.mean(1, keepdims=True)
        noise_mean = float(rel.var(-1, ddof=1).mean() * 8 / 7)
        single = X[..., 0] - X[..., 0].mean(1, keepdims=True)  # 單一成員 (S, 8, R)
        noise_single = float(single.var(-1, ddof=1).mean() * 8 / 7)
        winners = M.argmax(1)  # (S, R)
        agree = float(np.mean([np.mean([w[p] == w[q] for p, q in itertools.combinations(range(R), 2)]) for w in winners]))
        res[scheme] = dict(rel_noise_var_Kmean=noise_mean, rel_noise_var_single=noise_single, self_agree=agree)
    res["common_mode_fraction_single"] = 1 - res["crn"]["rel_noise_var_single"] / res["ind"]["rel_noise_var_single"]
    # 候選間真實差異：用全部成員（兩種 scheme、所有重複）的平均，扣掉估計雜訊
    allm = V.mean((2, 3, 4))
    tot = float((allm - allm.mean(1, keepdims=True)).var(1, ddof=1).mean())
    res["between_var_est"] = tot
    res["snr_crn"] = tot / res["crn"]["rel_noise_var_Kmean"]
    res["snr_ind"] = tot / res["ind"]["rel_noise_var_Kmean"]
    # 真實結果：選中候選的成功率（成敗混合點），每個 scheme × 每組重複各選一次
    sel = {}
    mixed = []
    for n, rec in enumerate(idx):
        s = h0[(rec["task"], rec["episode"], rec["decision"])]
        O = outcomes_matrix(s).mean(1)  # 每個候選的成功率（2 次後續）
        if 0 < O.mean() < 1:
            mixed.append(n)
        for a, scheme in enumerate(SCHEMES):
            for rep in range(R):
                sel.setdefault(scheme, []).append((n, float(O[int(V[n, :, a, rep].mean(-1).argmax())]), float(O.mean())))
    for scheme, rows in sel.items():
        rm = [r for r in rows if r[0] in mixed]
        res[f"success_{scheme}_mixed"] = float(np.mean([r[1] for r in rm])) if rm else None
    res["success_random_mixed"] = float(np.mean([outcomes_matrix(h0[(idx[n]["task"], idx[n]["episode"], idx[n]["decision"])]).mean()
                                                 for n in mixed])) if mixed else None
    res["n_mixed"] = len(mixed)
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--c0-run", default="h0_replay")
    ap.add_argument("--h0-run", default="robocasa_h0")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = out_dir(f"ar12/{args.run}")
    index = [json.loads(line) for line in open(OUTPUTS / "c0" / args.c0_run / "index.jsonl")]
    if args.limit:
        index = index[: args.limit]
    h0 = {(s["task"], s["episode"], s["decision"]): s
          for s in (json.loads(line) for line in open(OUTPUTS / "h0" / args.h0_run / "snapshots.jsonl"))}
    if args.analyze:
        return analyze(out, index, h0)
    save_json(env_info() | dict(args=vars(args), K=K, R=R), out / "env.json")
    generate(args, out, index, h0)
    analyze(out, index, h0)


if __name__ == "__main__":
    main()
