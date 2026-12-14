"""GeoBoN（重新實作）在 H0-RoboCasa 存檔點上的離線評估。

評估器：GeoBoN（arXiv 2607.17454）§3.2 的 cross-view depth reprojection inconsistency。
  每個候選的預測未來主視角 Î_pri 與手腕視角 Î_wri 一起送進凍結的幾何模型，取主視角深度 d_vggt、
  兩個視角的相機；把手腕視角的點雲投影到主視角，得到投影深度 d_proj，
      e_depth = mean_{p∈Ω} | log(d_proj(p) / d_vggt(p)) |，
  Ω = 投影落在主視角影像內、深度為正、兩邊信心 > γ 的像素；Ω 為空時給極大值。選 e_depth 最小的候選。
與論文的差異：論文用 VGGT-Ω（未公開），這裡用公開的 VGGT-1B。VGGT-1B 的信心值 = 1 + exp(·) ≥ 1，
論文的 γ = 0.5 對它等於不過濾；另報一個以每張影像信心中位數為門檻的版本（geo_med）。

候選與未來影像來自 c0_robocasa_dump.py（parallel decoding，與 H0 的候選逐位元相同）；
真實結果（success、G）沿用 H0 的 snapshots.jsonl。

輸出 outputs/geobon/<run>/：scores.jsonl（每個存檔點 8 個 e_depth）、summary.json
用法：
    RC=third_party/cosmos-policy/.venv-robocasa/bin/python
    $RC experiments/geobon_robocasa_score.py --c0-run h0_replay --h0-run robocasa_h0 --run h0
"""

import argparse
import json
import time

from common import OUTPUTS, env_info, out_dir, save_json

import numpy as np
import torch
import torch.nn.functional as F

BIG = 1e3


def load_vggt():
    from vggt.models.vggt import VGGT

    m = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    return m


def to_input(imgs: np.ndarray, size=518) -> torch.Tensor:
    """(..., H, W, 3) uint8 → (..., 3, size, size) float in [0, 1]（VGGT 的輸入格式）。"""
    x = torch.from_numpy(imgs).float().div(255.0)
    lead = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    return x.reshape(*lead, 3, size, size)


@torch.no_grad()
def score_batch(model, pri: np.ndarray, wri: np.ndarray, conf_mode: str = "paper", gamma: float = 0.5):
    """pri、wri：(N, H, W, 3)。回傳每個候選的 e_depth（N,）與有效像素比例。"""
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    imgs = torch.stack([to_input(pri), to_input(wri)], dim=1).contiguous().cuda()  # (N, 2, 3, S, S)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(imgs)
    S = imgs.shape[-1]
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (S, S))  # (N, 2, 3, 4)、(N, 2, 3, 3)
    depth = pred["depth"].float()  # (N, 2, S, S, 1)
    conf = pred["depth_conf"].float()  # (N, 2, S, S)
    es, fr = [], []
    for i in range(imgs.shape[0]):
        # 手腕視角的點雲（世界座標＝VGGT 第一張影像，也就是主視角的相機座標）
        pts = unproject_depth_map_to_point_map(depth[i, 1:2].cpu().numpy(), extr[i, 1:2].cpu().numpy(),
                                               intr[i, 1:2].cpu().numpy())[0].reshape(-1, 3)
        E0, K0 = extr[i, 0].cpu().numpy(), intr[i, 0].cpu().numpy()
        cam = pts @ E0[:, :3].T + E0[:, 3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K0[0, 0] * cam[:, 0] / z + K0[0, 2]
            v = K0[1, 1] * cam[:, 1] / z + K0[1, 2]
        ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
        c_pri, c_wri = conf[i, 0].cpu().numpy(), conf[i, 1].cpu().numpy().reshape(-1)
        if conf_mode == "paper":
            g_pri = g_wri = gamma
        else:  # 每張影像信心中位數
            g_pri, g_wri = np.median(c_pri), np.median(c_wri)
        ok = (z > 0) & (ui >= 0) & (ui < S) & (vi >= 0) & (vi < S) & (c_wri > g_wri)
        idx = np.where(ok)[0]
        d_pri = depth[i, 0, :, :, 0].cpu().numpy()
        ok2 = c_pri[vi[idx], ui[idx]] > g_pri
        idx = idx[ok2]
        dv = d_pri[vi[idx], ui[idx]]
        good = dv > 0
        idx, dv = idx[good], dv[good]
        if idx.size == 0:
            es.append(BIG)
            fr.append(0.0)
        else:
            es.append(float(np.mean(np.abs(np.log(z[idx] / dv)))))
            fr.append(idx.size / z.size)
    return np.asarray(es), np.asarray(fr)


# ---------------------------------------------------------------------------------------------
# Calibrated-camera variant (our modification, not the original GeoBoN; used in geobon_ar_robocasa.py):
# The public VGGT-1B registers poorly on Cosmos-generated 224px primary/wrist images (in only ~40–47% of pairs
# does the wrist point cloud project into the primary view, versus 98% for real images), and failures give
# e=BIG, so whole save points tie and fall back to the first candidate. So camera poses are not taken from VGGT:
#   - Primary view: a fixed camera on the robot base; intrinsics/extrinsics come from the simulator
#     (for the upright model-space image).
#   - Future wrist view: predicted future proprio (eef position + xyzw quaternion, with a fixed 90° offset
#     from the eef site) × the fixed wrist-camera mount.
#   - Depth: VGGT (fed only the two future images, as in GeoBoN) gives depth sharing one scale. The metric
#     scale is unknown (estimating it from camera distance failed validation), so take the k that
#     minimizes the error.
# e_cal = min_k median_Ω |log(z_proj / d_pri)|; Ω = pixels that project inside the primary view.
# Validation (real images): the correct pair beats a mismatched one (wrist image from another episode of the same task) at 76% of save points.
# Limitation: the countertop is close to a plane, so cm-level pose errors barely change e; the metric checks image-content consistency.
# ---------------------------------------------------------------------------------------------
K_GRID = np.exp(np.linspace(np.log(0.1), np.log(30), 25))


def _pose(p, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def calib_context(d):
    """Fixed geometry from one C0 snapshot npz: the eef→wrist-camera mount and the proprio-quaternion→eef-site offset."""
    from scipy.spatial.transform import Rotation as Rot

    T_we = _pose(d["eef_pos"], d["eef_rot"])
    R_q = Rot.from_quat(d["proprio"][5:9]).as_matrix()
    return dict(T_eef_wristcam=np.linalg.inv(T_we) @ d["T_world_from_wrist"],
                C=d["eef_rot"].T @ R_q,  # R_q = R_site · C
                K_pri=d["K_primary"], T_w_pri=d["T_world_from_primary"], K_wri=d["K_wrist"],
                T_w_wri_cur=d["T_world_from_wrist"], cur_pri=d["cur_primary"], cur_wri=d["cur_wrist"])


def wrist_pose_from_proprio(ctx, proprio):
    """Proprio (9,: gripper qpos 2, eef pos 3, xyzw quaternion 4) → world pose of the wrist camera (4, 4)."""
    from scipy.spatial.transform import Rotation as Rot

    R_site = Rot.from_quat(proprio[5:9]).as_matrix() @ ctx["C"].T
    return _pose(proprio[2:5], R_site) @ ctx["T_eef_wristcam"]


def reproj_err_free_scale(d_wri, d_pri, K_wri, K_pri, T_w_wri, T_w_pri, stride=2, min_frac=0.02):
    """Unproject wrist depth (unknown scale k) → primary camera; return min_k median |log(z_proj/(k·d_pri))| and the valid fraction."""
    S = d_wri.shape[0]
    ys, xs = np.mgrid[0:S:stride, 0:S:stride]
    z = d_wri[::stride, ::stride].reshape(-1)
    ray = np.stack([(xs.reshape(-1) - K_wri[0, 2]) / K_wri[0, 0], (ys.reshape(-1) - K_wri[1, 2]) / K_wri[1, 1],
                    np.ones_like(z)])
    T = np.linalg.inv(T_w_pri) @ T_w_wri

    def at(k):
        pc = T[:3, :3] @ (ray * (k * z)) + T[:3, 3:4]
        zc = pc[2]
        with np.errstate(all="ignore"):
            u = np.round(K_pri[0, 0] * pc[0] / zc + K_pri[0, 2]).astype(np.int64)
            v = np.round(K_pri[1, 1] * pc[1] / zc + K_pri[1, 2]).astype(np.int64)
        ok = (zc > 1e-3) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
        if ok.sum() < min_frac * z.size:
            return BIG, 0.0
        dp = k * d_pri[v[ok], u[ok]]
        return float(np.median(np.abs(np.log(zc[ok] / np.maximum(dp, 1e-6))))), float(ok.mean())

    coarse = [at(k) for k in K_GRID]
    i = int(np.argmin([c[0] for c in coarse]))
    if coarse[i][0] >= BIG:
        return BIG, 0.0
    step = np.log(K_GRID[1] / K_GRID[0])
    fine = [at(K_GRID[i] * np.exp(t)) for t in np.linspace(-step, step, 13)]
    return min(fine + [coarse[i]], key=lambda c: c[0])


@torch.no_grad()
def vggt_depth(model, pri, wri, chunk=8):
    """pri, wri: (N, H, W, 3) → depth (N, 2, S, S) (VGGT run jointly on the two views; same scale within a pair)."""
    out = []
    for j in range(0, len(pri), chunk):
        imgs = torch.stack([to_input(pri[j:j + chunk]), to_input(wri[j:j + chunk])], dim=1).contiguous().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(imgs)
        out.append(pred["depth"].float()[..., 0].cpu().numpy())
    return np.concatenate(out)


def score_calibrated(model, ctx, pri, wri, T_w_wri, size=518):
    """pri, wri: (N, H, W, 3); T_w_wri: (N, 4, 4) wrist camera pose. Returns e (N,) and valid fraction (N,)."""
    sc = np.diag([size / pri.shape[1], size / pri.shape[1], 1.0])
    K_pri, K_wri = sc @ ctx["K_pri"], sc @ ctx["K_wri"]
    dep = vggt_depth(model, pri, wri)
    res = [reproj_err_free_scale(dep[i, 1], dep[i, 0], K_wri, K_pri, T_w_wri[i], ctx["T_w_pri"]) for i in range(len(pri))]
    return np.asarray([r[0] for r in res]), np.asarray([r[1] for r in res])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c0-run", default="h0_replay")
    ap.add_argument("--h0-run", default="robocasa_h0")
    ap.add_argument("--run", default="h0")
    args = ap.parse_args()

    out = out_dir(f"geobon/{args.run}")
    save_json(env_info(), out / "env.json")
    c0 = OUTPUTS / "c0" / args.c0_run
    index = [json.loads(line) for line in open(c0 / "index.jsonl")]
    h0 = {(s["task"], s["episode"], s["decision"]): s
          for s in (json.loads(line) for line in open(OUTPUTS / "h0" / args.h0_run / "snapshots.jsonl"))}
    model = load_vggt()

    rows = []
    t_total, n_cand = 0.0, 0
    with open(out / "scores.jsonl", "w") as fo:
        for rec in index:
            d = np.load(c0 / f"{rec['name']}.npz")
            torch.cuda.synchronize()
            t = time.perf_counter()
            e_paper, f_paper = score_batch(model, d["fut_primary"], d["fut_wrist"], "paper")
            torch.cuda.synchronize()
            t_total += time.perf_counter() - t
            n_cand += len(e_paper)
            e_med, f_med = score_batch(model, d["fut_primary"], d["fut_wrist"], "median")
            s = h0[(rec["task"], rec["episode"], rec["decision"])]
            row = dict(name=rec["name"], e_paper=e_paper.tolist(), valid_frac_paper=f_paper.tolist(),
                       e_med=e_med.tolist(), valid_frac_med=f_med.tolist(), values_match=rec["values_match"])
            rows.append((s, row))
            fo.write(json.dumps(row) + "\n")
            print(f"[geobon] {rec['name']}: e={np.round(e_paper, 4).tolist()}", flush=True)

    # ---- 評估：沿用 H0 的指標（h0_seed_debias） ----
    import h0_seed_debias as HD

    snaps = []
    for s, row in rows:
        s = dict(s)
        s["geo"] = (-np.asarray(row["e_paper"])).tolist()
        s["geo_med"] = (-np.asarray(row["e_med"])).tolist()
        snaps.append(s)
    G = [np.array([np.mean([o["G"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    succ = [np.array([np.mean([o["success"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    var_idx = [i for i, g in enumerate(G) if np.ptp(g) > 0]
    mixed_idx = [i for i, x in enumerate(succ) if np.ptp(x) > 0]
    rng = np.random.default_rng(0)
    summary = dict(n_snapshots=len(snaps), n_G_varying=len(var_idx), n_mixed=len(mixed_idx),
                   vggt_seconds_per_candidate=t_total / max(n_cand, 1),
                   all_values_match_h0=all(r["values_match"] for _, r in rows))
    HD.KEYS.update({"geo": "GeoBoN e_depth（γ=0.5）", "geo_med": "GeoBoN e_depth（信心中位數）"})
    for key in ("values", "geo", "geo_med"):
        W, null99, mean_rank = HD.seed_consistency(snaps, key, rng)
        for deb in (False, True):
            r = HD.evaluate(HD.scores(snaps, key, range(len(snaps)), deb), G, succ, var_idx, mixed_idx, rng)
            summary[f"{key}{'_debiased' if deb else ''}"] = dict(r, kendall_w=W, kendall_w_null99=null99)
    summary["first_candidate_chosen_success"] = float(np.mean([succ[i][0] for i in mixed_idx]))
    summary["random_chosen_success"] = float(np.mean([succ[i].mean() for i in mixed_idx]))
    summary["oracle_chosen_success"] = float(np.mean([succ[i].max() for i in mixed_idx]))
    # 全部 42 點的期望成功率（非混合點上所有候選相同）
    def overall(choice):
        return float(np.mean([succ[i][choice(i)] for i in range(len(snaps))]))

    summary["overall_success_first_candidate"] = overall(lambda i: 0)
    summary["overall_success_geo"] = overall(lambda i: int(np.argmax(snaps[i]["geo"])))
    summary["overall_success_pd_value"] = overall(lambda i: int(np.argmax(snaps[i]["values"])))
    summary["overall_success_random"] = float(np.mean([succ[i].mean() for i in range(len(snaps))]))
    summary["overall_success_oracle"] = float(np.mean([succ[i].max() for i in range(len(snaps))]))
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
