"""C0（初版）：重播 H0-RoboCasa 的存檔點，保存候選與 PD 草稿，供離線評估器（GeoBoN 等）使用。

推論模式：**parallel decoding**（RoboCasa checkpoint，action 5 步；與 H0 的候選完全相同）。

做法：
  - 用與 H0 相同的設定重建每個 episode，重跑 base 策略到第 1、4、7 次決策，取得當時的觀測；
  - 在每個存檔點用 seed 195..202 生成 8 個候選（官方 get_action，parallel decoding），
    decode 未來影像（主視角 left、副視角 right、手腕），並保存 PD value 與生成的 latent；
  - 用 H0 snapshots.jsonl 記錄的 PD value 檢查候選是否完全重現（重播決定性）。
  不重跑後續 rollout：真實結果（success、G）直接沿用 H0。

輸出 outputs/c0/<run>/<task>_ep<e>_d<k>.npz 與 index.jsonl。
影像一律存成模型空間的方向：robosuite 以 OpenGL 慣例輸出（上下顛倒），官方 flip_images 會先翻正，
所以 decode 出的未來影像已是正的；目前影像也翻正後保存。相機內參對應未翻轉的模擬器影像，用於 gate 時要注意。

用法（檔名含 robocasa，官方 constants.py 會選 32 步 chunk）：
    RC=third_party/cosmos-policy/.venv-robocasa/bin/python
    $RC experiments/c0_robocasa_dump.py --h0-run robocasa_h0 --run h0_replay
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import OUTPUTS, env_info, out_dir, save_json  # noqa: E402
from fastpath import EncodeCache, joint_values  # noqa: E402
from h0_robocasa import NUM_STEPS_WAIT, Policy, robocasa_cfg, step_env  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROBOCASA_INDICES_TO_REPLACE = [0, 1, 5, 6]
CAMS = {"primary": "robot0_agentview_left", "secondary": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}


def camera_params(env, H, W):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    out = {}
    for k, c in CAMS.items():
        out[f"K_{k}"] = get_camera_intrinsic_matrix(env.sim, c, H, W)
        out[f"T_world_from_{k}"] = get_camera_extrinsic_matrix(env.sim, c)
    return out


def eef_state(env):
    try:
        return _eef_state(env)
    except Exception as e:  # noqa: BLE001
        print(f"[c0] 讀不到末端執行器狀態：{e}", flush=True)
        return np.full(3, np.nan), np.full((3, 3), np.nan)


def _eef_state(env):
    robot = env.robots[0]
    arm = robot.arms[0] if hasattr(robot, "arms") else "right"
    site = robot.eef_site_id[arm] if isinstance(robot.eef_site_id, dict) else robot.eef_site_id
    return np.array(env.sim.data.site_xpos[site]), np.array(env.sim.data.site_xmat[site]).reshape(3, 3)


class Dumper(Policy):
    def dump(self, raw, task, seeds):
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        obs = self._obs(raw)
        acts, vals, lats, imgs = [], [], [], {k: [] for k in ("future_image", "future_image2", "future_wrist_image")}
        self.cache.reset()
        with self.cache.active():
            for s in seeds:
                r = self._query(obs, task, s)
                acts.append(np.asarray(r["actions"]))
                vals.append(float(joint_values(r["generated_latent"])[0]))
                lats.append(r["generated_latent"][0].to(torch.float16).cpu().numpy())
                li = r["latent_indices"]
                pred = CU.get_future_images_from_generated_samples(
                    self.model, r["generated_latent"].clone(), self.cfg, r["orig_clean_latent_frames"],
                    ROBOCASA_INDICES_TO_REPLACE,
                    li["future_wrist_image_latent_idx"], -1,
                    li["future_image_latent_idx"], li["future_image2_latent_idx"],
                    temporal_compression_factor=CU.COSMOS_TEMPORAL_COMPRESSION_FACTOR)
                for k in imgs:  # 模型空間的影像（RoboCasa 已翻正），直接保存
                    imgs[k].append(np.asarray(pred[k][0]))
        return np.stack(acts), np.asarray(vals), np.stack(lats), {k: np.stack(v) for k, v in imgs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h0-run", default="robocasa_h0")
    ap.add_argument("--run", default="h0_replay")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    import robocasa  # noqa: F401
    from cosmos_policy.experiments.robot.cosmos_utils import get_model, init_t5_text_embeddings_cache, load_dataset_stats
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import create_robocasa_env
    from cosmos_policy.utils.utils import set_seed_everywhere

    snaps = [json.loads(line) for line in open(OUTPUTS / "h0" / args.h0_run / "snapshots.jsonl")]
    by_ep = {}
    for s in snaps:
        by_ep.setdefault((s["task"], s["episode"]), []).append(s)

    out = out_dir(f"c0/{args.run}")
    save_json(env_info(), out / "env.json")
    cfg = robocasa_cfg()
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    pol = Dumper(cfg, model, stats)

    with open(out / "index.jsonl", "w") as fidx:
        for (task, ep), ss in by_ep.items():
            t0 = time.time()
            want = {s["decision"]: s for s in ss}
            cfg.task_name = task
            env, _ = create_robocasa_env(cfg, seed=cfg.seed * ep * 256, episode_idx=ep)
            raw = env.reset()
            lang = env.get_ep_meta()["lang"]
            for _ in range(NUM_STEPS_WAIT):
                raw, _, _, _ = env.step(np.zeros(env.action_spec[0].shape))
            t, k, queue = 0, 0, []
            while want and t < 10_000:
                if not queue:
                    if k in want:
                        s = want.pop(k)
                        assert t == s["t_snap"], (task, ep, k, t, s["t_snap"])
                        acts, vals, lats, imgs = pol.dump(raw, lang, s["seeds"])
                        H, W = imgs["future_image"].shape[1:3]
                        flip = (lambda a: np.ascontiguousarray(np.flipud(a))) if cfg.flip_images else (lambda a: a)
                        cur = {f"cur_{n}": flip(np.asarray(raw[f"{c}_image"])) for n, c in CAMS.items()}
                        p, R = eef_state(env)
                        name = f"{task}_ep{ep}_d{k}"
                        np.savez_compressed(out / f"{name}.npz", actions=acts, pd_values=vals, latents=lats,
                                            **{f"fut_{n}": imgs[key] for n, key in
                                               (("primary", "future_image"), ("secondary", "future_image2"),
                                                ("wrist", "future_wrist_image"))},
                                            **cur, **camera_params(env, H, W), eef_pos=p, eef_rot=R,
                                            proprio=np.asarray(pol._obs(raw)["proprio"]))
                        rec = dict(name=name, task=task, episode=ep, decision=k, t_snap=t,
                                   pd_values=vals.tolist(), h0_values=s["values"],
                                   values_match=bool(np.array_equal(vals, np.asarray(s["values"]))),
                                   max_abs_diff=float(np.max(np.abs(vals - np.asarray(s["values"])))))
                        fidx.write(json.dumps(rec) + "\n")
                        fidx.flush()
                        print(f"[c0] {name}: 與 H0 PD value 相同={rec['values_match']}（最大差 {rec['max_abs_diff']:.1e}）", flush=True)
                    queue = pol.act(raw, lang, cfg.seed)
                    k += 1
                raw, _, _, _ = step_env(env, queue.pop(0))
                t += 1
                if env._check_success():
                    break
            assert not want, f"未到達的存檔點：{task} ep{ep} {list(want)}"
            env.close()
            print(f"[c0] {task} ep{ep} 完成（{time.time() - t0:.0f} s）", flush=True)


if __name__ == "__main__":
    main()
