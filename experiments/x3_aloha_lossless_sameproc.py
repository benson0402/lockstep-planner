"""X3：AR2 的「無損」在同一個 process 內是否逐位元成立（5090 上跨 process 比對失敗的原因檢查）。

背景：5090 上 AR2 的 serial_lossless 和 AR0 官方（兩個不同 process）只有 13/20 選同一個候選、value 不逐位元相同，
但 3090 上是 20/20 逐位元相同。兩個腳本都維持官方 loader 的 cudnn.benchmark=True，每個 process 自己 autotune
conv 演算法（AR11），所以跨 process 比對不能證明或否定無損。

這裡在同一個 process 內，對每個觀測依序執行：
  official   官方 get_server_action（每個候選各自 encode、future 有 decode）
  lossless   AR2 serial_lossless（encode 一次、不 decode）
  batched_fv AR2 batched_fv（future／value 批次化，action 仍逐一）
  official2  官方再跑一次（同 process 內的決定性）
比較 value（8 個候選）、15 個成員 value、action 是否逐位元相同。
--cudnn official：維持官方 loader 設定；--cudnn fixed：關掉 benchmark、打開 deterministic（AR11 的 fixed）。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x3_aloha_lossless_sameproc.py --run r5090 --cudnn official
    HF_HUB_OFFLINE=1 $AL experiments/x3_aloha_lossless_sameproc.py --run r5090 --cudnn fixed
"""

import argparse
import json

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r5090")
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--cudnn", choices=("official", "fixed"), required=True)
    a = ap.parse_args()
    out = out_dir(f"x3/{a.run}")

    import json_numpy
    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import N, FastAR, run_serial_lossless
    from ar5_aloha_pool import fix_cudnn
    from cosmos_policy.experiments.robot import cosmos_utils as CU
    from cosmos_policy.experiments.robot.aloha import deploy as D

    server = D.PolicyServer(D.DeployConfig(**PLANNING_CFG))
    fast = FastAR(server)
    before = fix_cudnn(a.cudnn == "fixed")
    save_json(env_info() | {"cudnn_after_load": before, "args": vars(a),
                            "cudnn_now": dict(benchmark=torch.backends.cudnn.benchmark,
                                              deterministic=torch.backends.cudnn.deterministic)},
              out / f"env_{a.cudnn}.json")
    obs_list = sample_observations(a.n_obs, 0)

    members = []
    orig_agg = CU.aggregate_value_predictions

    def agg(values, scheme):
        members.append([float(v.flatten()[0]) for v in values])
        return orig_agg(values, scheme)

    def official(p):
        p = dict(p, return_all_query_results=True)
        members.clear()
        CU.aggregate_value_predictions = agg
        try:
            resp = server.get_server_action(p)
        finally:
            CU.aggregate_value_predictions = orig_agg
        assert not isinstance(resp, str)
        r = json_numpy.loads(resp.body.decode())
        return ([float(x) for x in r["all_value_predictions"]], [list(m) for m in members],
                np.asarray(r["all_actions"], dtype=np.float32))

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def cmp(x, y):
        (v1, m1, a1), (v2, m2, a2) = x, y
        v1, v2, m1, m2 = map(np.asarray, (v1, v2, m1, m2))
        return dict(values_bitwise=bool(np.array_equal(v1, v2)), members_bitwise=bool(np.array_equal(m1, m2)),
                    actions_bitwise=bool(np.array_equal(a1.reshape(N, -1), a2.reshape(N, -1))),
                    max_abs_value=float(np.max(np.abs(v1 - v2))),
                    max_abs_action=float(np.max(np.abs(a1.reshape(N, -1) - a2.reshape(N, -1)))),
                    same_selection=int(np.argmax(v1)) == int(np.argmax(v2)))

    recs = []
    with torch.inference_mode(), open(out / f"sameproc_{a.cudnn}.jsonl", "w") as fo:
        official(P(obs_list[0]))  # warmup（autotune 在這裡完成）
        run_serial_lossless(server, P(obs_list[0]))
        for o in obs_list:
            r_off = official(P(o))
            v, m, _, acts = run_serial_lossless(server, P(o))
            r_ll = (v, m, acts)
            v, m, _, acts = fast.decide(P(o), max_batch=24, merge12=False, batch_action=False)
            r_bfv = (v, m, acts)
            r_off2 = official(P(o))
            rec = dict(id=o["id"], task=o["task"], cudnn=a.cudnn,
                       lossless_vs_official=cmp(r_ll, r_off), batched_fv_vs_official=cmp(r_bfv, r_off),
                       official_repeat=cmp(r_off2, r_off))
            recs.append(rec)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[x3 {a.cudnn}] {o['id']}: lossless bitwise={rec['lossless_vs_official']['values_bitwise']} "
                  f"action={rec['lossless_vs_official']['actions_bitwise']}；batched_fv 同選 "
                  f"{rec['batched_fv_vs_official']['same_selection']} 誤差 {rec['batched_fv_vs_official']['max_abs_value']:.1e}；"
                  f"官方重跑 bitwise={rec['official_repeat']['values_bitwise']}", flush=True)
    summ = {}
    for k in ("lossless_vs_official", "batched_fv_vs_official", "official_repeat"):
        summ[k] = {f: float(np.mean([r[k][f] for r in recs])) for f in recs[0][k]}
        summ[k]["max_abs_value_max"] = float(max(r[k]["max_abs_value"] for r in recs))
    summ["n"] = len(recs)
    save_json(summ, out / f"summary_{a.cudnn}.json")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
