"""把每一折的結果彙整成報告的數字（final_summary.json）。
報告裡單打的數字都是「8 折的平均」（每折 = 留一場比賽當測試）；95% 信賴區間以比賽為單位重抽 20,000 次後取平均的 2.5%／97.5% 分位。
輸入：f1fix_<場>.json（找擊球，s1fix.py 產生）、s3f_<場>.json（球種，s3final.py outer 產生）。用法：python summarize.py"""
import json, numpy as np
M = [2, 3, 4, 8, 9, 16, 20, 31]; B = 20000; rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v); idx = rng.integers(0, len(v), (B, len(v))); return [round(float(x), 3) for x in np.percentile(v[idx].mean(1), [2.5, 97.5])]
H = {m: json.load(open(f"f1fix_{m}.json")) for m in M}
S1 = {k: round(float(np.mean([H[m][k] for m in M])), 3) for k in ["f1", "p", "r", "hitter"]}
S1.update(ci=ci([H[m]["f1"] for m in M]), rallies_found=[sum(H[m]["rm"] for m in M), sum(H[m]["rg"] for m in M)], gt_hits=sum(H[m]["gt"] for m in M),
          per_match_f1={m: round(H[m]["f1"], 3) for m in M}, params_per_fold={m: H[m]["params"] for m in M})
out = {"S1_hit_detection": S1}
S = {m: json.load(open(f"s3f_{m}.json", encoding="utf-8")) for m in M}
for cond in ["賽後", "即時"]:
    a = [S[m][cond]["acc"] for m in M]; f = [S[m][cond]["mf1"] for m in M]
    out["S3_" + cond] = {"acc": round(float(np.mean(a)), 3), "acc_ci": ci(a), "mf1": round(float(np.mean(f)), 3), "mf1_ci": ci(f),
                         "n": int(sum(S[m]["n"] for m in M)), "chosen_features": {m: S[m][cond]["features"] for m in M}}
json.dump(out, open("final_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: {kk: v[kk] for kk in v if kk not in ("params_per_fold", "chosen_features", "per_match_f1")} for k, v in out.items()}, ensure_ascii=False))
