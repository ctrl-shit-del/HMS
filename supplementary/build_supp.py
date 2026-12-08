"""Compact supplementary material (Tables S1-S9, about 3 pages) from the result CSVs.
Full-length versions of every table are the CSV files in results/tables of the repository.
usage: python build_supp_compact.py <final-stats tables dir> <prior tables dir> <dir with the other CSVs> <out dir>"""
import sys, os
import pandas as pd

FS, PR, AUX, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
L = []
def h(t): L.append(f"\n**{t}**\n")
def p(t): L.append(t + "\n")
def tab(d): L.append(d.to_markdown(index=False) + "\n")
def rd(folder, name): return pd.read_csv(os.path.join(folder, name))
def f(v, d=1): return "" if pd.isna(v) else f"{v:.{d}f}"
def pv(v): return "" if pd.isna(v) else ("≤0.001" if v < 0.001 else f"{v:.3f}" if v < 0.01 else f"{v:.2f}")
def cell(rel, ph): return f"{rel:+.1f} ({pv(ph)})"
MOD = {"mamba": "Mamba", "gru": "GRU", "cnn": "CNN", "transformer": "Transformer", "cbramod": "CBraMod"}
SET = {"50s1": "50 s", "50s2": "50 s stage 2", "200orig": "200 s original", "200banr": "200 s BA"}

L.append("# Supplementary Material\n\n**Where the Recording Ends: A Boundary Shortcut in the HMS EEG Benchmark Inflates Long-Context Gains and Leaderboard Scores** — "
         "H. Singhal and Sukriti. KL: mean Kullback–Leibler divergence between expert vote distribution and calibrated prediction (lower is better). "
         "Percentages are relative differences in KL (negative = first model better); p values in parentheses are Holm-adjusted from a patient-level cluster bootstrap. "
         "BA: boundary-agnostic training. Full tables with intervals, unadjusted p values and every seed: https://github.com/ctrl-shit-del/hms (results/tables; the file is named under each table).\n")

# S1
h("Table S1. All hidden-test submissions (private / public KL)")
cands = [os.path.join(AUX, n) for n in ("hms_hidden_test_scores.csv", "hidden_test_scores.csv")] + [os.path.join(AUX, "..", "hidden_test_scores.csv")]
d = pd.read_csv(next(c for c in cands if os.path.exists(c)))
d["model"] = d["model"].fillna("constant").map(lambda m: MOD.get(m, m))
d["context"] = d["context_s"].map(lambda v: "" if pd.isna(v) else f"{v:.0f} s")
d["seed"] = d["seed"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
d["prior shift"] = d["prior_shift"].fillna("")
d["training"] = d["training"].map({"ba_noreweight": "BA", "s1_original_shortcut": "original", "s1": "stage 1"}).fillna("prior of " + d["constant"].fillna(""))
d["prior shift"] = d["prior shift"].map({"none": "–", "noctx": "no-context", "ge10": "≥10 votes"})
d["KL"] = d.apply(lambda r: f"{r.private_kl:.3f} / {r.public_kl:.3f}", axis=1)
p("Late submissions of notebook c56ce56913 (Kaggle version in the first column; versions not listed were never submitted). Versions 36–49 resubmitted seed-42 models without prior correction and reproduced the earlier private scores exactly. File: `hidden_test_scores.csv`.")
d = d[["version", "model", "context", "training", "seed", "prior shift", "KL"]].rename(columns={"version": "ver."})
half = (len(d) + 1) // 2
a, b = d.iloc[:half].reset_index(drop=True), d.iloc[half:].reset_index(drop=True)
both = pd.concat([a, b.add_suffix(" ")], axis=1).fillna("")
tab(both)

# S2
h("Table S2. Causal models (a) and streaming on an NVIDIA T4 (b)")
c = rd(AUX, "v10_causal.csv")
c["comparison"] = c["comparison"].map({"gru_causal - gru": "causal GRU − GRU", "mamba_causal - gru_causal": "causal Mamba − causal GRU", "mamba_causal - mamba": "causal Mamba − Mamba"})
c["result"] = c.apply(lambda r: f"{r.kl_a:.3f} vs {r.kl_b:.3f}, {r.rel_pct:+.1f}% ({pv(r.p_holm)})", axis=1)
p("**(a)** 200 s, original recipe, seed 42; calibrated pooled out-of-fold KL. File: `v10_causal.csv`.")
tab(c.pivot(index="comparison", columns="subset", values="result")[["all EEGs", ">=10 votes"]].reset_index().rename(columns={">=10 votes": "≥10 votes"}))
s = rd(AUX, "streaming_benchmark.csv")
s["v"] = s.apply(lambda r: f"{r.ms_per_token:.1f} ms, {r.state_kb:,.0f} KB", axis=1)
p("**(b)** Latency per new token and inference-state memory at 4 tokens per second; a Transformer with a 15 min sliding window behaves like its 0.25 h column at every length. File: `streaming_benchmark.csv`.")
tab(s.pivot(index="model", columns="hours", values="v").fillna("").reset_index().rename(columns=lambda x: f"{x:g} h" if isinstance(x, float) else x))

# S3
h("Table S3. Architecture comparisons: relative KL difference, % (p_Holm)")
t = rd(FS, "T3_architecture_pairwise.csv")
t["cmp"] = t["comparison"].map(lambda x: " − ".join(MOD[m] for m in x.split(" - ")))
t["col"] = t["setting"].str.replace(" (>=10-vote fine-tune)", "", regex=False) + ", " + t["subset"].str.replace(">=", "≥")
t["v"] = t.apply(lambda r: cell(r.rel_pct, r.p_holm_setting), axis=1)
order = list(dict.fromkeys(t["col"]))
pt = t.pivot_table(index="cmp", columns="col", values="v", aggfunc="first", sort=False)[order].fillna("").reset_index().rename(columns={"cmp": "comparison"})
p("**(a)** Shared six-epoch recipe, per-recording KL averaged over the seeds both models share; Holm within a setting. File: `T3_architecture_pairwise.csv`.")
tab(pt)
lr = rd(AUX, "v10_transformer_lr.csv")
lr["col"] = lr["stage"] + ", " + lr["subset"].str.replace(">=", "≥")
lr["v"] = lr["transformer_kl"].map(lambda v: f"{v:.3f}")
p("**(b)** 50 s Transformer KL by peak learning rate (six epochs, seed 42; 10% warm-up below 10⁻³). File: `v10_transformer_lr.csv`.")
tab(lr.pivot_table(index="lr", columns="col", values="v", aggfunc="first", sort=False).reset_index().rename(columns={"lr": "learning rate"}))
lt = rd(AUX, "v12_long_training.csv")
lt["col"] = lt["stage"] + ", " + lt["subset"].str.replace(">=", "≥")
lt["v"] = lt.apply(lambda r: cell(r.rel_pct, r.p_holm), axis=1)
lt["comparison"] = lt["comparison"].str.replace("transformer", "Transformer").str.replace("mamba", "Mamba").str.replace(" - ", " − ")
p("**(c)** 15 vs 6 stage-1 epochs at 50 s (seed 42; stage 2 unchanged); Holm over all 24 tests. Calibrated KL at 15 epochs: Mamba 0.687 / 0.520 / 0.412, Transformer 0.717 / 0.561 / 0.418 (stage 1 all, stage 1 ≥10 votes, stage 2). Uncalibrated validation KL per epoch: `v12_epoch_curves.csv`. File: `v12_long_training.csv`.")
tab(lt.pivot_table(index="comparison", columns="col", values="v", aggfunc="first", sort=False).reset_index())

# S4
h("Table S4. Shortcut signatures per model and training seed")
t4 = rd(FS, "T4_shortcut_signatures.csv")
t4["test"] = t4["test"].str[0].map({"1": "no-context gain %", "2": "reflect %", "3": "truncated %"})
w = t4.pivot_table(index=["model", "seeds"], columns="test", values="rel_pct", aggfunc="first").reset_index()
t5 = rd(FS, "T5_matched_input_asymmetry.csv")
t5o = t5[t5["test"].str.startswith("original")].copy()
t5o["seeds"] = t5o["test"].str.replace("original 200 s, ", "", regex=False).str.replace("seed-averaged", "mean of 3 seeds", regex=False)
t5o["asymmetry, points [95% CI]"] = t5o.apply(lambda r: f"{r.asymmetry_pct:.1f} [{r.ci_lo_pct:.1f}, {r.ci_hi_pct:.1f}]", axis=1)
w = w.merge(t5o[["model", "seeds", "asymmetry, points [95% CI]"]], on=["model", "seeds"], how="left")
w["model"] = w["model"].map(MOD)
w["o1"] = w["model"].map({m: i for i, m in enumerate(MOD.values())}); w["o2"] = w["seeds"].map({"seed 42": 0, "seed 1042": 1, "seed 2042": 2, "mean of 3 seeds": 3})
w = w.sort_values(["o1", "o2"])
for col in ["no-context gain %", "reflect %", "truncated %"]:
    w[col] = w[col].map(lambda v: f"{v:+.1f}")
w = w[["model", "seeds", "no-context gain %", "reflect %", "truncated %", "asymmetry, points [95% CI]"]].fillna("")
p("**(a)** Original 200 s models: no-context gain (200 s vs 50 s on recordings without extra signal), reflect (mirror-filled vs standard input), truncated (central 50 s vs 50 s model, full-context recordings), and matched-input asymmetry; every p_Holm ≤ 0.032 (≤ 0.004 for the seed-mean rows in the main-text family). Files: `T4_shortcut_signatures.csv`, `T5_matched_input_asymmetry.csv`.")
tab(w)
ba = t5[~t5["test"].str.startswith("original")].copy()
ba["model"] = ba["model"].map(MOD)
ba["v"] = ba.apply(lambda r: f"{r.asymmetry_pct:+.1f} [{r.ci_lo_pct:.1f}, {r.ci_hi_pct:.1f}]", axis=1)
ba["seed"] = ba["test"].str.replace("BA ", "", regex=False)
p("**(b)** Residual matched-input asymmetry (points [95% CI]) after BA training, per seed. CBraMod with spliced instead of mirror fill (seed 42): +4.2 [−3.2, 11.2], KL 0.874 (`v13_cbramod_splice.csv`). Class-probability shifts: `T5b_truncation_shift_per_class.csv`.")
tab(ba.pivot_table(index="model", columns="seed", values="v", aggfunc="first", sort=False).fillna("").reset_index())

# S5
h("Table S5. Hyper-parameters")
hp = [
 ("Input", "18 bipolar channels; linear interpolation of missing samples; 0.5–40 Hz zero-phase Butterworth (4th order); clip ±500 µV; 200 → 100 Hz; ÷50"),
 ("Windows", "50 s or 200 s centred on the label (±1 s jitter in training); zeros + mask 0 outside the recording (original), mirror fill + mask 1 (BA)"),
 ("Tokens", "Conv1d stem (kernel 7), strided Conv1d (kernel = stride = 25): one 128-d token per 0.25 s"),
 ("Mixers", "4 layers, width 128. Mamba-2: state 64, head 32, expansion 2, chunk 64, conv 4, bidirectional. Transformer: 4 heads, FFN 512, pre-norm, sinusoidal positions, key-padding mask. GRU: bidirectional, hidden 128. CNN: 8 depthwise blocks, kernel 9, dilations 1–32. Causal Mamba and causal GRU: 8 forward-only layers"),
 ("Readout", "Means of valid tokens in the central 10 s and the whole window → Linear 256→128, GELU, dropout 0.1 → Linear 128→6"),
 ("Optimisation", "KL loss; AdamW (LR 10⁻³, weight decay 0.05); 5% warm-up, cosine decay; 6 epochs (15 in Table S3c); batch 64 via token-budget micro-batches; clip 1.0; fp16; one label row per recording per epoch; final-epoch weights, no early stopping"),
 ("Augmentation", "Left–right channel flip (p = 0.5); amplitude ×U(0.9, 1.1)"),
 ("Stage 2", "3 epochs on rows with ≥10 votes, LR 2 × 10⁻⁴, no warm-up"),
 ("BA training", "Mirror fill, mask 1; with p = 0.5 each side's real context cut at a random point between the recording edge and the central 50 s"),
 ("Window shift", "Centre shifted by U(−20, +20) s; outside samples zero- or mirror-filled; mask 1"),
 ("Calibration, statistics", "One temperature per model (grid 0.5–3.0), cross-fitted on the other folds; patient-level cluster bootstrap, 4,000 shared resamples (20,000 for Table S6); Holm within stated families"),
 ("CBraMod", "braindecode/cbramod-pretrained; 200 Hz input in 100 µV units; AdamW 10⁻⁴ (encoder), 10⁻³ (readout); 6 epochs"),
 ("Hardware", "One NVIDIA T4 (16 GB) per run on Kaggle; CPU for statistics"),
]
tab(pd.DataFrame(hp, columns=["Item", "Setting"]))

# S6
h("Table S6. Change in each class's KL contribution (×10⁻³; * p_Holm < 0.05 over 180 tests, 20,000 resamples)")
c6 = rd(PR, "T11b_per_class_differences.csv")
c6["v"] = c6.apply(lambda r: f"{1000 * r['diff']:+.1f}" + ("*" if r.p_holm < 0.05 else ""), axis=1)
c6["comparison"] = c6["comparison"].map(lambda x: " − ".join(SET[s] for s in x.split(" - ")))
c6["model"] = c6["model"].map(MOD)
cls = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]
w6 = c6.pivot_table(index=["comparison", "subset", "model"], columns="cls", values="v", aggfunc="first", sort=False)[cls].reset_index()
p("Seed-averaged, calibrated; negative = first setting better. File: `T11b_per_class_differences.csv`.")
tab(w6)

# S7
h("Table S7. Label-prior corrections on the proxy test set (mean KL)")
a7 = rd(PR, "T10a_proxy_kl.csv")
a7["row"] = a7["model"].map(MOD) + ", " + a7["setting"].map(SET)
p("Training recordings that resemble the hidden test (no extra context, ≥10 votes; n = 2,648), priors from the other folds, all seeds. ge10/all was used for the submissions and selected by the rule; em/dir and bcts+em were added after review as sensitivity analyses. File: `T10a_proxy_kl.csv`.")
w7 = a7.pivot_table(index="row", columns="method", values="kl_mean", aggfunc="first", sort=False)
w7 = w7.map(lambda v: f"{v:.3f}").reset_index().rename(columns={"row": "model, setting"})
tab(w7)
e = rd(PR, "T10d_em_estimated_priors.csv")
e["row"] = e["model"].map(MOD) + ", " + e["setting"].map(SET)
e7 = e.groupby(["row", "method"], sort=False)["Seizure"].mean().unstack("method").map(lambda v: f"{v:.4f}").reset_index().rename(columns={"row": "model, setting"})
p("EM diagnosis: estimated Seizure prior (mean over folds and seeds; true 0.042). File: `T10d_em_estimated_priors.csv`.")
tab(e7)

# S8
h("Table S8. Seizure alarms on recordings with real context: full window vs central 50 s (%)")
a8 = rd(PR, "T12_alarm_rates.csv")
a8 = a8[a8["subset"] == "with real context"].copy()
a8["model"] = a8["model"].map(MOD) + ", " + a8["setting"].map({"200orig": "original", "200banr": "BA"})
for k in ["alarm", "sens", "far"]:
    a8[k] = a8.apply(lambda r: f"{100 * r[k + '_full']:.1f} → {100 * r[k + '_central50']:.1f}", axis=1)
a8["change, points [95% CI]"] = a8.apply(lambda r: f"{100 * r.change:.1f} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]", axis=1)
p(f"Threshold τ on the calibrated Seizure probability; predictions averaged over seeds; n = {int(a8['n'].iloc[0]):,}. alarm: share flagged; sensitivity: Seizure-majority recordings flagged; false alarms: other recordings flagged (specificity = 100 − false alarms). File: `T12_alarm_rates.csv` (also full-context recordings).")
tab(a8[["tau", "model", "alarm", "sens", "far", "change, points [95% CI]"]].rename(columns={"tau": "τ", "sens": "sensitivity", "far": "false alarms"}))

# S9
h("Table S9. Expert votes per label row")
v = rd(PR, "T13_vote_counts.csv")
v = v[v["rows"] > 0]
p("Rows of train.csv (and recordings, by their middle row) for each vote count present; no rows have 8–9 votes. File: `T13_vote_counts.csv`.")
for part in (v.iloc[: (len(v) + 1) // 2], v.iloc[(len(v) + 1) // 2:]):
    tab(pd.DataFrame([["rows"] + part["rows"].astype(int).tolist(), ["recordings"] + part["eegs_middle_row"].fillna(0).astype(int).tolist()],
                     columns=["votes"] + part["n_votes"].astype(int).astype(str).tolist()))

open(os.path.join(OUT, "supplementary.md"), "w").write("\n".join(L))
print("written", os.path.join(OUT, "supplementary.md"))
