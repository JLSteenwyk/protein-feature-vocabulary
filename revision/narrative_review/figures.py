"""Build the four manuscript figures from existing analysis records."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pypubfigs import friendly_pal, theme_simple

HERE = Path(__file__).resolve().parent
A = HERE.parent / "analyses"
OUT = HERE / "figures"
BLUE, ROSE, GOLD = friendly_pal("contrast_three")
GREY = friendly_pal("bright_seven")[3]
BLACK = friendly_pal("wong_eight")[-1]
TEAL = friendly_pal("ito_seven")[2]
MODELS = ("esm3", "esm2")
NAMES = ("ESM-3", "ESM-2")
COLORS = (BLUE, ROSE)
INPUTS = {}
OUTPUTS = {}
STATS = {}


def record(path):
    # Record paths in the replay tree, even when its large inputs are symlinks.
    path = Path(os.path.abspath(path))
    INPUTS[str(path.relative_to(HERE.parents[1]))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def data(stem):
    return json.loads(record(A / (stem + ".json")).read_text())


def setup():
    theme_simple()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.6, "axes.titlesize": 8.2,
                         "axes.labelsize": 7.2, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                         "axes.grid": False, "axes.labelpad": 2, "axes.titlepad": 4,
                         "xtick.major.size": 2.4, "ytick.major.size": 2.4,
                         "xtick.major.pad": 2.2, "ytick.major.pad": 2.2, "lines.linewidth": 1.1,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "legend.fontsize": 6.9,
                         "legend.handlelength": 1.6, "legend.handletextpad": .4,
                         "legend.frameon": False, "legend.borderaxespad": .1,
                         "legend.columnspacing": .9, "legend.labelspacing": .3,
                         "savefig.bbox": None, "text.color": BLACK, "axes.edgecolor": BLACK,
                         "axes.labelcolor": BLACK, "axes.titlecolor": BLACK})


def title(ax, s):
    letter, words = s.split(" ", 1)
    ax.set_title(r"$\mathbf{" + letter + "}$  " + words, loc="left", pad=5)


def save(fig, name):
    fig.canvas.draw()
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text() or not text.get_in_layout():
            continue
        bounds = text.get_window_extent()
        if bounds.width and bounds.height and not fig.bbox.contains(*bounds.get_points()[0]):
            if text in [a.title for a in fig.axes]:
                raise ValueError("title outside figure")
    destination = OUT / (name + ".pdf")
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    OUTPUTS[name] = {"sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                     "inches": fig.get_size_inches().tolist()}
    plt.close(fig)


def bar_labels(ax, labels, values, colors, fmt, ymax, ylabel):
    bars = ax.bar(range(len(values)), values, color=colors, width=.6)
    ax.bar_label(bars, labels=fmt, padding=1.5, fontsize=7)
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, ymax), ylabel=ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    return bars


def overview():
    rec, go, test = [data(x) for x in ("reconstruction_resampled", "go_audit", "combined_probe_controls")]
    for stem, key, src in [("reconstruction_verification", "source", "reconstruction_resampled"),
                           ("probe_figure_verification", "input", "combined_probe_controls")]:
        check = data(stem)
        assert check[key]["sha256"] == INPUTS["revision/analyses/" + src + ".json"]
    assert check["prediction_hashes_and_metrics_verified"]
    active, enriched = [], []
    for m in MODELS:
        g = go["models"][m]
        active.append(len(g["per_feature"]))
        enriched.append(sum(t["n_terms_all_background_bh"] > 0 for t in g["per_feature"]))
        assert g["n_active"] == active[-1] and g["n_enriched_revised"] == enriched[-1]
    assert active == [7459, 7533] and enriched == [6649, 2994]
    fig = plt.figure(figsize=(7, 2.88))
    ax = fig.add_axes([.009, .745, .98, .247])
    ax.set_axis_off()
    ax.text(0, .93, "A", weight="bold", fontsize=8.5, va="top")
    for y, m, block, c, width, n in zip([.70, .24], NAMES, ("post-block 33", "final hidden state"),
                                       COLORS, (12288, 10240), active):
        for pos, label in [(.165, f"{m}  /  {block}"),
                           (.48, f"TopK 64  /  {width:,} features"), (.825, f"{n:,} active across 12,491 proteins")]:
            ax.text(pos, y, label, color=c, size=7.4, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=.36", facecolor="white", edgecolor=c, linewidth=.75))
        for a, b in [(.298, .355), (.602, .659)]:
            ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="->", color=c, lw=.9))
    grid = fig.add_gridspec(1, 3, left=.062, right=.991, top=.609, bottom=.15,
                            width_ratios=[1.05, .91, 1.63], wspace=.43)
    b, c, d = [fig.add_subplot(grid[0, i]) for i in range(3)]
    title(b, "B Reconstruction")
    for j, model in enumerate(MODELS):
        v = rec["models"][model]
        for i, (key, ci) in enumerate([("mean_cosine", "cosine_cluster_range95"),
                                       ("global_centered_r2", "r2_cluster_range95")]):
            x = i + (j - .5) * .31
            b.bar(x, v[key], width=.28, color=COLORS[j])
            b.vlines(x, *v[ci], color=BLACK, lw=.8)
            b.hlines(v[ci], x-.07, x+.07, color=BLACK, lw=.7)
            b.text(x, v[ci][1]+.035, f"{v[key]:.2f}", fontsize=6.6, ha="center")
    b.set(xlim=(-.49, 1.49), ylim=(0, 1.16), xticks=[0, 1], xticklabels=["Cosine", r"Global $R^2$"],
          yticks=[0, .5, 1], ylabel="Score")
    b.legend(handles=[Line2D([], [], marker=marker, ls="", color=col, label=n, ms=5)
                      for n, col, marker in zip(NAMES, COLORS, "os")], ncol=2, loc="upper center",
             bbox_to_anchor=(.5, -.15), handlelength=.8)
    title(c, "C GO enrichment")
    bar_labels(c, NAMES, np.array(enriched)/active*100, COLORS,
               [f"{x:,}\nof {y:,}" for x, y in zip(enriched, active)], 116, "Enriched features (%)")
    c.set_yticks([0, 25, 50, 75, 100])
    title(d, "D Functional site detection")
    d.axhline(.5, color=BLACK, ls=":", lw=.75)
    for j, m in enumerate(MODELS):
        for i, key in enumerate(["auroc", "macro_within_protein_auroc"]):
            x = np.arange(3) + (j - .5)*.28 + (i - .5)*.115
            record_m = test["models"][m]
            v = record_m["intact"]
            assert v["n_residues"] == 150000 and v["n_proteins_with_both_classes"] == 586
            marker = "os"[j]
            kwargs = dict(color=COLORS[j], marker=marker, mec=COLORS[j], ms=4.1, ls="",
                          mfc=COLORS[j] if i == 0 else "white", mew=.9)
            d.plot(x[:2], [v[key], record_m["protein_mean_only"][key]], **kwargs)
            if i == 0:
                lo, hi = (v["ci95_auroc"][k] for k in ["low", "high"])
                d.vlines(x[0], lo, hi, color=BLACK, lw=.65)
                d.hlines([lo, hi], x[0]-.032, x[0]+.032, color=BLACK, lw=.65)
            d.plot(x[2] + np.arange(-1, 2)*.038,
                   [record_m[f"within_protein_shuffle_{seed}"][key] for seed in (2288, 2289, 2290)],
                   **dict(kwargs, ms=3))
    d.set(xlim=(-.44, 2.44), ylim=(.433, 1.01), ylabel="AUROC", yticks=[.5, .6, .7, .8, .9, 1],
          xticks=range(3), xticklabels=["Intact", "Protein\nmean", "Within-protein\nshuffle"])
    d.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color=BLACK, mfc=fc, label=l)
                      for fc, l in [(BLACK, "Pooled"), ("white", "Within protein")]],
             loc="lower left", bbox_to_anchor=(-.02, .18), handlelength=1)
    STATS["overview"] = {"active": active, "enriched": enriched}
    save(fig, "overview")


def matching():
    m, null = data("matching"), data("matching_stable_nulls")
    overlap = data("../exploratory/activation_overlap/results")["2288"]["best"]
    with np.load(record(A / "independent_matching_pairs.npz")) as z:
        r = z["best_r_esm3"]
    assert m["seed"] == 2288 and m["heldout"]["n_validation_clusters"] == 4623
    assert len(r) == 7459 and np.isclose(np.median(r), m["many_to_one"]["median_r"], atol=.0001)
    assert np.isclose((r > .3).mean(), m["many_to_one"]["fractions"]["0.3"])
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.55))
    fig.subplots_adjust(left=.08, right=.98, bottom=.138, top=.915, hspace=.86, wspace=.54)
    a, b, c, d, e, f = axs.flat
    title(a, "A Best matches")
    counts = a.hist(r, bins=np.linspace(-.05, 1.001, 41), color=BLUE, edgecolor="white", lw=.34)[0]
    assert counts.sum() == len(r)
    a.axvline(.3, color=BLACK, lw=.8, ls=":")
    a.axvline(np.median(r), color=ROSE, lw=1, ls="--")
    a.set(xlim=(-.05, 1.01), ylabel="Features", xlabel=r"Best Pearson $r$",
          xticks=[0, .3, .6, .9])
    a.text(.98, .955, "Median\n0.456", ha="right", va="top", fontsize=7, transform=a.transAxes)
    title(b, "B Match criteria")
    for key, color, fmt, lab in [("many_to_one", BLUE, "o-", "Best"),
                                  ("one_to_one", ROSE, "s--", "1:1"),
                                  ("mutual_nearest", TEAL, "^:", "Mutual")]:
        vals = m[key]["fractions"]
        b.plot([float(k) for k in vals], np.array(list(vals.values()))*100, fmt, color=color,
               ms=2.8, label=lab)
    b.set(xlabel=r"Threshold for $r$", ylabel="Features (%)", ylim=(-2, 103), xticks=[.1, .3, .5, .7, .9])
    b.legend(loc="upper right", fontsize=6.8)
    title(c, "C Search controls")
    for i, row in enumerate([null[part]["reselect"][way] for part in ("in_sample", "heldout")
                             for way in ("esm3_to_esm2", "esm2_to_esm3")]):
        y = 3-i
        perms = np.array(row["permuted_counts"])/row["sources"]*100
        u, v = perms.mean(), row["observed"]*100
        assert len(perms) == 199 and np.isclose(u/100, row["null_mean"])
        c.plot([u, v], [y, y], color=GREY, lw=.8)
        c.plot(u, y, "s", ms=3.4, mec=BLACK, mfc="white", label="Null" if not i else None)
        c.plot(v, y, "o", ms=3.5, color=BLUE, label="Observed" if not i else None)
        c.text(u, y+.17, f"{u:.2f}" if i < 2 else f"{u:.3f}", fontsize=6.5,
               ha="center" if i < 2 else "left")
        c.text(v, y+.17, f"{v:.2f}", ha="center", fontsize=6.5)
    c.set(yticks=range(4), yticklabels=["Test R", "Test F", "All R", "All F"], xlim=(-5, 93),
          ylim=(-.39, 4.6), xlabel=r"Best $r>0.3$ (%)")
    c.legend(loc="upper center", ncol=2, handlelength=.8, fontsize=6.6, borderpad=0)
    title(d, "D Held-out pairs")
    for key, color, style, lab in [("many_to_one", BLUE, "o-", "Best"), ("one_to_one", ROSE, "s--", "1:1")]:
        vals = m["heldout"][key]["fractions"]
        y = np.array(list(vals.values()))*100
        d.plot([float(k) for k in vals], y, style, color=color, ms=2.8, label=lab)
        d.annotate(f"{y[2]:.2f}%", (.3, y[2]), xytext=(12, 5) if key=="many_to_one" else (-12, -11),
                   textcoords="offset points", ha="center", fontsize=6.8)
    d.set(xlabel=r"Threshold for $r$", ylabel="Pairs above (%)", ylim=(-3, 78), xticks=[.1,.3,.5,.7,.9])
    d.legend(loc="upper right", borderpad=.05)
    title(e, "E Target reuse")
    thresholds = overlap["thresholds"]
    for cutoff in ("0.3", "0.5", "0.7"):
        trial = m["heldout"]["many_to_one"]
        assert trial["n_pairs"] == overlap["n_pairs"]
        assert round(trial["fractions"][cutoff]*trial["n_pairs"]) == thresholds[cutoff]["n_pass"]
    x = np.arange(3)
    for j, (key, col, label) in enumerate([("n_pass", BLUE, "ESM-3"), ("distinct_passing_targets", ROSE, "ESM-2")]):
        heights = [thresholds[t][key] for t in ("0.3","0.5","0.7")]
        bars = e.bar(x+(j-.5)*.39, heights, width=.37, color=col, label=label)
        e.bar_label(bars, labels=[str(t) for t in heights], fontsize=6.5, padding=1, rotation=90)
    e.set(xticks=x, xticklabels=["0.3", "0.5", "0.7"], xlabel=r"Threshold for $r$",
          ylim=(0, 5500), ylabel="Distinct features", yticks=[0, 2000, 4000])
    e.legend(loc="upper right", fontsize=6.6, borderpad=.1, handlelength=1)
    title(f, "F Active proteins")
    reps = overlap["cluster_representatives"]
    observed = reps["J"]["quartiles"][1]*100
    low, mu, high = np.array(reps["null_median_J_min_mean_max"])*100
    assert reps["n_proteins"] == 4623 and reps["J"]["n"] == 7241
    assert reps["permutations"] == 199 and overlap["J"]["n"] == 7246
    assert round(observed/mu,1) == 4.9
    f.plot(0, observed, "o", color=BLUE, ms=5)
    f.plot(1, mu, "s", color=BLACK, mfc="white", ms=4.5)
    f.vlines(1, low, high, color=BLACK)
    f.hlines([low, high], .94, 1.06, color=BLACK, lw=.75)
    for i, n in enumerate([observed, mu]):
        f.text(i, n+.5, f"{n:.2f}%", ha="center", fontsize=7.3)
    f.set(xticks=[0, 1], xticklabels=["Observed", "Shuffled"], xlim=(-.5, 1.5), ylim=(0, 7),
          ylabel="Median Jaccard (%)", yticks=[0,2,4,6])
    STATS["matching"] = {"median": float(np.median(r)), "tested": len(r), "fold": observed/mu}
    save(fig, "matching")


def modality():
    layers = data("../../results/scaled_1.5M/cka_modality_dropout")
    cross, go, balance = data("cross_modal_complete"), data("go_audit"), data("go_category_balance")
    atlas, head = data("attention_atlas_audit"), data("corrected_head_evaluation/verified_summary")
    assert head["raw_logits_verified"] and head["successful"] == 100 and not head["failures"]
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.47))
    fig.subplots_adjust(left=.075, right=.98, bottom=.136, top=.915, hspace=.85, wspace=.57)
    a, b, c, d, e, f = axs.flat
    title(a, "A Structure tokens")
    blocks = layers["layers"]
    values = [layers["cka_s_vs_sst"][str(i)] for i in blocks]
    assert layers["n_proteins"] == 991 and len(blocks) == 12 and blocks[np.argmax(values)] == 38
    a.plot(blocks, values, "o-", color=BLUE, ms=3)
    a.set(xticks=[0, 12, 24, 38, 47], xlabel="ESM-3 block", ylabel="CKA (S, S+St)",
          ylim=(0, 1.02), yticks=[0,.25,.5,.75,1])
    title(b, "B Feature response")
    cat = ["enhanced","suppressed","unclassified"]
    counts = [cross["category_counts"][k] for k in cat]
    assert cross["n_proteins"] == 11704 and cross["n_test_eligible"] == 7444
    assert counts == [1356, 237, 7351] and sum(counts) == cross["n_active"]
    names, cols = ["Enh.", "Sup.", "Uncl."], [ROSE, BLUE, GREY]
    bar_labels(b, names, counts, cols, [f"{n:,}" for n in counts], 9250, "Active features")
    b.set_yticks([0, 2500, 5000, 7500])
    title(c, "C GO enrichment")
    groups = go["models"]["esm3"]["categories"]
    keys = ["enhanced", "suppressed", "invariant"]
    med = [groups[k]["median_all_features"] for k in keys]
    ns = [groups[k]["n_features"] for k in keys]
    assert med == [26,91,15] and ns == [1348,237,5872]
    title(d, "D Study-size matched")
    matched = balance["outcome"]
    pair_medians = [matched["median_enhanced"], matched["median_unclassified"]]
    assert balance["n_pairs"] == 1348 and pair_medians == [26,27]
    for ax, labs, vv, colors, ymax in [(c, names, med, cols, 116),
                                      (d, ["Enhanced","Unclassified"], pair_medians, [ROSE,GREY], 40)]:
        for j, v in enumerate(vv):
            ax.vlines(j, 0, v, color=colors[j], lw=1.3)
            ax.scatter(j, v, color=colors[j], s=24, marker="osD"[j], edgecolor=BLACK, linewidth=.4)
            ax.text(j, v+.07*ymax, f"{v:g}", ha="center", size=7)
        ax.set(xticks=range(len(labs)), xticklabels=labs, xlim=(-.5,len(vv)-.5), ylim=(0,ymax),
               ylabel="Median GO terms")
    title(e, "E Attention response")
    responsive = np.zeros(48,int)
    for h in atlas["atlas_heads"]:
        responsive[h["block"]] += int(h["mean_query_marginal_jsd"] > .1)
    assert len(atlas["atlas_heads"])==1152 and responsive.sum()==28 and responsive[2:10].sum()==19
    e.axvspan(1.5, 9.5, color=GOLD, alpha=.22)
    e.bar(range(48), responsive, width=.98, color=BLUE)
    e.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    e.set(xlim=(-1,48), xticks=[0,9,24,36,47], xlabel="ESM-3 block", ylabel="Heads with JSD > 0.1")
    e.text(.98, .96, "19 of 28 in\nblocks 2 to 9", transform=e.transAxes, ha="right", va="top", size=7)
    title(f, "F Head ablation")
    for j, (key, label) in enumerate([("S", "S"), ("S_St", "S+St")]):
        for i, name in enumerate(["same_layer_L0H0", "target_L0H7"]):
            r = head["conditions"][key+"__"+name]["ss3_disagreement"]
            assert r["n_clusters"] == 97 and r["n_proteins"] == 100
            pos = i + (j-.5)*.27
            f.vlines(pos, *[value*100 for value in r["ci95"]],color=COLORS[j],lw=1.2)
            f.hlines(np.array(r["ci95"])*100, pos-.07, pos+.07, color=COLORS[j], lw=.9)
            f.plot(pos, r["mean"]*100, "os"[j], ms=4.3, color=COLORS[j], label=label if i==0 else None)
    f.set(xlim=(-.43,1.43), xticks=range(2), xticklabels=["L0H0","L0H7"], ylim=(-.9,14.6),
          yticks=[0,4,8,12],ylabel="SS3 disagreement (%)")
    f.legend(loc="upper left")
    STATS["modality"] = {"counts": counts, "GO_medians": med, "GO_matched": pair_medians,
                         "heads": responsive.tolist(), "evaluated_blocks": blocks}
    save(fig, "modality")


def perturbations():
    steering = data("steering_controls/verified_summary")
    assert steering["verified"] and steering["n_evaluation_clusters"] == 100
    assert steering["bootstrap_resamples"] == 1000
    curves = {}
    with record(A/"steering_controls/all_strength_results.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["record_type"] == "individual_direction":
                continue
            k = (row["record_type"], row["series"], row["metric"])
            curves.setdefault(k, []).append([float(row[t]) for t in
                ("strength", "mean", "conditional_95_low", "conditional_95_high")])
    fig = plt.figure(figsize=(7, 3.82))
    grid = fig.add_gridspec(2, 4, left=.077, right=.979, width_ratios=[1,1,1,.98], bottom=.138,
                            top=.917, wspace=.84, hspace=.83)
    top = grid[0,:].subgridspec(1, 3, wspace=.56)
    axes = [fig.add_subplot(top[i]) for i in range(3)] + [fig.add_subplot(grid[1,i]) for i in range(4)]
    styles = dict(target=(BLUE, "o-"), random=(ROSE, "s--"),
                  orthogonal=(TEAL, "^-."), decoder=(BLACK, "D:"))
    strengths = np.array([-50,-20,-10,-5,0,5,10,20,50])
    for i, (metric, lab, ylabel) in enumerate([
            ("target_activation_change", "A Target features", "Activation change"),
            ("sequence_kl_normal_to_perturbed", "B Output divergence", r"Mean KL ($\times$ 1,000)"),
            ("sequence_disagreement", "C Sequence prediction", "Disagreement (%)"),
            ("sequence_kl_normal_to_perturbed", "D Paired KL", r"Difference ($\times$ 1,000)"),
            ("sequence_disagreement", "E Paired calls", "Difference (pp)")]):
        ax = axes[i]
        title(ax, lab)
        paired = i > 2
        typ = "paired_target_minus_seed_mean" if paired else "within_protein_seed_mean"
        for kind, (color, ls) in styles.items():
            if paired and kind == "target":
                continue
            x, mean, low, high = np.array(sorted(curves[typ,kind,metric])).T
            assert np.array_equal(x, strengths) and mean[4] == 0 and (low<=high).all()
            if paired:
                for k, alpha in enumerate(x):
                    row = steering["paired_target_minus_control_mean"][kind][f"{alpha:g}"][metric]
                    assert np.isclose(row["mean"], mean[k])
                    assert np.allclose(row["conditional_95_percentile_interval"], [low[k],high[k]])
            scale = 1000 if "kl_" in metric else 100 if "disagreement" in metric else 1
            ax.fill_between(x, low*scale, high*scale, color=color, lw=0, alpha=.11)
            ax.plot(x, mean*scale, ls, ms=2.7, lw=.95, color=color, label=kind.title())
        ax.set(xticks=[-50,0,50], xlabel="Strength", ylabel=ylabel)
        ax.axhline(0, color=GREY, lw=.5, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].legend(loc="upper left", fontsize=6.7)
    f, g = axes[-2:]
    title(f, "F Prevalence")
    prev = steering["baseline_residue_prevalence"]
    assert list(prev) == ["target"]+[f"decoder_{i}" for i in range(2288,2293)]
    prev_percent = np.array(list(prev.values()))*100
    for i,v in enumerate(prev_percent):
        f.plot(0 if not i else 1+(i-3)*.085, v, "D" if i else "o", color=BLACK if i else BLUE, ms=3.1)
    f.set(yscale="log", xticks=[0,1], xlim=(-.43,1.45), xticklabels=["Target","Decoder"],
          ylim=(.015, 25), ylabel="Positive residues (%)")
    f.set_yticks([.03,.1,1,10],["0.03","0.1","1","10"])
    f.minorticks_off()
    title(g, "G Circuits")
    metrics = ["reconstruction_shift", "matched_removal", "residual_preserving_removal"]
    models = {m:data(f"circuit_controls/{m}/verified_summary") for m in MODELS}
    for i, (name, group) in enumerate([("esm3","16_33"), ("esm3","33_42"), ("esm2","16_24")]):
        ds = models[name]
        assert ds["verified"] and ds["n_discovery_clusters"]==50 and ds["n_evaluation_clusters"]==100
        row = ds["pairs"][group]
        assert ds["bootstrap_resamples"]==1000 and row["tested_edges"]==5000
        for k, metric in enumerate(metrics):
            point = row["readout_summary"][metric]
            y = point["mean_absolute_change"]
            lo, hi = point["conditional_95_percentile_interval"]
            pos = i + (k-1)*.22
            color = [BLACK, TEAL, ROSE][k]
            g.vlines(pos, lo, hi, color=color, lw=1)
            g.plot(pos, y, "os^"[k], mfc="white" if k==0 else color, mec=color, ms=3.2,
                   label=["Recon.", "Matched", "Residual"][k] if i==0 else None)
    g.set(xticks=[0,1,2], xticklabels=["3a","3b","2"], xlim=(-.55,2.47), ylim=(-.7,27),
          ylabel="Mean absolute shift", yticks=[0,5,10,15,20], xlabel="Block pair")
    g.legend(loc="upper left",fontsize=6.45, handlelength=.8, borderpad=.02,
             bbox_to_anchor=(.01,1.005), labelspacing=.15)
    STATS["perturbations"] = {"strengths": strengths.tolist(), "prevalence_percent": prev_percent.tolist()}
    save(fig, "perturbations")


if __name__ == "__main__":
    plots = {"overview": overview, "matching": matching, "modality": modality, "perturbations": perturbations}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=plots, help="Build just one figure from its own inputs.")
    selected = parser.parse_args().only
    OUT.mkdir(exist_ok=True)
    setup()
    for fn in ([plots[selected]] if selected else plots.values()):
        fn()
    manifest = "provenance.json" if selected is None else f"provenance-{selected}.json"
    (OUT/manifest).write_text(json.dumps(
        dict(python=sys.version.split()[0], matplotlib=mpl.__version__, numpy=np.__version__,
             generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), inputs=INPUTS,
             outputs=OUTPUTS, checks=STATS), indent=2, allow_nan=False)+"\n")
