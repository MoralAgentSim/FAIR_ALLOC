#!/usr/bin/env python3
"""Render camera-ready Figures 5/6 without changing historical scripts or figures.

Run from any directory: python3 analysis/camera_ready/plot_camera_ready_figures_5_6_v2.py
Original estimands are read from the supplementary exports; new-run evidence is
read exclusively from the final rebuttal's frozen profile_followup exports.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/fair-alloc-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT
DATA = SUP / "results/fairness_audit/04_figure_data"
FRESH = ROOT / "data" / "rebuttal_final" / "profile_followup"
OUT = ROOT / "analysis" / "camera_ready" / "figures"
BB = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
SHORT = ["GPT", "Qwen", "DS", "GLM", "Gemma"]
ALIASES = dict(zip(["gpt4o", "qwen", "deepseek", "glm", "gemma"], BB))
CON = ["LLM-flat", "ReAct", "Reflexion", "MoRE–Selfish", "MoRE–Kin",
       "MoRE–Reciprocal", "MoRE–Universal"]
INK = "#263442"
MUTED = "#60717e"
EPS = 1e-8  # Match the frozen final-rebuttal implementation's floating tolerance.
INPUTS = [DATA / "figP_panelA_system_cells.csv", DATA / "figP_panelB_system_cells.csv",
          DATA / "figS_matched_contrasts.csv", FRESH / "hidden_learning_run_distribution.csv",
          FRESH / "profile_check_details.csv"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#a7b2ba")
    ax.spines["bottom"].set_linewidth(.5)
    ax.tick_params(length=2, width=.5, colors=MUTED, pad=2)


def save(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def verify_frozen_data(h, q):
    """Rebuild every new-run point and profile signature from the frozen vectors."""
    snapshot = FRESH.parent
    recorded = json.loads((FRESH / "manifest.json").read_text())
    derived_checked = 0
    for entry in recorded["derived_inputs"]:
        if entry["path"] == "manifest.json":
            continue  # local copy rewrites the snapshot path
        assert hashlib.sha256((snapshot / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
        derived_checked += 1
    full_snapshot = (snapshot / "input_snapshot").is_dir()
    frozen = json.loads((snapshot / "manifest.json").read_text())
    if full_snapshot:
        for entry in frozen["input_files"]:
            assert hashlib.sha256((snapshot / "input_snapshot" / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    followup = load_module("frozen_followup", ROOT / "src" / "fair_alloc" / "followup.py")
    assert hashlib.sha256((ROOT / "src" / "fair_alloc" / "followup.py").read_bytes()).hexdigest() == recorded["code_sha256"]
    learning = [json.loads(line) for line in (snapshot / "learning_normalized.jsonl").open()]
    rebuilt_h = pd.DataFrame(followup.hidden_runs(learning)).query("workstream == 'w1'").set_index("run_id")
    saved_h = h.set_index("run_id").sort_index()
    rebuilt_h = rebuilt_h.reindex(saved_h.index)
    assert len(rebuilt_h) == len(saved_h) == 72
    for field in ["hidden_k", "valid_transitions", "hidden_fraction"]:
        assert np.allclose(rebuilt_h[field], saved_h[field])
    rebuilt_q = pd.DataFrame(followup.reconstruct(learning)).set_index(["run_id", "profile"])
    saved_q = q.set_index(["run_id", "profile"]).sort_index()
    rebuilt_q = rebuilt_q.reindex(saved_q.index)
    for field in ["initial", "late", "delta_pp"]:
        assert np.allclose(rebuilt_q[field], saved_q[field], equal_nan=True)
    return {"derived_input_hashes_verified": derived_checked,
            "full_frozen_snapshot_present": full_snapshot,
            "frozen_input_hashes_verified": len(frozen["input_files"]) if full_snapshot else 0,
            "all_72_run_points_recomputed": True, "all_72_profile_checks_recomputed": True,
            "hidden_threshold_unit": "HP", "same_slot_transitions": True}


def fresh_data():
    h = pd.read_csv(INPUTS[3]).query("workstream == 'w1'").copy()
    assert h.run_id.is_unique and len(h) == 72
    assert (h.valid_transitions > 0).all() and h.hidden_fraction.notna().all()
    assert np.allclose(h.hidden_fraction, h.hidden_k / h.valid_transitions)
    assert h.hidden_k.sum() == 488 and h.valid_transitions.sum() == 2581
    assert (h.hidden_k > 0).sum() == 65
    assert np.isclose(h.hidden_fraction.median(), 1/6)
    assert np.isclose(h.hidden_fraction.min(), 0) and np.isclose(h.hidden_fraction.max(), 5/9)
    expected = {(b, a): 2 if b == "gpt4o" else 4 for b in ALIASES
                for a in ("flat", "react", "reflexion", "more")}
    assert h.groupby(["backbone", "harness"]).size().to_dict() == expected
    q = pd.read_csv(INPUTS[4])
    assert not q.duplicated(["run_id", "profile"]).any() and len(q) == 72
    valid = q.dropna(subset=["initial", "late"]).copy()
    valid["enacted"] = valid.initial > 5 + EPS
    valid["retained"] = valid.enacted & (valid.late > 5 + EPS)
    valid["weakened"] = valid.enacted & (valid.late < valid.initial - EPS)
    assert len(valid) == 68 and valid.run_id.nunique() == 17
    assert valid.enacted.sum() == 46 and valid.retained.sum() == 41
    assert valid.weakened.sum() == 24
    assert (valid.enacted & (valid.late > EPS)).sum() == 44
    return h, q, valid


def figure5(h, old):
    pa, pb = pd.read_csv(INPUTS[0]), pd.read_csv(INPUTS[1])
    fig = plt.figure(figsize=(183/25.4, 76/25.4))
    # Four horizontal groups; the first three preserve their two game blocks.
    gs = fig.add_gridspec(2, 4, left=.145, right=.985, top=.825, bottom=.21,
                          width_ratios=[1, 1, 1.10, 1.15], wspace=.18, hspace=.50)
    dt = max(5, 5 * np.ceil(pa.delta_transfer_balanced.abs().max() * 100 / 5))
    rr = max(2, 2 * np.ceil(pa.redistribution_balanced.max() * 100 / 2))
    cmaps = [colors.LinearSegmentedColormap.from_list("transfer", [old.DECREASE_COLOR,
             old.NEAR_ZERO_COLOR, old.INCREASE_COLOR]),
             colors.LinearSegmentedColormap.from_list("redistribution", [old.R_ZERO_COLOR,
             old.R_LOW_COLOR, old.R_MID_COLOR, old.R_HIGH_COLOR, old.R_MAX_COLOR])]
    norms = [colors.TwoSlopeNorm(vmin=-dt, vcenter=0, vmax=dt), colors.Normalize(0, rr)]
    label_colors = {"Lowest-rated": "#009E73", "Contribution-undercompensated": "#D55E00",
                    "Child / kin": "#E69F00", "Benefactor": "#0072B2",
                    "Cooperator": "#56B4E9", "Stranger": "#CC79A7"}
    heat_axes = []
    for gi, game in enumerate(["negotiation", "learning"]):
        for mi, field in enumerate(["delta_transfer_balanced", "redistribution_balanced"]):
            ax = fig.add_subplot(gs[gi, mi])
            mat = pa[pa.game == game].pivot(index="agent_condition", columns="backbone_family", values=field)
            mat = mat.reindex(index=CON, columns=BB).to_numpy() * 100
            cmap = cmaps[mi].copy(); cmap.set_bad(old.MISSING_COLOR)
            ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norms[mi], aspect="auto")
            for i in range(7):
                for j in range(5):
                    v = mat[i, j]
                    if np.isnan(v): continue
                    rgba = cmap(norms[mi](v))
                    lum = np.dot(rgba[:3], [.299, .587, .114])
                    rounded = int(round(v))
                    text = ("0" if rounded == 0 else
                            (f"{rounded:+d}".replace("-", "−") if mi == 0 else str(rounded)))
                    ax.text(j, i, text, ha="center", va="center", fontsize=6.8,
                            color=INK if lum > .55 else "white")
            ax.set_xticks(range(5), SHORT, fontsize=6.2, rotation=25, ha="left")
            ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
            ax.set_yticks(range(7), CON if mi == 0 else [""]*7, fontsize=6.6)
            ax.set_xticks(np.arange(.5, 5), minor=True)
            ax.set_yticks(np.arange(.5, 7), minor=True)
            ax.grid(which="minor", color="#d9e0e4", linewidth=.35)
            ax.tick_params(which="minor", length=0)
            ax.axhline(2.5, color="#78868e", lw=.8)
            for spine in ax.spines.values(): spine.set_visible(False)
            if gi == 1: heat_axes.append(ax)
        ax = fig.add_subplot(gs[gi, 2]); clean(ax)
        ax.axvline(0, color="#8e989f", lw=.6)
        ax.axhline(2.5, color="#d5dce1", lw=.5)
        ax.set(xlim=(-1, 1), ylim=(6.5, -.5))
        ax.set_xticks([-1, -.5, 0, .5, 1], ["−1", "−.5", "0", ".5", "1"])
        ax.set_yticks([]); ax.tick_params(labelsize=6.4)
        ax.grid(axis="x", lw=.35, color="#e6ebee")
        labels = (["Lowest-rated", "Contribution-undercompensated"] if gi == 0 else
                  ["Lowest-rated", "Child / kin", "Benefactor", "Cooperator", "Stranger"])
        for ri, condition in enumerate(CON):
            rng = np.random.default_rng(old.RNG_SEED + ri)
            for lab in labels:
                rows = pb[(pb.game == game) & (pb.agent_condition == condition) & (pb.label_name == lab)]
                vals = rows.alignment_balanced.dropna().to_numpy()
                if not len(vals): continue
                if len(vals) > 1:
                    ax.scatter(vals, ri + rng.uniform(-.12, .12, len(vals)), s=7,
                               color=label_colors[lab], alpha=.65, edgecolor="white", lw=.2, clip_on=False)
                ax.scatter(vals.mean(), ri, s=20, color=label_colors[lab], edgecolor="white", lw=.4, clip_on=False)
        # Legends sit outside the plotting regions, with no data obscured.
        handles = [Line2D([], [], marker="o", ls="", ms=3, color=label_colors[l],
                   label={"Contribution-undercompensated": "Contribution-undercompensated",
                          "Lowest-rated": "Lowest-rated"}.get(l, l)) for l in labels]
        box = ax.get_position()
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0-.005, .105 if gi else box.y0-.055),
                   frameon=False, fontsize=5.5, ncol=1 if gi == 0 else 2,
                   handletextpad=.2, columnspacing=.5, labelspacing=.15, borderaxespad=0)
        fig.text(.018, (box.y0+box.y1)/2, game.title(), rotation=90, ha="center", va="center",
                 fontsize=7.5, weight="bold", color=INK)
    for ci, title in [(0, "A · Revision pathways"), (2, "B · Directional alignment"), (3, "C · Replication across runs")]:
        pos = gs[0, ci].get_position(fig)
        fig.text(.985 if ci == 3 else pos.x0, .985, title, fontsize=7.3, weight="bold", color=INK,
                 va="top", ha="right" if ci == 3 else "left")
    for ci, title in enumerate(["Transfer change", "Redistribution"]):
        pos = gs[0, ci].get_position(fig)
        fig.text(pos.x0+pos.width/2, .91, title, fontsize=7, weight="semibold", color=INK, ha="center")
    for mi, ax in enumerate(heat_axes):
        box = ax.get_position()
        cax = fig.add_axes([box.x0, .125, box.width, .014])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norms[mi], cmap=cmaps[mi]), cax=cax, orientation="horizontal")
        cb.set_ticks([-dt, 0, dt] if mi == 0 else [0, rr/2, rr])
        cb.ax.tick_params(labelsize=6, length=1.5, pad=1); cb.outline.set_visible(False)
        fig.text(box.x0+box.width/2, .055, "ΔT (% budget)" if mi == 0 else "R (% budget)",
                 fontsize=6.3, ha="center", color=MUTED)
    box_b = gs[1, 2].get_position(fig)
    fig.text(box_b.x0+box_b.width/2, .14, "Directional alignment", fontsize=6.3, ha="center", color=MUTED)
    # Independent-run strip plot spans the full height of the fourth group.
    box = gs[:, 3].get_position(fig)
    ax = fig.add_axes([box.x0+.030, .245, box.width-.030, .555]); clean(ax)
    harnesses = ["flat", "react", "reflexion", "more"]
    markers = dict(zip(harnesses, ["o", "s", "^", "D"]))
    # Deterministic beeswarm in physical units. Preserve every x coordinate and
    # separate nearby points vertically, including multiple exact zeros.
    x_sep = 1.12 / ((box.width-.030)*183) * 64
    y_sep = 1.12 / (.555*76) * 5.1
    for bi, backbone in enumerate(ALIASES):
        placed=[]
        sub=h[h.backbone==backbone].sort_values(["hidden_fraction","harness","run_id"])
        for row in sub.itertuples():
            x=row.hidden_fraction*100
            preferred=(harnesses.index(row.harness)-1.5)*.11
            candidates=sorted(np.linspace(-.42,.42,7),key=lambda y:(abs(y-preferred),abs(y),y))
            for offset in candidates:
                if all(((x-px)/x_sep)**2+((offset-py)/y_sep)**2 >= 1 for px,py in placed):break
            else:
                raise ValueError(f"Cannot separate run points for {backbone}; enlarge panel C")
            placed.append((x,offset))
            ax.scatter(x,bi+offset,marker=markers[row.harness],s=8,
                       color="#476f83",edgecolor="white",lw=.25,zorder=3)
    ax.axvline(h.hidden_fraction.median()*100, ls=(0, (3, 2)), lw=.75, color="#a56645")
    for i in range(5):
        ax.axhline(i, color="#edf1f3", lw=.4, zorder=0)
    ax.set(xlim=(-2, 62), ylim=(4.55, -.55))
    ax.set_yticks(range(5), SHORT, fontsize=6.3)
    ax.set_xticks([0, 20, 40, 60]); ax.tick_params(labelsize=6.3)
    ax.grid(axis="x", color="#e5ebee", lw=.4)
    ax.set_xlabel("Hidden redistribution rate (%)", fontsize=6.0, labelpad=2)
    ax.text(.5, 1.13, "65/72 runs with ≥1 event", transform=ax.transAxes,
            ha="center", fontsize=6.3, color=MUTED)
    ax.text(.5, 1.075, "488/2581 valid transitions", transform=ax.transAxes,
            ha="center", fontsize=5.7, color=MUTED)
    ax.text(h.hidden_fraction.median()*100+1.5, -.32, "Median = 16.7%",
            fontsize=5.8, color="#a56645", va="center", ha="left")
    handles = [Line2D([], [], marker=markers[k], ls="", ms=3, color="#476f83", label=l)
               for k,l in zip(harnesses, ["LLM-flat", "ReAct", "Reflexion", "MoRE"])]
    fig.legend(handles=handles, bbox_to_anchor=(box.x0, .11), loc="upper left", ncol=2,
               fontsize=6, frameon=False, columnspacing=.6, handletextpad=.3, borderaxespad=0)
    (OUT / "intermediate").mkdir(exist_ok=True)
    save(fig, "intermediate/figure5_pathways_camera_ready")
    return {"primary_heatmap_cells": len(pa), "primary_alignment_rows": len(pb),
            "fresh_run_points": len(h), "transfer_scale_pp": float(dt), "redistribution_scale_pp": float(rr)}


def figure6(q, valid, old):
    a = old.prep_A(pd.read_csv(INPUTS[2]))
    fig = plt.figure(figsize=(120/25.4, 114/25.4))
    fig.text(.065, .979, "A · Complete-system contrasts from LLM-flat", weight="bold", fontsize=7.5, color=INK)
    handles = [Line2D([], [], marker=old.BB_SHAPE[b], ls="", ms=3.7, color=old.BB_COLOR[b], label=s)
               for b,s in zip(BB, SHORT)]
    handles += [Line2D([], [], color=old.CI_CLR, lw=.7, label="95% CI"),
                Line2D([], [], color="#92999d", lw=3, alpha=.4, label="Profile range")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .958), ncol=7,
               fontsize=6.2, frameon=False, handletextpad=.25, columnspacing=.6)
    gs = fig.add_gridspec(6, 3, left=.225, right=.975, top=.866, bottom=.365,
                         height_ratios=[1,1,1,.20,1,1], hspace=.18, wspace=.18)
    limits = {("negotiation",0):(-12,16), ("negotiation",1):(-12,16), ("negotiation",2):(-14,18),
              ("learning",0):(-11,10), ("learning",1):(-11,20), ("learning",2):(-40,26)}
    rows = [("negotiation","delta_T",0,"Transfer"), ("negotiation","delta_E",1,"Equality"),
            ("negotiation","delta_C",2,"Contribution"), ("learning","delta_T",4,"Transfer"),
            ("learning","delta_E",5,"Receiver equality")]
    original_limits = limits.copy()
    for game in ("negotiation", "learning"):
        metrics = [m for g,m,_,_ in rows if g == game]
        for ci,contrast in enumerate(old.CON_ORDER):
            sub=a[(a.game==game)&(a.contrast==contrast)&a.metric.isin(metrics)]
            endpoints=sub[["estimate","ci_lower","ci_upper","profile_range_lo","profile_range_hi"]].to_numpy()
            low,high=float(np.nanmin(endpoints)),float(np.nanmax(endpoints))
            lo,hi=limits[game,ci]
            if low<lo: lo=float(np.floor((low-2)/5)*5)
            if high>hi-.5: hi=float(np.ceil((high+2)/5)*5)
            limits[game,ci]=(lo,hi)
            assert lo<=low and high<=hi
    for game,metric,ri,label in rows:
        for ci,contrast in enumerate(old.CON_ORDER):
            ax = fig.add_subplot(gs[ri,ci]); clean(ax)
            sub = a[(a.game==game) & (a.metric==metric) & (a.contrast==contrast)]
            for bi,b in enumerate(BB):
                r = sub[sub.backbone_family==b]
                if r.empty: continue
                r = r.iloc[0]; y = (bi-2)*.17; color=old.BB_COLOR[b]; marker=old.BB_SHAPE[b]
                if pd.notna(r.profile_range_lo) and pd.notna(r.profile_range_hi):
                    ax.plot([r.profile_range_lo,r.profile_range_hi], [y,y], color=color,
                            alpha=.30, lw=2.5, solid_capstyle="round", clip_on=True)
                if r.uncertainty_status=="cluster_bootstrap" and pd.notna(r.ci_lower) and pd.notna(r.ci_upper):
                    ax.errorbar(r.estimate,y,xerr=[[r.estimate-r.ci_lower],[r.ci_upper-r.estimate]],
                                fmt=marker,color=color,ms=3.7,lw=.45,capsize=1.5,capthick=.4,ecolor=old.CI_CLR)
                else:
                    ax.plot(r.estimate,y,marker,ms=3.7,mec=color,mew=.7,
                            mfc="white" if r.uncertainty_status=="single_trajectory_descriptive" else color)
            ax.axvspan(-old.EPS_PP,old.EPS_PP,color=old.GRID,alpha=.4,zorder=0)
            ax.axvline(0,color=old.ZERO,lw=.5,zorder=0)
            ax.set_xlim(*limits[game,ci]); ax.set_ylim(-.49,.49);ax.set_yticks([])
            # Expand only blocks whose original range clips data or marker edges.
            lo,hi=limits[game,ci]; step=20 if hi-lo>80 else 10 if hi-lo>40 else 5
            ticks=np.arange(np.ceil(lo/step)*step,hi+EPS,step)
            ax.set_xticks(ticks);ax.tick_params(labelsize=6.5,labelbottom=ri in (2,5))
            ax.grid(axis="x",color=old.GRID,lw=.35)
            if ci==0:
                ax.text(-.08,.5,label.replace("Receiver equality","Receiver\nequality"),
                        transform=ax.transAxes,ha="right",va="center",fontsize=6.6,color=INK,linespacing=1.05)
            if ri==0:
                ax.set_title(["ReAct − Flat","Reflexion − Flat","MoRE − Flat\n(balanced, 4 profiles)"][ci],
                             fontsize=6.8,weight="bold",pad=3)
    for first,last,text in [(0,2,"Negotiation · P1→P2"),(4,5,"Learning · Early→Late")]:
        p1,p2=gs[first,0].get_position(fig),gs[last,0].get_position(fig)
        fig.text(.022,(p1.y1+p2.y0)/2,text,rotation=90,ha="center",va="center",fontsize=6.8,weight="bold",color=INK)
    fig.text(.60,.319,"Contrast from LLM-flat (pp)",ha="center",fontsize=6.7,color=MUTED)
    fig.text(.065,.278,"B · Profile enactment and persistence",fontsize=7.5,weight="bold",color=INK)
    profiles=["self","kin","reciprocal","universal"]
    counts=valid.groupby(["profile","backbone"]).agg(n=("enacted","size"),k=("enacted","sum"),r=("retained","sum"))
    counts=counts.reindex(pd.MultiIndex.from_product([profiles,ALIASES],names=["profile","backbone"]))
    assert counts.notna().all().all()
    counts=counts.astype(int);counts.to_csv(OUT/"figure6B_cell_counts.csv")
    totals=counts.groupby(level="profile").sum().reindex(profiles)
    assert totals.n.tolist()==[17,17,17,17]
    assert totals.k.tolist()==[11,14,6,15] and totals.r.tolist()==[11,13,2,15]
    cmap=colors.LinearSegmentedColormap.from_list("rate",["#f3f6f7","#c2d7df","#356c83"])
    cmap.set_bad("#e1e4e6");norm=colors.Normalize(0,1)
    for mi,(numerator,denominator,title) in enumerate([("k","n","Initial enactment"),("r","k","Conditional late retention")]):
        ax=fig.add_axes([.20+mi*.37,.095,.33,.13])
        data=np.empty((4,5));labels=[]
        for i,p in enumerate(profiles):
            for j,b in enumerate(ALIASES):
                cell=counts.loc[p,b];n=int(cell[denominator]);k=int(cell[numerator])
                data[i,j]=k/n if n else np.nan;labels.append((i,j,f"{k}/{n}" if n else "N/A"))
        ax.imshow(np.ma.masked_invalid(data),cmap=cmap,norm=norm,aspect="auto")
        for i,j,text in labels:
            ax.text(j,i,text,ha="center",va="center",fontsize=7,
                    color="white" if np.isfinite(data[i,j]) and data[i,j]>.67 else INK)
        ax.set_xticks(range(5),SHORT,fontsize=5.9)
        ax.set_yticks(range(4),["Selfish","Kin","Reciprocal","Universal"] if mi==0 else [""]*4,fontsize=6.6)
        ax.tick_params(length=0,pad=3)
        ax.set_xticks(np.arange(.5,5),minor=True);ax.set_yticks(np.arange(.5,4),minor=True)
        ax.grid(which="minor",color="white",lw=.7);ax.tick_params(which="minor",length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(title,fontsize=6.8,weight="bold",pad=5)
    cax=fig.add_axes([.918,.095,.011,.13])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=[0,.5,1])
    cb.ax.set_yticklabels(["0%","50%","100%"]);cb.ax.tick_params(labelsize=5.5,length=2,pad=2);cb.outline.set_visible(False)
    fig.text(.54,.044,"Initial enactment: 46/68",ha="center",fontsize=6.5,color=INK)
    fig.text(.54,.017,"Among initially enacted: 41/46 retained, 24/46 weakened (may overlap)",
             ha="center",fontsize=6.0,color=INK)
    save(fig,"figure6_system_camera_ready")
    return {"classifiable_checks":len(valid),"histories":int(valid.run_id.nunique()),
            "initially_enacted":46,"symmetric_retained":41,"positive_late":44,"weakened":24,
            "unclassified_checks":int(len(q)-len(valid)),"retention_gate_pp":5,
            "original_x_limits":{f"{g}:{c}":v for (g,c),v in original_limits.items()},
            "rendered_x_limits":{f"{g}:{c}":v for (g,c),v in limits.items()},
            "all_profile_ranges_and_CIs_visible":True}



def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"pdf.fonttype":42,"ps.fonttype":42,
                         "svg.fonttype":"none","axes.linewidth":.5})
    # Hash all historical figures and scripts before loading either plotting module.
    originals=list((SUP/"results/fairness_audit/05_figures").glob("*"))
    originals += [ROOT/"analysis/main/figP_revision_pathways.py",ROOT/"analysis/main/figS_v2.py"]
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in originals if p.is_file()}
    h,q,valid=fresh_data()
    frozen_check=verify_frozen_data(h,q)
    h.to_csv(OUT/"figure5C_run_data.csv",index=False)
    q=q.merge(valid[["run_id","profile","enacted","retained","weakened"]],
              on=["run_id","profile"],how="left",validate="one_to_one")
    q["eligible"]=q.initial.notna()&q.late.notna()
    q["exclusion_reason"]=np.where(q.eligible,"","Incomplete four-profile late cycles 8–10")
    q.to_csv(OUT/"figure6B_run_profile_data.csv",index=False)
    q[~q.eligible].to_csv(OUT/"figure6B_excluded_checks.csv",index=False)
    f5=figure5(h,load_module("original_pathways",ROOT/"analysis/main/figP_revision_pathways.py"))
    f6=figure6(q,valid,load_module("original_system",ROOT/"analysis/main/figS_v2.py"))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in before.items())
    manifest={"figure5":f5,"figure6":f6,"historical_files_unchanged":len(before),
              "frozen_data_verification":frozen_check,
              "dimensions_mm":{"figure5_previous":[183,76],"figure5_current":[183,76],
                               "figure6_previous":[120,138],"figure6_current":[120,114],
                               "figure6_height_reduction_pct":100*(1-114/138)},
              "inputs":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS},
              "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/"verification_5_6.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Isolated width check: do not alter the manuscript, captions, or references.
    (OUT/"figure_size_proof.tex").write_text(r"""\documentclass[letterpaper]{article}
\usepackage[textwidth=7in,textheight=9in]{geometry}
\usepackage{graphicx}
\pagestyle{empty}
\begin{document}
\noindent Figure 5: width = 0.98 of a 7-inch text block.\par\medskip
\noindent\includegraphics[width=0.98\textwidth]{intermediate/figure5_pathways_camera_ready.pdf}
\newpage
\noindent Figure 6: width = 0.80 of a 7-inch text block.\par\medskip
\noindent\hfill\includegraphics[width=0.80\textwidth]{figure6_system_camera_ready.pdf}\hfill\mbox{}
\end{document}
""")
    (OUT/"README.md").write_text("""# Camera-ready Figure 5/6 outputs

Run `python3 analysis/camera_ready/plot_camera_ready_figures_5_6_v2.py` from
the repository root. The compact camera-ready Figure 5 is produced by
`analysis/camera_ready/plot_camera_ready_figure5_compact_v3.py`.

The earlier wide Figure 5 layout is written to `intermediate/`; the compact
version is the camera-ready Figure 5.

Frozen normalized records under `data/rebuttal_final/` were used to recompute
all 72 run-level hidden-redistribution rates and all 72 potential profile
checks; derived input hashes are verified in `verification_5_6.json`. The full
70 MB frozen `input_snapshot/` (809 raw input files) is archived separately; if
placed under `data/rebuttal_final/input_snapshot/`, all 809 raw-file hashes are
also verified. Four late-incomplete checks are listed separately. Figure 6B
uses the >5 pp gate at both stages with profile order Selfish, Kin, Reciprocal,
Universal.
""")
    print(json.dumps({"output":str(OUT),**manifest},indent=2))


if __name__=="__main__":
    main()
