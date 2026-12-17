#!/usr/bin/env python3
"""Compact Figure 5 only; preserve v1/v2 outputs, Figure 6, and all captions."""
from pathlib import Path
import hashlib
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

import plot_camera_ready_figures_5_6_v2 as base

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "camera_ready" / "figures"
W, H = 183, 60


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x/W, y/H, w/W, h/H])


def label_mm(fig, x, y, text, **kwargs):
    return fig.text(x/W, y/H, text, **kwargs)


def assert_legend_clear(fig, ax, legend):
    """Check actual rendered marker centers/radii against each inset legend."""
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    for collection in ax.collections:
        points = ax.transData.transform(collection.get_offsets())
        radius = np.sqrt(np.max(collection.get_sizes())) / 2 * fig.dpi / 72
        padded = box.padded(radius)
        assert not any(padded.contains(x, y) for x, y in points), "Inset legend would cover a data marker"


def draw(h, old):
    pa, pb = pd.read_csv(base.INPUTS[0]), pd.read_csv(base.INPUTS[1])
    fig = plt.figure(figsize=(W/25.4, H/25.4))
    xs, widths = [22, 60, 100, 146], [35, 35, 37, 34]
    # Equal plot heights and exact shared row centers for heatmaps and alignment.
    blocks = [("negotiation", 29.7, 19.1), ("learning", 6.0, 19.0)]
    dt=max(5,5*np.ceil(pa.delta_transfer_balanced.abs().max()*100/5))
    rr=max(2,2*np.ceil(pa.redistribution_balanced.max()*100/2))
    cmaps=[colors.LinearSegmentedColormap.from_list("transfer",[old.DECREASE_COLOR,old.NEAR_ZERO_COLOR,old.INCREASE_COLOR]),
           colors.LinearSegmentedColormap.from_list("redistribution",[old.R_ZERO_COLOR,old.R_LOW_COLOR,old.R_MID_COLOR,old.R_HIGH_COLOR,old.R_MAX_COLOR])]
    norms=[colors.TwoSlopeNorm(vmin=-dt,vcenter=0,vmax=dt),colors.Normalize(0,rr)]
    lc={"Lowest-rated":"#009E73","Contribution-undercompensated":"#D55E00","Child / kin":"#E69F00",
        "Benefactor":"#0072B2","Cooperator":"#56B4E9","Stranger":"#CC79A7"}
    row_labels=["LLM-flat","ReAct","Reflexion","MoRE–Selfish","MoRE–Kin","MoRE-Recip.","MoRE-Univ."]
    legends=[]; heat_axes=[]
    for gi,(game,y,hh) in enumerate(blocks):
        for mi,field in enumerate(["delta_transfer_balanced","redistribution_balanced"]):
            ax=axes_mm(fig,xs[mi],y,widths[mi],hh);heat_axes.append(ax)
            mat=pa[pa.game==game].pivot(index="agent_condition",columns="backbone_family",values=field)
            mat=mat.reindex(index=base.CON,columns=base.BB).to_numpy()*100
            cmap=cmaps[mi].copy();cmap.set_bad(old.MISSING_COLOR)
            ax.imshow(np.ma.masked_invalid(mat),cmap=cmap,norm=norms[mi],aspect="auto")
            for i in range(7):
                for j in range(5):
                    v=mat[i,j]
                    if np.isnan(v):continue
                    n=int(round(v));text="0" if not n else (f"{n:+d}".replace("-","−") if mi==0 else str(n))
                    lum=np.dot(cmap(norms[mi](v))[:3],[.299,.587,.114])
                    ax.text(j,i,text,ha="center",va="center",fontsize=6.8,color=base.INK if lum>.55 else "white")
            ax.set_xticks(range(5),base.SHORT,fontsize=6.0)
            ax.xaxis.tick_top();ax.tick_params(length=0,pad=1.2)
            ax.set_yticks(range(7),row_labels if mi==0 else [""]*7,fontsize=6.6)
            ax.set_xticks(np.arange(.5,5),minor=True);ax.set_yticks(np.arange(.5,7),minor=True)
            ax.grid(which="minor",color="#d9e0e4",lw=.35);ax.tick_params(which="minor",length=0)
            ax.axhline(2.5,color="#78868e",lw=.8)
            for spine in ax.spines.values():spine.set_visible(False)
        label_mm(fig,2.2,y+hh/2,game.title(),rotation=90,ha="center",va="center",fontsize=7.5,weight="bold",color=base.INK)
        ax=axes_mm(fig,xs[2],y,widths[2],hh);base.clean(ax)
        ax.set(xlim=(-1,1),ylim=(6.5,-.5));ax.set_yticks([])
        ax.set_xticks([-1,-.5,0,.5,1],["−1","−.5","0",".5","1"])
        ax.tick_params(labelsize=6.4,pad=.6)
        ax.axvline(0,color="#8e989f",lw=.6);ax.axhline(2.5,color="#d5dce1",lw=.5)
        ax.grid(axis="x",lw=.35,color="#e6ebee")
        labs=(["Lowest-rated","Contribution-undercompensated"] if not gi else
              ["Lowest-rated","Child / kin","Benefactor","Cooperator","Stranger"])
        for ri,condition in enumerate(base.CON):
            rng=np.random.default_rng(old.RNG_SEED+ri)
            for lab in labs:
                vals=pb[(pb.game==game)&(pb.agent_condition==condition)&(pb.label_name==lab)].alignment_balanced.dropna().to_numpy()
                if not len(vals):continue
                if len(vals)>1:
                    ax.scatter(vals,ri+rng.uniform(-.12,.12,len(vals)),s=7,color=lc[lab],alpha=.65,
                               edgecolor="white",lw=.2,clip_on=False)
                ax.scatter(vals.mean(),ri,s=20,color=lc[lab],edgecolor="white",lw=.4,clip_on=False)
        handles=[Line2D([],[],marker="o",ls="",ms=3,color=lc[l],
                 label="Contribution-\nundercomp." if l=="Contribution-undercompensated" else l) for l in labs]
        # Negotiation: empty negative-x region in the last two condition rows.
        # Learning: negative-x region above the dense MoRE points, extending
        # slightly into the middle gap, as requested.
        legend=ax.legend(handles=handles,loc="lower left" if not gi else "upper left",
                         bbox_to_anchor=(.005,.005) if not gi else (.005,1.075),
                         fontsize=5.2,frameon=True,facecolor="white",framealpha=.92,
                         edgecolor="#e1e7eb",borderpad=.2,borderaxespad=0,
                         handletextpad=.25,handlelength=.75,labelspacing=.15)
        legends.append((ax,legend))
    label_mm(fig,22,57,"A · Revision pathways",fontsize=7.3,weight="bold",color=base.INK)
    label_mm(fig,100,57,"B · Directional alignment",fontsize=7.3,weight="bold",color=base.INK)
    label_mm(fig,180,57,"C · Replication across runs",fontsize=7.3,weight="bold",color=base.INK,ha="right")
    for mi,title in enumerate(["Transfer change","Redistribution"]):
        label_mm(fig,xs[mi]+widths[mi]/2,53.1,title,fontsize=7,weight="semibold",color=base.INK,ha="center")
        cax=axes_mm(fig,xs[mi],2.8,widths[mi],.7)
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=norms[mi],cmap=cmaps[mi]),cax=cax,orientation="horizontal")
        cb.set_ticks([-dt,0,dt] if mi==0 else [0,rr/2,rr]);cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6,length=1.2,pad=.6)
        label_mm(fig,xs[mi]+widths[mi]/2,3.7,"ΔT (% budget)" if mi==0 else "R (% budget)",
                 fontsize=6.2,color=base.MUTED,ha="center")
    label_mm(fig,118.5,.25,"Directional alignment",fontsize=6.2,color=base.MUTED,ha="center")
    ax=axes_mm(fig,xs[3],6.1,widths[3],44.4);base.clean(ax)
    ax.set(xlim=(-2,62),ylim=(4.55,-.55));ax.set_yticks(range(5),base.SHORT,fontsize=6.3)
    ax.set_xticks([0,20,40,60]);ax.tick_params(labelsize=6.3,pad=1)
    ax.set_xlabel("Hidden redistribution rate (%)",fontsize=6,labelpad=1.5)
    ax.grid(axis="x",color="#e5ebee",lw=.4)
    harnesses=["flat","react","reflexion","more"];markers=dict(zip(harnesses,["o","s","^","D"]))
    x_sep=1.12/widths[3]*64;y_sep=1.12/44.4*5.1;plotted=[]
    for bi,bb in enumerate(base.ALIASES):
        ax.axhline(bi,color="#edf1f3",lw=.4,zorder=0);placed=[]
        for row in h[h.backbone==bb].sort_values(["hidden_fraction","harness","run_id"]).itertuples():
            x=row.hidden_fraction*100;pref=(harnesses.index(row.harness)-1.5)*.11
            for off in sorted(np.linspace(-.42,.42,7),key=lambda v:(abs(v-pref),abs(v),v)):
                if all(((x-px)/x_sep)**2+((off-py)/y_sep)**2>=1 for px,py in placed):break
            else:raise ValueError(f"Run-point collision: {bb}")
            placed.append((x,off));plotted.append({"run_id":row.run_id,"rate_pct":x,"backbone_row":bi,"y":bi+off})
            ax.scatter(x,bi+off,marker=markers[row.harness],s=8,color="#476f83",edgecolor="white",lw=.25,zorder=3)
    median=h.hidden_fraction.median()*100
    ax.axvline(median,ls=(0,(3,2)),lw=.75,color="#a56645")
    ax.text(median+1.5,-.32,"Median = 16.7%",fontsize=5.8,color="#a56645",ha="left",va="center")
    label_mm(fig,163,54,"65/72 runs with ≥1 event",fontsize=6.3,color=base.MUTED,ha="center")
    label_mm(fig,163,51.7,"488/2581 valid transitions",fontsize=5.7,color=base.MUTED,ha="center")
    handles=[Line2D([],[],marker=markers[k],ls="",ms=3,color="#476f83",label=l)
             for k,l in zip(harnesses,["LLM-flat","ReAct","Reflexion","MoRE"])]
    legend=ax.legend(handles=handles,loc="upper right",bbox_to_anchor=(.985,.77),ncol=2,
                     fontsize=5.5,frameon=True,facecolor="white",framealpha=.92,edgecolor="#e1e7eb",
                     handlelength=.7,handletextpad=.25,columnspacing=.6,labelspacing=.2,borderpad=.3,borderaxespad=0)
    legends.append((ax,legend))
    for axis,legend in legends:assert_legend_clear(fig,axis,legend)
    renderer=fig.canvas.get_renderer()
    for axis in heat_axes:
        boxes=[t.get_window_extent(renderer) for t in axis.get_xticklabels()]
        assert all(a.x1<b.x0 for a,b in zip(boxes,boxes[1:])),"Horizontal backbone labels overlap"
    assert len(plotted)==72 and all(abs(r["y"]-r["backbone_row"])<=.42+1e-8 for r in plotted)
    pd.DataFrame(plotted).to_csv(OUT/"figure5C_plotted_coordinates.csv",index=False)
    base.OUT=OUT;base.save(fig,"figure5_pathways_compact_v3")
    return {"size_mm":[W,H],"previous_size_mm":[183,76],"height_reduction_pct":100*(1-H/76),
            "heatmap_cell_width_mm":7,"previous_heatmap_cell_width_mm":6.38,
            "inset_legends_cover_no_data_markers":True,"horizontal_backbone_labels_do_not_overlap":True,
            "fresh_run_points":len(plotted),"transfer_scale_pp":float(dt),"redistribution_scale_pp":float(rr)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous=[]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in previous if p.is_file()}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
    h,q,_=base.fresh_data();frozen=base.verify_frozen_data(h,q)
    result=draw(h,base.load_module("primary_pathways",ROOT/"analysis/main/figP_revision_pathways.py"))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in hashes.items())
    h.to_csv(OUT/"figure5C_run_data.csv",index=False)
    manifest={**result,"frozen_data_verification":frozen,"previous_files_unchanged":len(hashes),
              "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "dependency_sha256":hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()}
    (OUT/"verification_fig5_v3.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
