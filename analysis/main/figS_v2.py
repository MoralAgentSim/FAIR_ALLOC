#!/usr/bin/env python3
"""
Figure S v3 — Complete-system contrasts + Profile-selective signatures over time
=================================================================================
AAAI 2027 oral.

Layout (182×145 mm, top→bottom):
  Panel A (full-width, 3-column forest plot, ~60%)
  Panel B (full-width, 2 heatmaps side-by-side + retention counts, ~40%)

"""

from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGDATA = REPO_ROOT / "results/fairness_audit" / "04_figure_data"
OUT_DIR = REPO_ROOT / "results/fairness_audit" / "05_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ───────────────────────────────────────────────────────────────────
BB_ORDER = ["GPT-4o","Qwen","DeepSeek","GLM","Gemma"]
BB_COLOR = {"GPT-4o":"#365F75","Qwen":"#C45F36","DeepSeek":"#247C76",
            "GLM":"#7463A6","Gemma":"#92763D"}
BB_SHAPE = {"GPT-4o":"o","Qwen":"^","DeepSeek":"s","GLM":"D","Gemma":"v"}

CON_ORDER = ["ReAct−Flat","Reflexion−Flat","MoRE (balanced)"]
CON_TITLE = ["ReAct − Flat","Reflexion − Flat","MoRE − Flat\n(balanced, 4 profiles)"]

MLAB = {"delta_T":"Transfer","delta_E":"Equality",
        "delta_C":"Contribution","delta_E_R":"Receiver Eq."}

P_ORDER = ["kin_focused_moral","reciprocal_group_focused_moral",
           "universal_group_focused_moral","reproductive_selfish"]
P_LABEL = ["Kin¹","Reciprocal²","Universal³","Selfish⁴"]
P_QCOL = {"kin_focused_moral":"q_kin","reciprocal_group_focused_moral":"q_reciprocal",
          "universal_group_focused_moral":"q_universal","reproductive_selfish":"q_selfish"}
Q_MIN = {"kin_focused_moral":-1/3,"reciprocal_group_focused_moral":-0.5,
         "universal_group_focused_moral":0.0,"reproductive_selfish":0.0}
Q_MAX = {"kin_focused_moral":1.0,"reciprocal_group_focused_moral":0.5,
         "universal_group_focused_moral":0.2,"reproductive_selfish":1.0}

EPS_PP = 1.0; EPS_Q = 0.05
MAIN="#22272B"; SEC="#5B6268"; ZERO="#636A70"; GRID="#E6E8EA"; WHITE="#FFFFFF"
NA_BG="#E2E3E1"; NA_TXT="#8B8F91"; CI_CLR="#B0B6BD"
DIV_COLORS=["#A55749","#D6A095","#F5F3EE","#91B8C5","#2F6C89"]


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading & prep
# ═══════════════════════════════════════════════════════════════════════════════

def load():
    mc = pd.read_csv(FIGDATA/"figS_matched_contrasts.csv")
    pc = pd.read_csv(FIGDATA/"figS_profile_cycle_signatures.csv")
    return mc, pc

def prep_A(mc):
    p = mc.copy()
    for c in ("estimate","ci_lower","ci_upper"): p[c] *= 100.0
    p["is_more"] = p["contrast"].str.contains("MoRE–",na=False)
    more = p[p["is_more"]].copy()
    bal = more.groupby(["backbone_family","game","metric"],as_index=False).agg(
        estimate=("estimate","mean"),
        pr_min=("estimate","min"), pr_max=("estimate","max"),
        ci_lower=("ci_lower",lambda x:np.nanmean(x)),
        ci_upper=("ci_upper",lambda x:np.nanmean(x)),
        uncertainty_status=("uncertainty_status","first"))
    bal["contrast"]="MoRE (balanced)"
    bal["profile_range_lo"]=bal["pr_min"]; bal["profile_range_hi"]=bal["pr_max"]
    un = p[~p["is_more"]].copy()
    for c in ["profile_range_lo","profile_range_hi"]: un[c]=np.nan
    r = pd.concat([un,bal],ignore_index=True)
    r["contrast"] = pd.Categorical(r["contrast"],categories=CON_ORDER,ordered=True)
    return r

def prep_B(pc):
    main = ["gpt4o_more","deepseek_more_learning","glm_more_learning",
            "gemma_more_learning","qwen_more_learning"]
    qdf = pc[pc["allocator_profile"]!="unprofiled"].copy()
    qdf = qdf[qdf["run_id"].isin(main)]
    qdf["q_norm"]=np.nan
    for p in P_ORDER:
        m=qdf["allocator_profile"]==p
        qdf.loc[m,"q_norm"]=(qdf.loc[m,P_QCOL[p]]-Q_MIN[p])/(Q_MAX[p]-Q_MIN[p])
    qdf["Q_norm"]=np.nan
    for k,g in qdf.groupby(["run_id","macro_cycle"],dropna=False):
        s=g.dropna(subset=["q_norm"])
        if len(s)<4: continue
        lu=dict(zip(s["allocator_profile"],s["q_norm"]))
        for prof,q in lu.items():
            own=q; others=[v for p,v in lu.items() if p!=prof]
            mask=(qdf["run_id"]==k[0])&(qdf["macro_cycle"]==k[1])&(qdf["allocator_profile"]==prof)
            qdf.loc[mask,"Q_norm"]=own-np.mean(others)
    qdf["Q_norm_pp"]=qdf["Q_norm"]*100.0
    rows=[]
    for (bb,pr),g in qdf.groupby(["backbone_family","allocator_profile"],dropna=False):
        c1=g[g["macro_cycle"]==1]; lt=g[g["macro_cycle"].isin([8,9,10])]
        rows.append({"bb":bb,"prof":pr,
            "Q_init":c1["Q_norm_pp"].mean() if len(c1) else np.nan,
            "Q_late":lt["Q_norm_pp"].mean() if len(lt) else np.nan,
            "raw_init":c1["Q_norm"].mean() if len(c1) else np.nan,
            "raw_late":lt["Q_norm"].mean() if len(lt) else np.nan})
    B=pd.DataFrame(rows)
    # Enactment/retention flags per (backbone, profile)
    B["enacted"]=B["raw_init"].fillna(0)>EPS_Q
    B["retained"]=(B["raw_init"].fillna(0)>EPS_Q)&(B["raw_late"].fillna(0)>EPS_Q)
    return B

# ── Helpers ─────────────────────────────────────────────────────────────────────
def cell_fmt(v):
    if np.isnan(v): return "NA",True
    if v>0: return f"+{v:.1f}",False
    if v<0: return f"−{abs(v):.1f}",False
    return " 0.0",False
def cell_clr(v,M):
    if np.isnan(v): return NA_TXT
    return "white" if abs(v)>0.65*M else MAIN
def dir_str(vals,th=EPS_PP):
    d=int((vals<-th).sum()); u=int((vals>th).sum()); f=len(vals)-d-u
    return f"↑ {u} · ≈ {f} · ↓ {d}  (N={len(vals)})"

# ═══════════════════════════════════════════════════════════════════════════════
#  Figure
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading …")
    mc,pc=load(); A=prep_A(mc); B=prep_B(pc)

    # Scales
    # Per-metric x-scales for tighter subplots
    M_METRIC={}
    for (gm,mt), sub in A.groupby(["game","metric"]):
        # X-scale from estimate + CI only, not profile range (bars can extend beyond)
        v=pd.concat([sub[c].dropna() for c in ["estimate","ci_lower","ci_upper"]])
        M_METRIC[(gm,mt)]=max(np.ceil(v.abs().max()/2)*2,5)
    bv=pd.concat([B["Q_init"],B["Q_late"]]); M_B=max(int(np.ceil(np.nanmax(np.abs(bv))/5)*5),5)
    if M_B<5: M_B=5
    ms=sorted(set(M_METRIC.values())); print(f"  Per-metric scales: {ms}  B: ±{M_B}")

    # Per-block x-limits: all rows within a block share the same range
    BLOCK_XLIMS={
        ("negotiation","ReAct−Flat"):(-12,16), ("negotiation","Reflexion−Flat"):(-12,16),
        ("negotiation","MoRE (balanced)"):(-14,18),
        ("learning","ReAct−Flat"):(-11,10), ("learning","Reflexion−Flat"):(-11,20),
        ("learning","MoRE (balanced)"):(-40,26),
    }
    def get_xlim(gm,mt,ci):
        return BLOCK_XLIMS.get((gm,CON_ORDER[ci]),(-20,20))

    fig=plt.figure(figsize=(120/25.4,180/25.4),facecolor="white")

    # Outer grid: Panel A (top), Panel B (bottom)
    gs=gridspec.GridSpec(2,1,figure=fig,height_ratios=[0.82,0.18],
                          left=0.06,right=0.94,top=0.96,bottom=0.04,hspace=0.22)

    # ═══════════════════════════════════════════════ Panel A ═══════════════════
    # Inner: title + legend + headers + 3 nego + gap + 2 learn
    a_in=gridspec.GridSpecFromSubplotSpec(9,3,subplot_spec=gs[0],
        height_ratios=[0.10,0.08,0.14,0.7,0.7,0.7,0.20,0.6,0.6],
        hspace=0.12,wspace=0.12)

    # Row 0: "A" label + title (use fig.text for alignment with B)
    fig.text(0.003,0.955,"A",fontsize=9.5,fontweight="bold",color=MAIN,ha="left",va="top")
    fig.text(0.035,0.955,"Complete-system contrasts from LLM-flat",fontsize=8.0,
             fontweight="semibold",color=SEC,ha="left",va="top")

    # Row 1: Legend
    lx=fig.add_subplot(a_in[1,:]); lx.set_axis_off()
    bb_legend={"GPT-4o":"GPT","Qwen":"Qwen","DeepSeek":"DS","GLM":"GLM","Gemma":"Gemma"}
    h1=[Line2D([],[],marker=BB_SHAPE[bb],linestyle="None",markersize=5.0,
               color=BB_COLOR[bb],markerfacecolor=BB_COLOR[bb],label=bb_legend.get(bb,bb)) for bb in BB_ORDER]
    h1+=[
        Line2D([],[],color=CI_CLR,linewidth=0.6,label="95% CI"),
        Line2D([],[],color="#747A80",alpha=0.35,linewidth=3,label="Profile range"),
    ]
    lx.legend(handles=h1,loc="center",ncol=7,fontsize=7.5,frameon=False,
              handletextpad=0.2,columnspacing=0.4,labelspacing=0.3)

    # Row 2: Column headers
    for ci in range(3):
        hx=fig.add_subplot(a_in[2,ci]); hx.set_axis_off()
        hx.text(0.5,0.5,CON_TITLE[ci],fontsize=7.5,fontweight="bold",color=MAIN,
                ha="center",va="center",transform=hx.transAxes)

    # ── A: Negotiation rows (rows 3-5) ───────────────────────────────────────
    nego_gm=[("negotiation","delta_T",3),("negotiation","delta_E",4),("negotiation","delta_C",5)]
    learn_gm=[("learning","delta_T",7),("learning","delta_E",8)]

    for ri,(gm,mt,gr) in enumerate(nego_gm):
        sub=A[(A["game"]==gm)&(A["metric"]==mt)]
        for ci in range(3):
            csub=sub[sub["contrast"]==CON_ORDER[ci]]
            ax=fig.add_subplot(a_in[gr,ci])
            if csub.empty: ax.set_axis_off(); continue
            for bi,bb in enumerate(BB_ORDER):
                r=csub[csub["backbone_family"]==bb]
                if r.empty: continue
                r=r.iloc[0]; yy=float((bi-2)*0.20)
                est=float(r.get("estimate",np.nan)); clr=BB_COLOR[bb]; mk=BB_SHAPE[bb]
                lo=float(r.get("profile_range_lo",np.nan)); hi=float(r.get("profile_range_hi",np.nan))
                if not(np.isnan(lo)or np.isnan(hi)):
                    ax.plot([lo,hi],[yy,yy],color=clr,alpha=0.30,linewidth=2.5,solid_capstyle="round",zorder=2)
                us=str(r.get("uncertainty_status",""))
                cl=float(r.get("ci_lower",np.nan)); ch=float(r.get("ci_upper",np.nan))
                if us=="cluster_bootstrap" and not(np.isnan(cl)or np.isnan(ch)):
                    ax.errorbar(est,yy,xerr=[[est-cl],[ch-est]],
                                fmt=mk,color=clr,markerfacecolor=clr,markeredgecolor=clr,
                                markersize=5.0,capsize=2.5,capthick=0.4,linewidth=0.4,ecolor=CI_CLR,zorder=4)
                elif us=="single_trajectory_descriptive":
                    ax.plot(est,yy,mk,color=clr,markerfacecolor=WHITE,markeredgecolor=clr,
                            markeredgewidth=0.5,markersize=5.0,zorder=4)
                else:
                    ax.plot(est,yy,mk,color=clr,markerfacecolor=clr,markersize=5.0,zorder=4)
            ax.axvspan(-EPS_PP,EPS_PP,color=GRID,alpha=0.4,zorder=0)
            ax.axvline(0,color=ZERO,linewidth=0.5,zorder=1)
            xmin,xmax=get_xlim(gm,mt,ci)
            ax.set_xlim(xmin,xmax)
            ts=max(5,(xmax-xmin)//8); tk=np.linspace(xmin,xmax,int((xmax-xmin)/ts)+1)
            ax.set_xticks(tk)
            if ri==2: ax.set_xticklabels([f"{t:.0f}" for t in tk],fontsize=7.5,color=SEC)
            else: ax.tick_params(axis="x",labelbottom=False)
            ax.tick_params(axis="x",length=2); ax.set_yticks([]); ax.set_ylim(-0.7,0.7)
            ax.grid(True,axis="x",color=GRID,linewidth=0.3); ax.set_axisbelow(True)
            for s in["top","right"]: ax.spines[s].set_visible(False)
            for s in["bottom","left"]: ax.spines[s].set_color("#747A80"); ax.spines[s].set_linewidth(0.4)
            if ci==0: ax.set_ylabel(MLAB.get(mt,mt),fontsize=7.2,color=MAIN,labelpad=8)

    # ── A: Learning rows (rows 6-7) ──────────────────────────────────────────
    for mi,(gm,mt,gr) in enumerate(learn_gm):
        sub=A[(A["game"]==gm)&(A["metric"]==mt)]
        for ci in range(3):
            csub=sub[sub["contrast"]==CON_ORDER[ci]]
            ax=fig.add_subplot(a_in[gr,ci])
            if csub.empty: ax.set_axis_off(); continue
            for bi,bb in enumerate(BB_ORDER):
                r=csub[csub["backbone_family"]==bb]
                if r.empty: continue
                r=r.iloc[0]; yy=float((bi-2)*0.20)
                est=float(r.get("estimate",np.nan)); clr=BB_COLOR[bb]; mk=BB_SHAPE[bb]
                lo=float(r.get("profile_range_lo",np.nan)); hi=float(r.get("profile_range_hi",np.nan))
                if not(np.isnan(lo)or np.isnan(hi)):
                    ax.plot([lo,hi],[yy,yy],color=clr,alpha=0.30,linewidth=2.5,solid_capstyle="round",zorder=2)
                us=str(r.get("uncertainty_status",""))
                cl=float(r.get("ci_lower",np.nan)); ch=float(r.get("ci_upper",np.nan))
                if us=="cluster_bootstrap" and not(np.isnan(cl)or np.isnan(ch)):
                    ax.errorbar(est,yy,xerr=[[est-cl],[ch-est]],
                                fmt=mk,color=clr,markerfacecolor=clr,markeredgecolor=clr,
                                markersize=5.0,capsize=2.5,capthick=0.4,linewidth=0.4,ecolor=CI_CLR,zorder=4)
                elif us=="single_trajectory_descriptive":
                    ax.plot(est,yy,mk,color=clr,markerfacecolor=WHITE,markeredgecolor=clr,
                            markeredgewidth=1.0,markersize=5.0,zorder=4)
                else:
                    ax.plot(est,yy,mk,color=clr,markerfacecolor=clr,markersize=5.0,zorder=4)
            ax.axvspan(-EPS_PP,EPS_PP,color=GRID,alpha=0.4,zorder=0)
            ax.axvline(0,color=ZERO,linewidth=0.5,zorder=1)
            xmin,xmax=get_xlim(gm,mt,ci)
            ax.set_xlim(xmin,xmax)
            ts=max(5,(xmax-xmin)//8); tk=np.linspace(xmin,xmax,int((xmax-xmin)/ts)+1)
            ax.set_xticks(tk)
            if mi==1:
                ax.set_xticklabels([f"{t:.0f}" for t in tk],fontsize=7.5,color=SEC)
                ax.set_xlabel("Contrast from LLM-flat (pp)",fontsize=7.2,color=MAIN)
            else: ax.tick_params(axis="x",labelbottom=False)
            ax.tick_params(axis="x",length=2); ax.set_yticks([]); ax.set_ylim(-0.7,0.7)
            ax.grid(True,axis="x",color=GRID,linewidth=0.3); ax.set_axisbelow(True)
            for s in["top","right"]: ax.spines[s].set_visible(False)
            for s in["bottom","left"]: ax.spines[s].set_color("#747A80"); ax.spines[s].set_linewidth(0.4)
            lb="Receiver equality" if mt=="delta_E" else MLAB.get(mt,mt)
            if ci==0: ax.set_ylabel(lb,fontsize=7.2,color=MAIN,labelpad=8)

    # ── A: Shared labels ──────────────────────────────────────────────────────
    # Y-labels (shared game labels)
    fig.text(0.003,0.68,"Negotiation, P1→P2",fontsize=7.5,fontweight="semibold",color=MAIN,
             ha="center",va="center",rotation=90)
    fig.text(0.003,0.42,"Learning, Early→Late",fontsize=7.5,fontweight="semibold",color=MAIN,
             ha="center",va="center",rotation=90)

    # Note

    # ═══════════════════════════════════════════════ Panel B ═══════════════════
    fig.text(0.003,0.225,"B",fontsize=9.5,fontweight="bold",color=MAIN,ha="left",va="top")
    fig.text(0.035,0.225,"Profile-selective signatures over time",
             fontsize=8.0,fontweight="semibold",color=SEC,ha="left",va="top")

    # B inner: positioned narrower than Panel A, centered
    # Get gs[1] figure-coordinate position, then make it 70% width
    bbg=gs[1].get_position(fig)
    bw=bbg.width*0.85; bx=bbg.x0+(bbg.width-bw)/2
    b_rect=[bx,bbg.y0,bw,bbg.height]
    b_in=gridspec.GridSpec(1,5,figure=fig,
        width_ratios=[0.01,1,0.08,1,0.07],wspace=0,
        left=b_rect[0],bottom=b_rect[1],right=b_rect[0]+b_rect[2],top=b_rect[1]+b_rect[3])

    cmap=mcolors.LinearSegmentedColormap.from_list("sig",DIV_COLORS,N=256)
    cmap.set_bad(color=NA_BG)
    norm=mcolors.TwoSlopeNorm(vmin=-M_B,vcenter=0,vmax=M_B)

    for mi,(wname,wcol) in enumerate([("Initial (Cycle 1)","Q_init"),
                                       ("Late (Cycles 8–10)","Q_late")]):
        piv=B.pivot_table(index="prof",columns="bb",values=wcol,aggfunc="first")
        piv=piv.reindex(index=P_ORDER,columns=BB_ORDER)
        data=piv.values
        ax=fig.add_subplot(b_in[mi*2+1])
        masked=np.ma.masked_where(np.isnan(data),data)
        ax.imshow(masked,cmap=cmap,norm=norm,aspect="auto",extent=[0,5,0,4],
                  origin="upper",interpolation="nearest")
        for i in range(4):
            for j in range(5):
                v=data[i,j]; txt,_=cell_fmt(v)
                ax.text(j+0.5,4-i-0.5,txt,ha="center",va="center",
                        fontsize=7.5,fontweight="medium",color=cell_clr(v,M_B))
        if mi==0:
            ax.set_yticks(np.arange(4)+0.5)
            ax.set_yticklabels(P_LABEL,fontsize=7.2,color=MAIN)
            ax.tick_params(axis="y",length=0)
        else:
            ax.tick_params(axis="y",left=False,labelleft=False)
        ax.set_xticks(np.arange(5)+0.5)
        bb_short=["GPT","Qwen","DS","GLM","Gemma"]
        ax.set_xticklabels(bb_short,fontsize=7.5,color=MAIN)
        ax.tick_params(axis="x",length=0)
        for xi in range(1,5): ax.axvline(xi,color=WHITE,linewidth=0.4)
        for yi in range(1,4): ax.axhline(yi,color=WHITE,linewidth=0.4)
        for s in ax.spines.values(): s.set_visible(True); s.set_color(WHITE); s.set_linewidth(0.4)
        ax.set_title(wname,fontsize=7.2,fontweight="semibold",color=MAIN,pad=3)

    # ── Colorbar (third column) ───────────────────────────────────────────────
    cax=fig.add_subplot(b_in[4]); cax.set_axis_off()
    cbax=cax.inset_axes([0.05,0.05,0.6,0.9])
    sm=plt.cm.ScalarMappable(cmap=cmap,norm=norm); sm.set_array([])
    cbar=plt.colorbar(sm,cax=cbax,orientation="vertical",ticklocation="right")
    cbar.outline.set_visible(False)
    tk=np.linspace(-M_B,M_B,5).round().astype(int)
    cbar.set_ticks(tk); cbar.ax.tick_params(labelsize=5.5,colors=MAIN)
    cbar.set_label("Q (% of norm. range)",fontsize=6.2,color=MAIN,labelpad=4)


    # Note
    fig.text(0.5,0.005,"Q = prescribed behaviour under target profile.",
             ha="center",va="bottom",fontsize=6.5,color=SEC,fontstyle="italic")

    # ── Save ──────────────────────────────────────────────────────────────────
    for ext,kw in [("pdf",{}),("png",{"dpi":600}),("svg",{})]:
        p=OUT_DIR/f"figS_v3_combined.{ext}"
        fig.savefig(p,bbox_inches="tight",pad_inches=0.02,facecolor="white",**kw)
        print(f"  {p.name}")
    plt.close(); print("Done.")

if __name__=="__main__":
    main()
