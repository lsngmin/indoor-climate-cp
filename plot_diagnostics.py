"""Mechanism figures. Read only aggregate CSV files produced by stage 10."""
from make_figures import plt, np, pd, INK, TEAL, ORANGE, BLUE, MUTED, export, LABELS
from plot_intervals import METHODS, COLORS
from diagnose_intervals import OUT


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def groups(ax, a, labels):
    for i, (method,color) in enumerate(zip(METHODS,COLORS)):
        bars = ax.bar(np.arange(len(labels))+.26*(i-1), a[method], width=.245,
                      label=method,color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3,fontsize=10)
    ax.set_xticks(range(len(labels)),labels)
    ax.grid(axis="y")


def changes():
    fig,ax=plt.subplots(figsize=(10.8,3.8))
    d=read("direction").pivot(index="change",columns="method",values="picp_pct")
    groups(ax,d.loc[["fall","other","rise"]],["Fall of 5 pp or more\n27 times",
           "Change under 5 pp\n1,012 times","Rise of 5 pp or more\n21 times"])
    ax.set(ylim=(0,110),ylabel="Coverage (%)",xlabel="Change in observed humidity over 30 minutes")
    ax.axhline(90,ls="--",lw=1,color=MUTED)
    ax.legend(ncols=3,loc="lower center",bbox_to_anchor=(.5,1.02),frameon=False)
    export(fig,"fig12_changes")


def switches():
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.2))
    d=read("scale_check").groupby("run").mean()
    switches=read("rolling_switch").groupby("run").sum()
    for i,(key,color,label) in enumerate([("cal_radius",BLUE,"Calibration"),("test_radius",ORANGE,"Test (retrospective)")]):
        x=a.bar(np.arange(4)+.37*(i-.5),d[key],width=.35,color=color,label=label)
        a.bar_label(x,fmt="%.2f",fontsize=10,padding=3)
    a.set_xticks(range(4),d.index)
    a.set(title="250th absolute error out of 276",ylim=(0,4.15),ylabel="Error (pp)")
    a.grid(axis="y")
    for key,color,label,sign in [("lost",ORANGE,"Lost",-1),("gained",TEAL,"Gained",1)]:
        x=b.barh(range(4),sign*switches[key],color=color,label=label,height=.52)
        b.bar_label(x,labels=switches[key].astype(str),padding=5,fontsize=11)
    b.set_yticks(range(4),switches.index)
    b.invert_yaxis()
    b.axvline(0,color=INK,lw=1)
    b.set(xlim=(-185,215),title="Switch from Split CP to Rolling CP",
          xticks=[-150,-75,0,75,150],xticklabels=["150","75","0","75","150"])
    b.grid(axis="x")
    for ax in (a,b):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncols=2,frameon=False,fontsize=11)
    fig.subplots_adjust(wspace=.22)
    export(fig,"fig13_switch")


def response():
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),sharex=True)
    for ax,h,title in zip(axes.flat,[1,3,6,12],LABELS):
        for i,(name,style) in enumerate([("response","-"),("earlier_window","--")]):
            for method,color in zip(METHODS,COLORS):
                rows=read(name).query("horizon==@h and method==@method")
                ax.plot(rows.minutes,rows.width,ls=style,color=color,lw=2.3 if i==0 else 1.3,
                        label=method if i==0 else None)
        ax.grid(axis="y")
        ax.axvline(0,color=MUTED,lw=1,ls=":")
        ax.set(title=title+" ahead",xticks=[-10,0,30,60,90,120],xlim=(-13,122))
        ax.tick_params(axis="x",labelsize=10)
    fig.subplots_adjust(wspace=.16,hspace=.38)
    fig.text(.04,.5,"Mean interval width (pp)",rotation=90,va="center",color=MUTED)
    fig.text(.51,.012,"Forecast issue time relative to the first drop (minutes)",ha="center",color=MUTED)
    from matplotlib.lines import Line2D
    handles,labels=axes[0,0].get_legend_handles_labels()
    handles.append(Line2D([],[],ls="--",color=MUTED))
    fig.legend(handles,labels+["6 h earlier"],loc="lower center",bbox_to_anchor=(.5,.97),
               frameon=False,ncols=4)
    export(fig,"fig14_response")


def phase():
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.1),sharey=True)
    d=read("phase").set_index(["phase","method"])
    for ax,stage,title in zip(axes,["low","rebound"],["Before rebound  /  25 times","After rebound  /  23 times"]):
        a=d.loc[stage].loc[METHODS]
        for i,(_,v) in enumerate(a.iterrows()):
            ax.hlines(i,-v.lower_margin,v.upper_margin,color=COLORS[i],lw=12)
            for x,align in [(-v.lower_margin,"right"),(v.upper_margin,"left")]:
                ax.text(x+np.sign(x)*.20,i,f"{x:+.2f}",ha=align,va="center",fontsize=10)
            ax.text(0,i+.28,f"{v.picp_pct:.1f}% covered",ha="center",fontsize=10,color=INK)
        ax.axvline(0,lw=1,color=INK,ls=":")
        ax.set(yticks=range(3),yticklabels=METHODS,xticks=[-5,-2.5,0,2.5,5],
               title=title,xlim=(-6.6,6.6),ylim=(2.6,-.5))
    fig.subplots_adjust(wspace=.04)
    fig.text(.51,-.04,"Mean lower and upper limits relative to the SVR forecast (pp)",ha="center",color=MUTED)
    export(fig,"fig15_rebound")


def variants():
    keys=["ResCP","no_similarity","no_recency","uniform","weighted_CDF",
          "same_draws_equal_tails","same_width_center_SVR","same_center_rolling_width",
          "same_draws_symmetric","Split CP","Rolling CP"]
    labels=["ResCP","No similarity","No recency","Uniform sampling","Weighted CDF",
            "Equal tails","Same width, SVR center","Same center, rolling width",
            "Symmetric, same draws","Split CP","Rolling CP"]
    a=read("component").query("scope=='rebound'").set_index("method").loc[keys]
    fig,axes=plt.subplots(1,3,figsize=(11.8,5.6),sharey=True)
    fig.subplots_adjust(wspace=.16)
    for ax,key,title,limit in zip(axes,["picp_pct","upper_margin","winkler"],
        ["Coverage (%)","Upper margin (pp)","Winkler score"],[72,5.6,80]):
        bars=ax.barh(range(len(a)),a[key],height=.56,color=[ORANGE]+["#7194aa"]*8+[BLUE,TEAL])
        ax.bar_label(bars,fmt="%.2f" if key=="upper_margin" else "%.1f",padding=3,fontsize=10)
        ax.set(title=title,xlim=(0,limit))
        ax.axhline(8.5,color="#c5d2dd")
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(a)),labels,fontsize=11)
    axes[0].invert_yaxis()
    export(fig,"fig16_replay")


if __name__=="__main__":
    changes()
    switches()
    response()
    phase()
    variants()
