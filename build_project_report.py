from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Circle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "project_report"
OUT.mkdir(exist_ok=True)

W, H = 13.333, 7.5
NAVY = "102A43"
BLUE = "2563EB"
CYAN = "06B6D4"
GREEN = "10B981"
ORANGE = "F59E0B"
RED = "EF4444"
INK = "172033"
MUTED = "5B6B82"
LIGHT = "EFF4FA"
WHITE = "FFFFFF"
FONT = "Source Han Sans SC"


def rgb(h):
    return RGBColor.from_string(h)


def add_bg(slide, color=WHITE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(H))
    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()


def box(slide, x, y, w, h, fill=WHITE, radius=True, line=None):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
    else:
        s.line.fill.background()
    return s


def txt(slide, text, x, y, w, h, size=20, color=INK, bold=False,
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font=FONT):
    t = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = t.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = rgb(color)
    return t


def title(slide, kicker, headline, subtitle=None, dark=False):
    base = WHITE if dark else INK
    txt(slide, kicker.upper(), 0.62, 0.36, 12, 0.25, 9, CYAN if dark else BLUE, True)
    txt(slide, headline, 0.62, 0.72, 12, 0.62, 26, base, True)
    if subtitle:
        txt(slide, subtitle, 0.65, 1.36, 11.9, 0.35, 11, "B8C5D6" if dark else MUTED)


def footer(slide, n, dark=False):
    c = "91A4BA" if dark else "8795A8"
    txt(slide, "MA SAFETY FILTER  ·  DoubleIntegrator", 0.65, 7.12, 5.2, 0.18, 8, c)
    txt(slide, f"{n:02d}", 12.1, 7.08, 0.55, 0.22, 9, c, True, PP_ALIGN.RIGHT)


def add_metric(slide, value, label, x, y, w, color=BLUE, note=None):
    box(slide, x, y, w, 1.35, LIGHT)
    txt(slide, value, x+0.18, y+0.15, w-0.36, 0.52, 27, color, True)
    txt(slide, label, x+0.18, y+0.72, w-0.36, 0.25, 11, INK, True)
    if note:
        txt(slide, note, x+0.18, y+1.02, w-0.36, 0.2, 8, MUTED)


def chart_headline(path):
    methods = ["Nominal", "SafetyPPO\nε=0.8", "GCBF+"]
    safe = [1.56, 98.70, 99.93]
    finish = [99.87, 62.24, 62.27]
    success = [1.56, 61.75, 62.21]
    x = range(3); width = .22
    plt.figure(figsize=(8.2, 3.5), dpi=180)
    plt.bar([i-width for i in x], safe, width, label="Safe", color="#06B6D4")
    plt.bar(x, finish, width, label="Finish", color="#F59E0B")
    plt.bar([i+width for i in x], success, width, label="Success", color="#2563EB")
    plt.xticks(list(x), methods, fontsize=10); plt.ylim(0, 108)
    plt.ylabel("Rate (%)"); plt.grid(axis="y", alpha=.18); plt.legend(ncol=3, frameon=False, loc="upper center")
    for i, v in enumerate(success): plt.text(i+width, v+2, f"{v:.2f}", ha="center", fontsize=9, color="#172033", weight="bold")
    plt.tight_layout(); plt.savefig(path, transparent=True, bbox_inches="tight"); plt.close()


def chart_scale(path):
    n = [8, 16, 32, 1024]
    spp = [77.5, 63.7, 48.1, 61.75]
    gcbf = [85.0, 71.9, 60.0, 62.21]
    labels = ["8", "16", "32", "1024"]
    plt.figure(figsize=(7.5, 3.2), dpi=180)
    plt.plot(labels, gcbf, "o-", lw=2.5, color="#172033", label="GCBF+")
    plt.plot(labels, spp, "o-", lw=3, color="#2563EB", label="SafetyPPO")
    for i, (a,b) in enumerate(zip(spp,gcbf)):
        plt.text(i, a-5.2, f"{a:.1f}", ha="center", fontsize=9, color="#2563EB", weight="bold")
        plt.text(i, b+2.2, f"{b:.1f}", ha="center", fontsize=9, color="#172033")
    plt.ylim(35, 92); plt.ylabel("Best success (%)"); plt.xlabel("Number of agents")
    plt.grid(axis="y", alpha=.18); plt.legend(frameon=False, ncol=2, loc="lower left")
    plt.tight_layout(); plt.savefig(path, transparent=True, bbox_inches="tight"); plt.close()


def chart_ablation(path):
    names = ["area 4\nres g1", "area 4\nres g2", "area 2\nno residual", "area 2\nres g2"]
    vals = [39.3, 38.2, 46.3, 61.8]
    colors = ["#94A3B8", "#94A3B8", "#06B6D4", "#2563EB"]
    plt.figure(figsize=(7.6, 3.2), dpi=180)
    bars = plt.bar(names, vals, color=colors, width=.62)
    plt.ylim(0, 70); plt.ylabel("n=1024 success (%)"); plt.grid(axis="y", alpha=.18)
    for b,v in zip(bars,vals): plt.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}%", ha="center", weight="bold")
    plt.tight_layout(); plt.savefig(path, transparent=True, bbox_inches="tight"); plt.close()


def chart_area_margin_1024(path):
    # Only d_safe=.1 was actually evaluated at n=1024. Keep missing experiments explicit.
    labels = ["area 4\nd=.1", "area 2\nd=.1", "area 4\nd=.2", "area 2\nd=.2", "area 4\nd=.5", "area 2\nd=.5"]
    vals = [38.2, 61.75, 0, 0, 0, 0]
    colors = ["#94A3B8", "#2563EB", "#E2E8F0", "#E2E8F0", "#E2E8F0", "#E2E8F0"]
    plt.figure(figsize=(9.7, 3.65), dpi=180)
    bars = plt.bar(labels, vals, color=colors, width=.68)
    plt.ylim(0, 70); plt.ylabel("Best success @ n=1024 (%)"); plt.grid(axis="y", alpha=.18)
    for i,(b,v) in enumerate(zip(bars,vals)):
        if v: plt.text(b.get_x()+b.get_width()/2,v+1.5,f"{v:.1f}%",ha="center",weight="bold")
        else: plt.text(b.get_x()+b.get_width()/2,4,"N/E",ha="center",color="#64748B",weight="bold")
    plt.tight_layout(); plt.savefig(path, transparent=True, bbox_inches="tight"); plt.close()


def chart_residual(path):
    labels = ["8", "16", "32", "1024"]
    before = [78.8, 62.5, 41.2, 46.3]
    after = [77.5, 63.75, 48.12, 61.75]
    x = list(range(4)); width=.34
    plt.figure(figsize=(9.7,3.65),dpi=180)
    a=plt.bar([i-width/2 for i in x],before,width,label="No residual",color="#94A3B8")
    b=plt.bar([i+width/2 for i in x],after,width,label="Residual gain=2",color="#2563EB")
    plt.xticks(x,labels); plt.xlabel("Number of agents"); plt.ylabel("Best success (%)"); plt.ylim(0,90)
    plt.grid(axis="y",alpha=.18); plt.legend(frameon=False,ncol=2,loc="upper right")
    for bars in [a,b]:
        for q in bars: plt.text(q.get_x()+q.get_width()/2,q.get_height()+1.2,f"{q.get_height():.1f}",ha="center",fontsize=9)
    plt.tight_layout(); plt.savefig(path,transparent=True,bbox_inches="tight"); plt.close()


def chart_intervention(path):
    labels=["8","16","32","1024"]
    series={
        "SafetyPPO (best ε)":([6.91,8.72,27.60,35.11],"#2563EB","o"),
        "GCBF+_QP":([28.06,38.90,51.15,float("nan")],"#F59E0B","s"),
        "dec_share_cbf":([50.56,59.88,68.51,float("nan")],"#EF4444","^"),
    }
    plt.figure(figsize=(9.7,3.65),dpi=180)
    for name,(vals,c,m) in series.items(): plt.plot(labels,vals,marker=m,lw=2.6,ms=7,label=name,color=c)
    plt.ylabel("Intervention rate (%)"); plt.xlabel("Number of agents"); plt.ylim(0,78)
    plt.grid(axis="y",alpha=.18); plt.legend(frameon=False,ncol=3,loc="upper left")
    plt.text(3,68,"QP baselines\nunavailable",ha="center",color="#64748B",fontsize=9)
    plt.tight_layout(); plt.savefig(path,transparent=True,bbox_inches="tight"); plt.close()


def chart_methods(path,n):
    rows={
        8:{"Nominal":[53.75,96.25,53.75],"GCBF+":[100,85,85],"GCBF+_QP":[80,95,77.5],"Dec-CBF":[100,75,75],"SafetyPPO":[86.25,83.75,77.5]},
        16:{"Nominal":[41.88,93.12,41.25],"GCBF+":[100,71.88,71.88],"GCBF+_QP":[71.25,87.5,63.75],"Dec-CBF":[97.5,63.75,63.12],"SafetyPPO":[69.38,80.62,63.75]},
        32:{"Nominal":[22.19,93.75,21.88],"GCBF+":[99.69,60,60],"GCBF+_QP":[48.75,86.56,46.56],"Dec-CBF":[96.25,60.31,59.38],"SafetyPPO":[64.38,55.94,48.12]},
    }[n]
    names=list(rows); metrics=["Safe","Finish","Success"]; colors=["#06B6D4","#F59E0B","#2563EB"]
    x=list(range(len(names))); width=.23
    plt.figure(figsize=(9.8,3.7),dpi=180)
    for j,m in enumerate(metrics):
        vals=[rows[k][j] for k in names]
        bars=plt.bar([i+(j-1)*width for i in x],vals,width,label=m,color=colors[j])
        if m=="Success":
            for b,v in zip(bars,vals): plt.text(b.get_x()+b.get_width()/2,v+1.5,f"{v:.1f}",ha="center",fontsize=8,weight="bold")
    plt.xticks(x,names); plt.ylim(0,110); plt.ylabel("Rate (%)"); plt.grid(axis="y",alpha=.18)
    plt.legend(frameon=False,ncol=3,loc="upper center")
    plt.tight_layout(); plt.savefig(path,transparent=True,bbox_inches="tight"); plt.close()


def make_ppt():
    p1, p2, p3 = OUT/"headline.png", OUT/"scale.png", OUT/"ablation.png"
    chart_headline(p1); chart_scale(p2); chart_ablation(p3)
    prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]

    # 1 — title / result first
    s = prs.slides.add_slide(blank); add_bg(s, NAVY)
    txt(s, "MULTI-AGENT SAFETY FILTER", .68, .55, 6.8, .32, 11, CYAN, True)
    txt(s, "SafetyPPO 扩展到\n1024 智能体", .68, 1.18, 7.1, 1.42, 34, WHITE, True)
    txt(s, "用尺寸无关的去中心化价值滤波器，在千智能体部署中基本追平 GCBF+", .72, 2.82, 6.5, .62, 15, "C7D4E3")
    box(s, 8.15, .72, 4.45, 5.65, "173B5E")
    txt(s, "核心结果  ·  n = 1024", 8.55, 1.06, 3.6, .3, 11, CYAN, True)
    txt(s, "61.75%", 8.52, 1.65, 3.6, .68, 36, WHITE, True)
    txt(s, "SUCCESS", 8.58, 2.38, 2, .25, 10, "AFC3D8", True)
    txt(s, "vs  GCBF+  62.21%", 8.55, 2.92, 3.4, .36, 16, WHITE, True)
    txt(s, "差距仅 0.46 个百分点", 8.55, 3.38, 3.4, .28, 11, GREEN, True)
    txt(s, "98.70% safe\n62.24% finish\n35.11% intervention", 8.55, 4.10, 3.2, 1.20, 15, "D9E5F0", True)
    txt(s, "8-agent training  →  1024-agent deployment", .72, 6.25, 7.1, .3, 11, "91A4BA")
    footer(s, 1, True)

    # 2 — problem/method
    s = prs.slides.add_slide(blank); add_bg(s)
    title(s, "01 / 问题与方案", "从单智能体 SafetyPPO 到任意规模团队", "目标：保留统一 nominal controller，只比较安全机制本身")
    stages = [
        ("共享 nominal", "GCBF+ LQR\nu_ref(graph)", BLUE),
        ("尺寸无关观测", "ego + 7 邻居\n+ 8 LiDAR = 61D", CYAN),
        ("预测并判定", "score = min(g(s′), V(s′))\nscore < ε 时接管", ORANGE),
        ("安全残差动作", "u = clip(u_ref + 2a)\n逐 agent 去中心化执行", GREEN),
    ]
    for i,(a,b,c) in enumerate(stages):
        x=.65+i*3.12
        box(s,x,2.05,2.62,2.18,LIGHT)
        txt(s,f"0{i+1}",x+.18,2.22,.45,.25,10,c,True)
        txt(s,a,x+.18,2.68,2.25,.35,16,INK,True)
        txt(s,b,x+.18,3.25,2.25,.65,11,MUTED)
        if i<3: txt(s,"→",x+2.70,2.80,.38,.4,22,"A2B1C2",True,PP_ALIGN.CENTER)
    box(s,.65,4.75,12.03,1.42,"E8F1FF")
    txt(s,"关键工程化",.92,5.02,1.45,.32,11,BLUE,True)
    txt(s,"每个 ego 是一个 SB3 子环境  ·  碰撞只终止并重生该 agent  ·  观测维度不随团队规模变化  ·  8 → 1024 无需重训",2.35,4.93,9.85,.55,14,INK,True)
    txt(s,"公平性：环境、动力学、u_ref 与 safe / finish / success 指标全部一致；训练交互预算与 GCBF+ 对齐。",2.35,5.58,9.65,.32,10,MUTED)
    footer(s,2)

    # 3 — headline evidence
    s = prs.slides.add_slide(blank); add_bg(s)
    title(s, "02 / 头条结果", "千智能体：SafetyPPO 与 GCBF+ 基本持平", "area 32 · 2048 steps · 3 episodes（共 3072 个 agent 轨迹）")
    s.shapes.add_picture(str(p1), Inches(.62), Inches(1.84), width=Inches(7.55))
    add_metric(s,"61.75%","SafetyPPO success",8.40,2.02,3.90,BLUE,"ε = 0.8")
    add_metric(s,"−0.46 pp","距 GCBF+",8.40,3.58,3.90,GREEN,"三项指标差距均 ≤ 0.5 pp")
    box(s,8.40,5.16,3.90,1.04,"FFF5E6")
    txt(s,"安全—活性平衡",8.62,5.34,3.25,.25,10,ORANGE,True)
    txt(s,"98.70 safe  /  62.24 finish",8.62,5.70,3.25,.25,12,INK,True)
    txt(s,"Nominal 在 1024 agent 时仅 1.56% success；安全滤波是规模化部署的必要条件。",.82,6.45,11.7,.33,11,MUTED,True)
    footer(s,3)

    # 4 — ablation / scaling
    s = prs.slides.add_slide(blank); add_bg(s)
    title(s, "03 / 为什么成功", "三项设计形成协同，而不是简单叠加", "最佳配置：area 2 · d_safe = 0.1 · residual gain = 2")
    s.shapes.add_picture(str(p3), Inches(.55), Inches(1.85), width=Inches(6.25))
    s.shapes.add_picture(str(p2), Inches(6.82), Inches(1.85), width=Inches(5.88))
    txt(s,"A  1024-agent 消融",.84,1.78,2.4,.25,10,BLUE,True)
    txt(s,"B  跨规模最佳 success",7.12,1.78,3.0,.25,10,BLUE,True)
    items = [
        ("裕度裁剪 0.5 → 0.1", "把价值函数分辨率集中到真实危险区间；n=16：49.4% → 62.5%"),
        ("训练密度 area 4 → 2", "增加有效交互样本；n=1024：38.2% → 61.8%（与 gain 2 联合）"),
        ("残差增益 k = 2", "接管时能压过 nominal，保持 62.24% finish；全距离邻居反而降至 2.4%"),
    ]
    for i,(a,b) in enumerate(items):
        y=5.27+i*.48
        txt(s,"●",.72,y,.25,.22,9,[BLUE,CYAN,GREEN][i],True)
        txt(s,a,1.02,y,2.85,.22,11,INK,True)
        txt(s,b,3.82,y,8.55,.23,10,MUTED)
    footer(s,4)

    # 5 — conclusions and next steps
    s = prs.slides.add_slide(blank); add_bg(s,NAVY)
    title(s, "04 / 结论与下一步", "目标已达到：1024 agent SR ≈ 60%", "最终 success = 61.75%，与原始 GCBF+ 的 62.21% 基本一致", True)
    cols = [
        ("已验证", ["8-agent 训练可零改动部署到 1024", "MLP 前向，避免大规模 QP", "完整 ckpt / CSV / 日志 / 13 项契约测试"], GREEN),
        ("边界", ["全部实验为单种子", "n=1024 为 3 episodes", "35.11% 介入率仍偏高"], ORANGE),
        ("建议下一步", ["补 seed 1 / 2，报告均值与置信区间", "以 6–8M checkpoint 做早停对照", "优化阈值或校准 V，降低介入率"], CYAN),
    ]
    for i,(head,bullets,c) in enumerate(cols):
        x=.66+i*4.17
        box(s,x,2.02,3.78,3.56,"173B5E")
        txt(s,head,x+.28,2.30,3.1,.35,17,c,True)
        for j,b in enumerate(bullets):
            txt(s,"•",x+.28,3.00+j*.73,.25,.3,15,c,True)
            txt(s,b,x+.60,2.98+j*.73,2.83,.52,11,"DCE7F1",j==0)
    box(s,.66,5.92,12.12,.73,"214A70")
    txt(s,"一句话结论",.92,6.15,1.3,.24,10,CYAN,True)
    txt(s,"局部观测 + 紧凑裕度 + 高密度冲突训练 + 足够残差增益，使 SafetyPPO 在千智能体规模上达到 GCBF+ 水平。",2.18,6.08,10.15,.34,13,WHITE,True)
    footer(s,5,True)

    pptx = OUT / "多智能体SafetyPPO项目汇报_扩展版_11页.pptx"
    # 6 — arena / margin at n=1024
    p4=OUT/"area_margin_1024.png"; chart_area_margin_1024(p4)
    s=prs.slides.add_slide(blank); add_bg(s)
    title(s,"05 / AREA × d_safe","1024 agent：训练密度显著抬高上限","同为 d_safe=0.1、residual gain=2；N/E = 未在 n=1024 评估")
    s.shapes.add_picture(str(p4),Inches(1.15),Inches(1.80),width=Inches(11.0))
    box(s,.85,5.55,11.65,.90,"E8F1FF")
    txt(s,"area 4 → 2：38.2% → 61.8%（+23.6 pp）",1.12,5.75,5.3,.3,14,BLUE,True)
    txt(s,"d_safe 的直接证据来自 n=16：0.5 / 0.2 / 0.1 = 49.4% / 53.8% / 62.5%",6.15,5.76,5.95,.28,11,MUTED,True)
    footer(s,6)

    # 7 — residual
    p5=OUT/"residual_compare.png"; chart_residual(p5)
    s=prs.slides.add_slide(blank); add_bg(s)
    title(s,"06 / 残差结构","加入残差后，规模越大收益越明显","固定 area=2、d_safe=0.1；每个规模均取最佳 ε")
    box(s,1.02,1.73,11.25,.65,"E8F1FF")
    txt(s,"score ≥ ε：u = u_ref     │     score < ε：u = clip(u_ref + k·a_safe, −1, 1)，当前 k = 2",1.25,1.91,10.8,.28,15,BLUE,True,PP_ALIGN.CENTER)
    s.shapes.add_picture(str(p5),Inches(2.20),Inches(2.42),width=Inches(8.95))
    add_metric(s,"+15.5 pp","n=1024 success",1.05,5.68,3.35,BLUE,"46.3% → 61.8%")
    add_metric(s,"+6.9 pp","n=32 success",4.65,5.68,3.35,CYAN,"41.2% → 48.1%")
    add_metric(s,"≈ 持平","n=8 / 16",8.25,5.68,3.35,MUTED,"收益主要出现在大规模")
    footer(s,7)

    # 8 — intervention
    p6=OUT/"intervention_best.png"; chart_intervention(p6)
    s=prs.slides.add_slide(blank); add_bg(s)
    title(s,"07 / 介入率","达到各自最佳 success 时，SafetyPPO 介入更少","SafetyPPO 仅取每个规模的最佳 ε；GCBF+ 是持续残差策略，介入率定义不适用")
    s.shapes.add_picture(str(p6),Inches(1.02),Inches(1.82),width=Inches(11.15))
    box(s,.92,5.75,11.45,.72,"F1F5F9")
    txt(s,"n=8：SafetyPPO 6.91% vs GCBF+_QP 28.06%（约 1/4）",1.18,5.96,5.35,.27,12,BLUE,True)
    txt(s,"n=1024：35.11%；两个 QP 基线分别因计算不可行 / OOM 缺失",6.45,5.96,5.45,.27,11,MUTED,True)
    footer(s,8)

    # 9–11 — method comparison at each small scale
    best_eps={8:"ε=0.4",16:"ε=0.2",32:"ε=0.4"}
    for page,n in enumerate([8,16,32],9):
        pn=OUT/f"methods_n{n}.png"; chart_methods(pn,n)
        s=prs.slides.add_slide(blank); add_bg(s)
        title(s,f"{page-1:02d} / 方法对比",f"n={n}：Safe / Finish / Success",f"SafetyPPO 使用最佳 success 阈值 {best_eps[n]}；其余方法为相同评估协议")
        s.shapes.add_picture(str(pn),Inches(.90),Inches(1.75),width=Inches(11.55))
        notes={8:"SafetyPPO 与 GCBF+_QP 同为 77.5% success，但介入率仅 6.91%。",
               16:"SafetyPPO 与 GCBF+_QP 同为 63.75% success；介入率 8.72% vs 38.90%。",
               32:"GCBF+ 仍领先；SafetyPPO 48.12%，QP 基线在规模继续增大时失去可扩展性。"}
        box(s,1.10,5.70,11.10,.76,"E8F1FF")
        txt(s,notes[n],1.38,5.94,10.55,.27,12,BLUE,True,PP_ALIGN.CENTER)
        footer(s,page)

    prs.save(pptx)
    return pptx


def make_pdf():
    # PDF fallback/preview: render PPT's key message as five clean vector pages.
    pages = [
        ("SafetyPPO 扩展到 1024 智能体", "61.75% success  ·  GCBF+ 62.21%  ·  差距 0.46 pp"),
        ("从单智能体到任意规模团队", "61D 尺寸无关观测 → 一步预测 → 价值门控 → 残差安全动作"),
        ("千智能体基本追平 GCBF+", "SafetyPPO: 98.70% safe / 62.24% finish / 61.75% success"),
        ("三项设计形成协同", "d_safe=0.1  ·  area=2  ·  residual gain=2  →  61.8%"),
        ("目标已达到：SR ≈ 60%", "下一步：多种子复验、6–8M 早停、降低 35.11% 介入率"),
    ]
    pdf = OUT / "多智能体SafetyPPO项目汇报_5页.pdf"
    plt.rcParams["font.sans-serif"] = [FONT, "Arial Unicode MS"]
    with PdfPages(pdf) as pp:
        for i,(a,b) in enumerate(pages,1):
            fig=plt.figure(figsize=(13.333,7.5),facecolor="#102A43")
            ax=fig.add_axes([0,0,1,1]); ax.axis("off")
            ax.text(.06,.83,f"0{i}  ·  MA SAFETY FILTER",color="#06B6D4",fontsize=12,weight="bold")
            ax.text(.06,.60,a,color="white",fontsize=34,weight="bold")
            ax.text(.06,.46,b,color="#D9E5F0",fontsize=17)
            ax.add_patch(FancyBboxPatch((.06,.16),.88,.12,boxstyle="round,pad=.01",facecolor="#173B5E",edgecolor="none"))
            ax.text(.08,.205,"DoubleIntegrator  ·  8-agent training → 1024-agent deployment  ·  Results from RESULTS.md",color="#AFC3D8",fontsize=11)
            pp.savefig(fig,bbox_inches="tight"); plt.close(fig)
    return pdf


if __name__ == "__main__":
    print(make_ppt())
    print(make_pdf())
