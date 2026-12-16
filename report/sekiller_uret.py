"""Rapor şekilleri: depodaki sonuç dosyalarından üretilir.  Kullanım: python report/sekiller_uret.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

G = Path(__file__).resolve().parents[1]          # depo kökü
R = G / "results"
OUT = G / "report" / "sekiller"; OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Carlito", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
    "xtick.color": "#444", "ytick.color": "#444", "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200,
})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9a9a9a"
INK = "#333333"
SYS_COLOR = {"YOLOv8s (tek)": BLUE, "RT-DETR-L (tek)": ORANGE, "Füzyon: EnYuksekGuven": AQUA,
             "Füzyon: WBF": YELLOW, "Füzyon: NMS": MAGENTA}
SHORT = {"YOLOv8s (tek)": "YOLOv8s", "RT-DETR-L (tek)": "RT-DETR-L", "Füzyon: NMS": "Füzyon NMS",
         "Füzyon: EnYuksekGuven": "Füzyon EnYüksekGüven", "Füzyon: WBF": "Füzyon WBF",
         "Ablation: NMS sınıfa duyarsız": "Abl. NMS sınıfa duyarsız",
         "Ablation: EnYuksekGuven sınıfa duyarsız": "Abl. EnYüksekGüven sınıfa duyarsız",
         "Ablation: YOLO+YOLO (EnYuksekGuven)": "Abl. YOLO+YOLO",
         "Ablation: WBF ağırlık YOLO:RT-DETR = 1:2": "Abl. WBF ağırlık 1:2",
         "YOLOv8s tohum 1 (tek)": "YOLOv8s tohum 1"}

def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# Şekil 1: örnek etiketler (üst satır)
im = Image.open(R / "01_veri_kesfi/ornek_etiketler.png"); w, h = im.size
im.crop((0, 0, w, h // 2)).save(OUT / "s1_ornek.png")

# Şekil 2: sınıf dağılımı + sızıntı
cnt = pd.read_csv(R / "02_veri_ayrimi/ayrim_sinif_sayilari.csv").set_index("class_new")
lk = pd.read_csv(R / "02_veri_ayrimi/sizinti_karsilastirma.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(cnt)); bw = 0.27
for i, (sp, c, lab) in enumerate([("train", BLUE, "Eğitim"), ("val", ORANGE, "Doğrulama"), ("test", AQUA, "Test")]):
    ax[0].bar(x + (i - 1) * bw, cnt[sp], bw - 0.03, color=c, label=lab)
ax[0].set_yscale("log"); ax[0].set_xticks(x, cnt.index); ax[0].set_ylabel("Kutu sayısı (log)")
ax[0].set_title("(a) Ayrımlara göre sınıf dağılımı (5 sınıf)"); ax[0].legend(ncol=3, loc="upper right", fontsize=8)
ax[0].grid(axis="x", visible=False)
labs = ["Rastgele\nval", "Rastgele\ntest", "Blok\nval", "Blok\ntest"]
vals = lk["en yakın eğitim karesi < 1 sn (%)"].to_numpy()
b = ax[1].bar(range(4), vals, 0.6, color=[GRAY, GRAY, BLUE, BLUE])
for i, v in enumerate(vals):
    ax[1].text(i, v + 2, f"%{v:.1f}".replace(".", ","), ha="center", fontsize=8, color=INK)
ax[1].set_xticks(range(4), labs, fontsize=8); ax[1].set_ylim(0, 105)
ax[1].set_ylabel("Karelerin oranı (%)"); ax[1].grid(axis="x", visible=False)
ax[1].set_title("(b) Eğitimde 1 sn'den yakın komşusu olan kare")
fig.tight_layout(); save(fig, "s2_veri.png")

# Şekil 3: zaman çizelgesi (yeniden kullan)
Image.open(R / "02_veri_ayrimi/ayrim_zaman_cizelgesi.png").save(OUT / "s3_zaman.png")

# Şekil 4: sistem şeması
fig, ax = plt.subplots(figsize=(7.2, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
def box(x, y, w, h, t, fc="#f4f7fb", ec="#7a8ca5", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")
def arr(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.9))
box(0.5, 11, 11, 8, "Kamera\ngörüntüsü\n640×400")
box(17, 19, 19, 8.5, "YOLOv8s\n(CNN, tek aşamalı,\nkendi NMS'i)", fc="#e8f1fc", ec=BLUE)
box(17, 2.5, 19, 8.5, "RT-DETR-L\n(Transformer çözücü,\nNMS'siz)", fc="#fdeee6", ec=ORANGE)
box(42, 11, 17, 8, "Tahmin havuzu\nkutu, skor, sınıf,\nmodel kimliği")
box(63, 10, 19.5, 10, "Füzyon katmanı\nNMS / EnYüksekGüven /\nWBF (IoU eşiği)", fc="#e3f7f2", ec=AQUA, bold=False)
box(85.5, 11, 14, 8, "Güven eşiği\n(doğrulamada\nseçilir) → çıktı")
arr(12, 15, 17, 23); arr(12, 15, 17, 7); arr(36.4, 23, 42, 16.5); arr(36.4, 7, 42, 13.5)
arr(59.4, 15, 63, 15); arr(82.9, 15, 85.5, 15)
ax.text(26.5, 0.2, "COCO ön eğitimli, Udacity'de ince ayar (30 epoch, sabır 10)", ha="center", fontsize=7, color="#666")
save(fig, "s4_sema.png")

# Şekil 5: eğitim eğrileri
runs = [("yolov8s_s0", "YOLOv8s (tohum 0)", BLUE, "-"), ("yolov8s_s1", "YOLOv8s (tohum 1)", BLUE, "--"),
        ("rtdetr-l_s0", "RT-DETR-L (tohum 0)", ORANGE, "-")]
exp = pd.read_csv(G / "experiments/experiments.csv").set_index("run")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
for run, lab, c, ls in runs:
    d = pd.read_csv(G / "experiments" / "runs" / run / "results.csv"); d.columns = d.columns.str.strip()
    for k, col in enumerate(["metrics/mAP50(B)", "metrics/mAP50-95(B)"]):
        ax[k].plot(d.epoch, d[col], color=c, ls=ls, lw=1.6, label=lab)
        be = int(exp.loc[run, "best_epoch"]); ax[k].plot(be, d.loc[d.epoch == be, col].iloc[0], "o", ms=5, color=c, mec="white", mew=1)
for k, t in enumerate(["(a) Doğrulama mAP50", "(b) Doğrulama mAP50-95"]):
    ax[k].set_title(t); ax[k].set_xlabel("Epoch")
ax[0].legend(fontsize=7.5, loc="lower right")
ax[1].text(0.98, 0.04, "● = seçilen (en iyi) epoch", transform=ax[1].transAxes, ha="right", fontsize=7.5, color="#555")
fig.tight_layout(); save(fig, "s5_egitim.png")

# Şekil 6: test sonuçları + hız
ts = pd.read_csv(R / "05_fuzyon/test_sonuclari.csv")
mal = pd.read_csv(R / "05_fuzyon/maliyet.csv").replace({"yolov8s_s0": "YOLOv8s (tek)", "rtdetr-l_s0": "RT-DETR-L (tek)"}).set_index("sistem")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
t2 = ts.sort_values("mAP50-95")
cols = [SYS_COLOR.get(s, GRAY) for s in t2.sistem]
ax[0].barh(range(len(t2)), t2["mAP50-95"], 0.7, color=cols)
for i, v in enumerate(t2["mAP50-95"]):
    ax[0].text(v + 0.002, i, f"{v:.4f}".replace(".", ","), va="center", fontsize=7.5, color=INK)
ax[0].set_yticks(range(len(t2)), [SHORT[s] for s in t2.sistem], fontsize=7.5)
ax[0].set_xlim(0.26, 0.345); ax[0].set_xlabel("Test mAP50-95"); ax[0].grid(axis="y", visible=False)
ax[0].set_title("(a) Test seti, tüm yapılandırmalar (gri: ablation)")
for s in SYS_COLOR:
    x_, y_ = mal.loc[s, "gecikme_ms"], ts.set_index("sistem").loc[s, "mAP50-95"]
    ax[1].scatter(x_, y_, s=40, color=SYS_COLOR[s], edgecolor="white", lw=1, zorder=3)
    dy = {"Füzyon: NMS": -0.0035, "Füzyon: WBF": -0.0035, "RT-DETR-L (tek)": 0.0015}.get(s, 0.002)
    ha = "right" if s in ("RT-DETR-L (tek)", "Füzyon: EnYuksekGuven") else "left"
    ax[1].text(x_ + (-1.5 if ha == "right" else 1.5), y_ + dy, SHORT[s], fontsize=7.5, ha=ha, color=INK)
ax[1].set_xlabel("Gecikme (ms/görüntü, T4, batch=1)"); ax[1].set_ylabel("Test mAP50-95")
ax[1].set_xlim(0, 75); ax[1].set_title("(b) Doğruluk – hız")
fig.tight_layout(); save(fig, "s6_test.png")

# Şekil 7: IoU duyarlılığı (doğrulama)
g = pd.read_csv(R / "05_fuzyon/dogrulama_grid.csv")
fig, ax = plt.subplots(figsize=(4.6, 2.4))
for (st, ct), c, ls, lab in [(("NMS", None), MAGENTA, "-", "NMS"), (("EnYuksekGuven", None), AQUA, "-", "EnYüksekGüven"),
                             (("WBF", "max"), YELLOW, "-", "WBF (güven: max)"), (("WBF", "avg"), YELLOW, ":", "WBF (güven: ortalama)")]:
    d = g[(g.strateji == st) & ((g.conf_type == ct) if ct else g.conf_type.isna())].sort_values("iou_thr")
    ax.plot(d.iou_thr, d["mAP50-95"], color=c, ls=ls, marker="o", ms=3.5, lw=1.6, label=lab)
ax.set_xlabel("Füzyon IoU eşiği"); ax.set_ylabel("Doğrulama mAP50-95"); ax.legend(fontsize=7.5, loc="lower right")
ax.set_title("Füzyon IoU eşiği taraması (doğrulama seti)")
fig.tight_layout(); save(fig, "s7_iou.png")

# Şekil 8: bootstrap (zaman bloğu)
bs = pd.read_csv(R / "06_hata_analizi/bootstrap_guven_araliklari.csv")
bs = bs[bs.bootstrap == "zaman bloğu"]
lab = {"Füzyon: EnYuksekGuven  −  RT-DETR-L (tek)": "EnYüksekGüven − RT-DETR-L",
       "Füzyon: WBF  −  RT-DETR-L (tek)": "WBF − RT-DETR-L", "Füzyon: NMS  −  RT-DETR-L (tek)": "NMS − RT-DETR-L",
       "Füzyon: EnYuksekGuven  −  YOLOv8s (tek)": "EnYüksekGüven − YOLOv8s",
       "Füzyon: EnYuksekGuven  −  Ablation: YOLO+YOLO (EnYuksekGuven)": "EnYüksekGüven − YOLO+YOLO"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
for k, (met, title) in enumerate([("mAP50-95", "(a) mAP50-95 farkı"), ("FN", "(b) Kaçırılan nesne (FN) farkı")]):
    d = bs[bs.metrik == met].iloc[::-1]
    y = np.arange(len(d))
    sig = (d["%95 GA alt"] > 0) | (d["%95 GA üst"] < 0)
    for i, (_, r) in enumerate(d.iterrows()):
        c = AQUA if sig.iloc[i] else GRAY
        ax[k].plot([r["%95 GA alt"], r["%95 GA üst"]], [i, i], color=c, lw=2)
        ax[k].plot(r["fark (tam test)"], i, "o", color=c, ms=5, mec="white", mew=1)
    ax[k].axvline(0, color="#555", lw=0.8, ls="--")
    ax[k].set_yticks(y, [lab[s] for s in d["karşılaştırma"]] if k == 0 else [""] * len(y), fontsize=7.5)
    ax[k].set_title(title); ax[k].grid(axis="y", visible=False)
ax[1].set_xlabel("negatif = füzyon daha az kaçırıyor", fontsize=7.5)
ax[0].set_xlabel("pozitif = füzyon daha iyi", fontsize=7.5)
fig.tight_layout(); save(fig, "s8_bootstrap.png")

# Şekil 9: hata türleri + kök neden
ht = pd.read_csv(R / "06_hata_analizi/hata_turleri.csv")
ex = pd.read_csv(R / "06_hata_analizi/hata_ornekleri.csv")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.2, 1, 0.9]})
for k, (h, c, t) in enumerate([("FN", ORANGE, "(a) FN türleri (n=5033)"), ("FP", BLUE, "(b) FP türleri (n=1866)")]):
    d = ht[ht.hata == h].sort_values("sayı")
    ax[k].barh(d["tür"], d["oran_%"], 0.65, color=c)
    for i, v in enumerate(d["oran_%"]):
        ax[k].text(v + 1, i, f"%{v:.0f}", va="center", fontsize=7.5, color=INK)
    ax[k].set_title(t); ax[k].set_xlim(0, 72); ax[k].tick_params(axis="y", labelsize=7.5); ax[k].grid(axis="y", visible=False)
kc = ex["kök_neden"].value_counts().reindex(["Model hatası", "Etiket sorunu", "Sınıf tanımı belirsiz"])
ax[2].bar(range(3), kc.values, 0.6, color=[AQUA, YELLOW, MAGENTA])
for i, v in enumerate(kc.values):
    ax[2].text(i, v + 0.5, str(v), ha="center", fontsize=8, color=INK)
ax[2].set_xticks(range(3), ["Model\nhatası", "Etiket\nsorunu", "Sınıf\nbelirsiz"], fontsize=7.5)
ax[2].set_title("(c) 40 örneğin kök nedeni"); ax[2].grid(axis="x", visible=False); ax[2].set_ylim(0, 23)
fig.tight_layout(); save(fig, "s9_hata.png")

# Şekil 10-11 yeniden kullan
for src, dst in [("06_hata_analizi/sahne_karsilastirma.png", "s10_sahne.png"),
                 ("06_hata_analizi/fuzyon_duzeltilen_bozulan.png", "ek_duzeltilen.png")] + \
                [(f"06_hata_analizi/hata_ornekleri/ornekler_{i}.png", f"ek_ornekler_{i}.png") for i in range(1, 5)]:
    Image.open(R / src).convert("RGB").save(OUT / dst)
print("ok", sorted(p.name for p in OUT.iterdir()))
