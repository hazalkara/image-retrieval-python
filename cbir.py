"""
İçerik tabanlı görüntü erişimi (CBIR): renk histogramı + uzaklık ölçütleri.

CIFAR-10'un 5 sınıfı (kuş, kedi, geyik, köpek, kurbağa) tek bir galeride toplanır;
her sorgu tüm galeride aranır ve ilk k sonucun ne kadarının sorguyla aynı sınıftan
geldiği ölçülür (precision@k, mAP).

Kullanım:
    python cbir.py                          # CIFAR-10'u Keras ile indirir/yükler
    python cbir.py --data cifar-10-python.tar.gz
"""
import argparse
import pickle
import tarfile

import cv2
import matplotlib.pyplot as plt
import numpy as np

SINIFLAR = {2: "kuş", 3: "kedi", 4: "geyik", 5: "köpek", 6: "kurbağa"}


# ----------------------------------------------------------------------------- veri
def cifar10_yukle(yol=None):
    """(x_train, y_train, x_test, y_test) döndürür; görüntüler uint8, RGB, 32x32x3."""
    if yol is None:
        from tensorflow.keras.datasets import cifar10
        (xtr, ytr), (xte, yte) = cifar10.load_data()
        return xtr, ytr.ravel(), xte, yte.ravel()

    def oku(tf, ad):
        d = pickle.load(tf.extractfile(ad), encoding="bytes")
        x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return x, np.array(d[b"labels"])

    with tarfile.open(yol) as tf:
        parcalar = [oku(tf, f"cifar-10-batches-py/data_batch_{i}") for i in range(1, 6)]
        xte, yte = oku(tf, "cifar-10-batches-py/test_batch")
    xtr = np.concatenate([p[0] for p in parcalar])
    ytr = np.concatenate([p[1] for p in parcalar])
    return xtr, ytr, xte, yte


def alt_kume(x, y, n_sinif):
    """Seçili sınıfların her birinden ilk n_sinif görüntüyü alır."""
    idx = np.concatenate([np.where(y == c)[0][:n_sinif] for c in SINIFLAR])
    return x[idx], y[idx]


# ----------------------------------------------------------------------- özellikler
def kanal_histogrami(goruntuler, bolme):
    """R, G, B kanallarının ayrı histogramları; her kanal olasılık dağılımına çevrilir (toplam = 1)."""
    ozellik = []
    for img in goruntuler:
        h = [cv2.calcHist([img], [c], None, [bolme], [0, 256]).ravel() for c in range(3)]
        ozellik.append(np.concatenate([hc / hc.sum() for hc in h]))
    return np.array(ozellik, dtype=np.float64)


def ortak_histogram(goruntuler, bolme=8):
    """Ortak (joint) RGB histogramı: bolme^3 bölme, toplam = 1."""
    ozellik = []
    for img in goruntuler:
        h = cv2.calcHist([img], [0, 1, 2], None, [bolme] * 3, [0, 256] * 3).ravel()
        ozellik.append(h / h.sum())
    return np.array(ozellik, dtype=np.float64)


def ozgun_histogram(goruntuler):
    """İlk sürümdeki öznitelik: 3x256 bölme, min-max ile [0, 1] aralığına ölçekleme."""
    ozellik = []
    for img in goruntuler:
        h = np.concatenate([cv2.calcHist([img], [c], None, [256], [0, 256]).ravel() for c in range(3)])
        ozellik.append((h - h.min()) / (h.max() - h.min()))
    return np.array(ozellik, dtype=np.float64)


_HOG = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)


def hog_ozellik(goruntuler):
    """Gri seviye görüntüden HOG (yönlü gradyan histogramı) — şekil/kenar bilgisi; birim uzunluğa ölçeklenir."""
    F = np.array([_HOG.compute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)).ravel() for img in goruntuler])
    return F / np.linalg.norm(F, axis=1, keepdims=True)


# ------------------------------------------------------------------------ uzaklıklar
def l1(Q, G):
    return np.abs(Q[:, None, :] - G[None, :, :]).sum(-1)


def kesisim(Q, G):
    """Histogram kesişimi uzaklığı: 1 - Σ min(q, g) / Σ q (kanal sayısına göre ölçeklenir)."""
    return 1.0 - np.minimum(Q[:, None, :], G[None, :, :]).sum(-1) / Q.sum(1)[:, None]


def ki_kare(Q, G, eps=1e-10):
    a, b = Q[:, None, :], G[None, :, :]
    return 0.5 * ((a - b) ** 2 / (a + b + eps)).sum(-1)


def hellinger(Q, G):
    """Bhattacharyya katsayısına dayalı Hellinger uzaklığı."""
    n = Q.sum(1)[:, None]
    bc = (np.sqrt(Q)[:, None, :] * np.sqrt(G)[None, :, :]).sum(-1) / n
    return np.sqrt(np.clip(1.0 - bc, 0, None))


def l2(Q, G):
    return np.sqrt(((Q[:, None, :] - G[None, :, :]) ** 2).sum(-1))


def standartlastir(D):
    return (D - D.mean()) / D.std()


def parcali(fn, parca=16):
    """Bellek kullanımını sınırlamak için sorguları küçük gruplar hâlinde işler."""
    def sar(Q, G):
        return np.vstack([fn(Q[i:i + parca], G) for i in range(0, len(Q), parca)])
    return sar


UZAKLIKLAR = {"L1": parcali(l1), "Kesişim": parcali(kesisim), "χ²": parcali(ki_kare), "Hellinger": parcali(hellinger)}


# --------------------------------------------------------------------- değerlendirme
def degerlendir(D, y_sorgu, y_galeri, ks=(1, 5, 10)):
    """precision@k (ortalama), sınıf bazında precision@5 ve mAP."""
    sira = np.argsort(D, axis=1, kind="stable")
    dogru = (y_galeri[sira] == y_sorgu[:, None]).astype(float)
    sonuc = {f"P@{k}": dogru[:, :k].mean() for k in ks}
    kumulatif = np.cumsum(dogru, axis=1)
    hassasiyet = kumulatif / np.arange(1, dogru.shape[1] + 1)
    ap = (hassasiyet * dogru).sum(1) / np.maximum(dogru.sum(1), 1)
    sonuc["mAP"] = ap.mean()
    sonuc["sinif_P@5"] = {c: dogru[y_sorgu == c, :5].mean() for c in SINIFLAR}
    return sonuc, sira


# ------------------------------------------------------------------------ çizimler
def erisim_ornekleri(x_sorgu, y_sorgu, x_galeri, y_galeri, sira, dosya, k=5):
    """Her sınıftan bir sorgu ve ilk k sonucu; doğru sınıf yeşil, yanlış sınıf kırmızı çerçeve."""
    fig, eks = plt.subplots(len(SINIFLAR), k + 1, figsize=(1.6 * (k + 1), 1.75 * len(SINIFLAR)))
    for r, c in enumerate(SINIFLAR):
        q = np.where(y_sorgu == c)[0][0]
        eks[r, 0].imshow(x_sorgu[q])
        eks[r, 0].set_title(f"Sorgu: {SINIFLAR[c]}", fontsize=9)
        for j in range(k):
            g = sira[q, j]
            ax = eks[r, j + 1]
            ax.imshow(x_galeri[g])
            renk = "#2e9e57" if y_galeri[g] == c else "#d64545"
            for s in ax.spines.values():
                s.set_edgecolor(renk)
                s.set_linewidth(3)
            ax.set_title(SINIFLAR[y_galeri[g]], fontsize=8, color=renk)
        for ax in eks[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(dosya, dpi=130)
    plt.close(fig)


def ozet_grafigi(satirlar, dosya):
    """Seçili yöntemler için P@5 ve mAP; kesikli çizgi rastgele başarı (0,20)."""
    adlar = [a for a, _ in satirlar]
    p5 = [r["P@5"] for _, r in satirlar]
    mp = [r["mAP"] for _, r in satirlar]
    y = np.arange(len(adlar))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(adlar) + 1.2))
    ax.barh(y - 0.2, p5, 0.38, label="P@5", color="#2a6fdb")
    ax.barh(y + 0.2, mp, 0.38, label="mAP", color="#9db9ea")
    for yi, v in zip(y, p5):
        ax.text(v + 0.005, yi - 0.2, f"{v:.3f}", va="center", fontsize=8)
    for yi, v in zip(y, mp):
        ax.text(v + 0.005, yi + 0.2, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(0.2, ls="--", color="#888", lw=1)
    ax.text(0.203, -0.62, "rastgele = 0,20", fontsize=8, color="#666")
    ax.set_yticks(y)
    ax.set_yticklabels(adlar)
    ax.invert_yaxis()
    ax.set_xlim(0, max(p5) + 0.08)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(dosya, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="cifar-10-python.tar.gz yolu (verilmezse Keras kullanılır)")
    ap.add_argument("--galeri", type=int, default=500, help="sınıf başına galeri görüntüsü (eğitim kümesinden)")
    ap.add_argument("--sorgu", type=int, default=100, help="sınıf başına sorgu görüntüsü (test kümesinden)")
    ap.add_argument("--cikti", default="docs/images", help="grafiklerin kaydedileceği klasör")
    a = ap.parse_args()

    xtr, ytr, xte, yte = cifar10_yukle(a.data)
    xg, yg = alt_kume(xtr, ytr, a.galeri)
    xq, yq = alt_kume(xte, yte, a.sorgu)
    print(f"Galeri: {len(xg)} görüntü, sorgu: {len(xq)} görüntü, 5 sınıf (rastgele başarı P@k = 0,20)\n")

    def yaz(ad, u_ad, r):
        print(f"{ad:32s} {u_ad:10s} P@1={r['P@1']:.3f}  P@5={r['P@5']:.3f}  P@10={r['P@10']:.3f}  mAP={r['mAP']:.3f}")

    # 1) Renk histogramları: bölme sayısı ve uzaklık ölçütü karşılaştırması
    renk = {
        "İlk sürüm (256 bölme, min-max)": ozgun_histogram,
        "Kanal hist. 256 bölme": lambda x: kanal_histogrami(x, 256),
        "Kanal hist. 32 bölme": lambda x: kanal_histogrami(x, 32),
        "Kanal hist. 16 bölme": lambda x: kanal_histogrami(x, 16),
        "Kanal hist. 8 bölme": lambda x: kanal_histogrami(x, 8),
        "Ortak RGB 8x8x8": ortak_histogram,
    }
    sonuclar = {}
    for ad, fn in renk.items():
        Fg, Fq = fn(xg), fn(xq)
        olcutler = {"L1": UZAKLIKLAR["L1"]} if ad.startswith("İlk") else UZAKLIKLAR
        for u_ad, u_fn in olcutler.items():
            D = u_fn(Fq, Fg)
            r, sira = degerlendir(D, yq, yg)
            sonuclar[(ad, u_ad)] = (r, sira, D)
            yaz(ad, u_ad, r)

    # 2) Şekil bilgisi: HOG ve renk + HOG (uzaklıklar standartlaştırılıp eşit ağırlıkla toplanır)
    D_hog = parcali(l2)(hog_ozellik(xq), hog_ozellik(xg))
    r_hog, s_hog = degerlendir(D_hog, yq, yg)
    yaz("HOG", "L2", r_hog)
    D_renk = sonuclar[("Ortak RGB 8x8x8", "Hellinger")][2]
    r_bir, s_bir = degerlendir(0.5 * standartlastir(D_renk) + 0.5 * standartlastir(D_hog), yq, yg)
    yaz("Ortak RGB 8x8x8 + HOG", "eşit ağırlık", r_bir)

    print("\nSınıf bazında P@5:")
    for ad, r in [("İlk sürüm", sonuclar[("İlk sürüm (256 bölme, min-max)", "L1")][0]),
                  ("Ortak RGB (Hellinger)", sonuclar[("Ortak RGB 8x8x8", "Hellinger")][0]),
                  ("HOG", r_hog), ("Renk + HOG", r_bir)]:
        print(f"  {ad:22s}", {SINIFLAR[c]: round(float(v), 3) for c, v in r["sinif_P@5"].items()})

    ozet_grafigi([
        ("İlk sürüm (256 bölme, min-max, L1)", sonuclar[("İlk sürüm (256 bölme, min-max)", "L1")][0]),
        ("Kanal hist. 16 bölme, Hellinger", sonuclar[("Kanal hist. 16 bölme", "Hellinger")][0]),
        ("Ortak RGB 8×8×8, Hellinger", sonuclar[("Ortak RGB 8x8x8", "Hellinger")][0]),
        ("HOG, L2", r_hog),
        ("Ortak RGB + HOG", r_bir),
    ], f"{a.cikti}/karsilastirma.png")
    erisim_ornekleri(xq, yq, xg, yg, s_bir, f"{a.cikti}/erisim_renk_hog.png")


if __name__ == "__main__":
    main()
