# İçerik Tabanlı Görüntü Erişimi (CBIR) — Renk Histogramı ve Manhattan Uzaklığı

Görüntülerin renk dağılımını özellik vektörü olarak kullanan, sorgu görüntüsüne en benzer görüntüleri **Manhattan (L1) uzaklığı** ile bulan içerik tabanlı görüntü erişimi uygulaması. Yöntem, CIFAR-10 veri kümesinin beş sınıfında (kuş, kedi, geyik, köpek, kurbağa) sınanmış ve histogram tabanlı benzerliğin hangi sınıflarda daha ayırt edici olduğu incelenmiştir.

## Yöntem

**1. Özellik çıkarımı:** Her görüntü için R, G ve B kanallarında 256 bölmeli histogramlar hesaplanır (`cv2.calcHist`) ve art arda eklenerek 768 boyutlu bir özellik vektörü oluşturulur:

```math
\mathbf{H} = \left[\,h_R(0), \dots, h_R(255),\ h_G(0), \dots, h_G(255),\ h_B(0), \dots, h_B(255)\,\right] \qquad\qquad (1)
```

**2. Normalizasyon:** Vektör, farklı görüntülerin karşılaştırılabilir olması için min-max yöntemiyle $`[0, 1]`$ aralığına ölçeklenir:

```math
\hat{\mathbf{H}} = \frac{\mathbf{H} - \min(\mathbf{H})}{\max(\mathbf{H}) - \min(\mathbf{H})} \qquad\qquad (2)
```

**3. Benzerlik ölçütü:** Sorgu görüntüsü $`q`$ ile galeri görüntüsü $`g`$ arasındaki uzaklık:

```math
d_{L1}(q, g) = \sum_{k=1}^{768} \left| \hat{H}_q(k) - \hat{H}_g(k) \right| \qquad\qquad (3)
```

**4. Erişim:** Her sınıf için ilk 40 eğitim görüntüsü galeri, sonraki 5 görüntü sorgu olarak alınır. Tüm sorgu–galeri çiftleri için uzaklık hesaplanır, küçükten büyüğe sıralanır ve en yakın 5 çift görselleştirilir.

## Sonuçlar

Her satırda bir sınıf için en yakın 5 eşleşme yer alır; her çiftte solda sorgu, sağda ona en yakın galeri görüntüsü gösterilmektedir.

<p align="center">
  <img src="docs/images/sonuclar.png" width="100%" alt="Her sınıf için en yakın 5 sorgu-galeri eşleşmesi">
</p>

| Sınıf | En küçük L1 uzaklığı | 5. en küçük L1 uzaklığı |
|---|---|---|
| Kuş | 43,07 | 56,10 |
| Kedi | 58,49 | 71,93 |
| Geyik | 49,22 | 64,58 |
| Köpek | 42,53 | 84,62 |
| Kurbağa | 47,83 | 65,38 |

Kuş, geyik ve kurbağa sınıflarında en yakın eşleşmeler birbirine yakın uzaklıklarda kalırken, kedi sınıfında en yakın eşleşme bile diğer sınıflardan belirgin biçimde uzaktır; köpek sınıfında ise ilk eşleşmeden sonra uzaklık hızla artmaktadır (42,53 → 84,62). Renk dağılımı çeşitli olan sınıflarda yalnızca renk histogramına dayalı benzerlik zayıflamaktadır; histogram şekil ve doku bilgisi içermediğinden, daha ayırt edici sonuçlar için bu özelliklerin de eklenmesi gerekir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `img.py` | Histogram çıkarımı, uzaklık hesabı ve görselleştirme |
| `img_son.ipynb` | Aynı kodun çıktılarıyla birlikte notebook hâli |
| `img_retrivial.docx` | Çalışmanın İngilizce açıklaması ve tüm çıktılar |

Gereksinimler: Python 3, `numpy`, `opencv-python`, `tensorflow` (CIFAR-10'u indirmek için), `matplotlib`.

---

**[Hazal Kara](https://github.com/hazalkara)**
