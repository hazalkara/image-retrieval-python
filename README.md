# İçerik Tabanlı Görüntü Erişimi (CBIR) — Renk Histogramı ve Şekil Öznitelikleri

Sorgu görüntüsüne en benzer görüntüleri, görüntülerin **renk dağılımı** ve **şekil (gradyan) bilgisi** üzerinden bulan içerik tabanlı görüntü erişimi uygulaması. Yöntemler CIFAR-10'un beş hayvan sınıfında (kuş, kedi, geyik, köpek, kurbağa) karşılaştırılmış; histogram tabanlı benzerliğin bu sınıfları ne ölçüde ayırt edebildiği **precision@k** ve **mAP** ile ölçülmüştür.

## Deney düzeni

- **Galeri:** Eğitim kümesinden sınıf başına 500, toplam 2500 görüntü
- **Sorgu:** Test kümesinden sınıf başına 100, toplam 500 görüntü
- Her sorgu galerinin **tamamında** aranır; sonuçlar uzaklığa göre sıralanır.
- Bir sonuç, sorguyla aynı sınıftansa doğru kabul edilir. Beş sınıf olduğu için rastgele sıralamada beklenen başarı **0,20**'dir (rastgele uzaklıklarla denendiğinde P@5 = 0,200, mAP = 0,203).

## Yöntem

**1. Renk histogramı.** Her kanal için $`b`$ bölmeli histogram hesaplanır ve olasılık dağılımına çevrilir ($`N = 32 \times 32`$ piksel):

```math
p_c(k) = \frac{1}{N}\,\bigl|\{\,x : I_c(x) \in \text{bölme}_k\,\}\bigr|, \qquad c \in \{R, G, B\}, \quad \textstyle\sum_k p_c(k) = 1 \qquad\qquad (1)
```

Kanal başına 256, 32, 16 ve 8 bölme ile üç kanalı birlikte ele alan **ortak RGB histogramı** ($`8 \times 8 \times 8 = 512`$ bölme) denenmiştir.

**2. Uzaklık ölçütleri.** Sorgu histogramı $`\mathbf{p}`$ ile galeri histogramı $`\mathbf{q}`$ için:

```math
\begin{aligned}
d_{L1} &= \sum_k |p_k - q_k|, &
d_{\cap} &= 1 - \sum_k \min(p_k, q_k), \\
d_{\chi^2} &= \tfrac{1}{2}\sum_k \frac{(p_k - q_k)^2}{p_k + q_k}, &
d_{H} &= \sqrt{1 - \sum_k \sqrt{p_k\, q_k}}
\end{aligned} \qquad\qquad (2)
```

Olasılık dağılımına çevrilmiş histogramlarda $`d_{\cap}`$, $`d_{L1}`$ ile doğru orantılıdır (tek bir dağılım için $`d_{\cap} = \tfrac{1}{2} d_{L1}`$); bu yüzden iki ölçüt aynı sıralamayı verir.

**3. Şekil bilgisi (HOG).** Gri seviye görüntüde 16×16 bloklar ve 8×8 hücrelerde 9 yönlü gradyan histogramları (324 boyut) çıkarılır, vektör birim uzunluğa ölçeklenir ve $`L_2`$ uzaklığı kullanılır.

**4. Renk + şekil.** İki uzaklık matrisi standartlaştırılıp (ortalama 0, standart sapma 1) **eşit ağırlıkla** toplanır. Ağırlık bilerek ayarlanmamıştır; test sorgularına göre ayarlamak sonucu olduğundan iyi gösterirdi.

## Sonuçlar

<p align="center">
  <img src="docs/images/karsilastirma.png" width="85%" alt="Yöntemlere göre P@5 ve mAP">
</p>

| Öznitelik | Uzaklık | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| İlk sürüm (256 bölme, min-max) | L1 | 0,326 | 0,303 | 0,287 | 0,222 |
| Kanal histogramı, 16 bölme | Hellinger | 0,338 | 0,306 | 0,290 | 0,225 |
| Ortak RGB 8×8×8 | Hellinger | 0,328 | 0,308 | 0,291 | 0,233 |
| HOG | L2 | 0,420 | 0,384 | 0,371 | 0,251 |
| Ortak RGB + HOG | eşit ağırlık | 0,416 | **0,390** | 0,361 | 0,251 |

Sınıf bazında P@5:

| | Kuş | Kedi | Geyik | Köpek | Kurbağa |
|---|---|---|---|---|---|
| Ortak RGB 8×8×8 | 0,268 | 0,298 | 0,306 | 0,270 | 0,400 |
| HOG | 0,276 | 0,182 | 0,424 | 0,312 | 0,726 |
| Ortak RGB + HOG | 0,248 | 0,312 | 0,374 | 0,344 | 0,672 |

**Bulgular**

- **Renk tek başına zayıf.** En iyi renk histogramı bile ilk 5 sonucun ancak %31'ini doğru sınıftan getiriyor (rastgele: %20). Bu sınıflar benzer tonlarda (kahverengi, gri, yeşil) ve benzer arka planlarda (çimen, orman, ev içi) görünüyor; renk dağılımı nesneden çok sahneyi tanımlıyor.
- **İnce ayarın etkisi küçük.** Bölme sayısı, normalizasyon ve uzaklık ölçütünün seçimi sonucu yalnızca ±0,01 değiştiriyor.
- **Şekil bilgisi belirgin kazanç sağlıyor.** HOG, P@5'i 0,31'den 0,38'e çıkarıyor. Kurbağa sınıfında 0,73'e ulaşıyor; kediyi ise ayırt edemiyor (0,18). Farklı bir HOG uygulaması (scikit-image) aynı ayarlarla P@5 = 0,356 veriyor; kazanç uygulamadan bağımsız.
- **Birleştirmenin etkisi sınırlı.** Renk ve HOG'un birleşimi ortalamayı az artırıyor (0,39), ama sınıflar arasında daha dengeli: kedi ve köpek iyileşiyor, kurbağa biraz düşüyor.
- **Sonraki adım:** 32×32 çözünürlükte ve karmaşık arka planlarda el yapımı global öznitelikler sınırda kalıyor. Önceden eğitilmiş bir CNN'den alınan öznitelik vektörleri (gömüler, embeddings) bu ayrımı belirgin biçimde iyileştirir.

Her satırda bir sorgu (solda) ve renk + HOG ile bulunan ilk 5 sonuç var. Yeşil çerçeve doğru sınıfı, kırmızı çerçeve yanlış sınıfı gösteriyor:

<p align="center">
  <img src="docs/images/erisim_renk_hog.png" width="80%" alt="Örnek erişim sonuçları">
</p>

## Dosyalar

| Dosya | İçerik |
|---|---|
| `cbir.py` | Öznitelik çıkarımı, uzaklık ölçütleri, değerlendirme (P@k, mAP) ve grafikler |
| `img.py`, `img_son.ipynb` | İlk sürüm: her sınıf yalnızca kendi galerisinde aranır, RGB 256 bölme + L1 |
| `img_retrivial.docx` | İlk sürümün açıklaması (İngilizce) |

```bash
pip install -r requirements.txt
python cbir.py                                   # CIFAR-10 Keras ile indirilir
python cbir.py --data cifar-10-python.tar.gz     # ya da indirilmiş arşivden
```

---

**[Hazal Kara](https://github.com/hazalkara)**
