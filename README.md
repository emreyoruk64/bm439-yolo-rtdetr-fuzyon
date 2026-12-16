# Otonom Sürüşte YOLOv8s + RT-DETR-L Füzyonu ile Nesne Tespiti

**BM439 Bilgisayarlı Görme · Dönem Projesi (2026-2027 Güz)** · Düzce Üniversitesi Bilgisayar Mühendisliği
Hazırlayan: Emre Yörük (221002028) · Ders sorumlusu: Dr. Öğr. Üyesi Fatma Betül KARA ARDAÇ

Udacity Self-Driving Car görüntülerinde araç, kamyon, yaya, bisikletli ve trafik ışığı tespiti için iki farklı mimari ailesinden modelin (YOLOv8s: CNN, RT-DETR-L: transformer) karar düzeyinde birleştirilmesi (füzyon) incelenmiştir. Rapor: [`report/BM439_Final_Raporu_Emre_Yoruk.pdf`](report/BM439_Final_Raporu_Emre_Yoruk.pdf)

**Araştırma sorusu:** İki farklı dedektörün füzyonu, aynı protokolde en iyi tek modelin test mAP50-95 değerini ve kaçırılan nesne sayısını iyileştirir mi; bunun gecikme maliyeti nedir?

## Ana sonuçlar (test seti: 2.211 görüntü, 13.085 nesne)

| Sistem | mAP50-95 | mAP50 | APküçük | FN | FP | Gecikme (ms, T4, batch 1) |
|---|---|---|---|---|---|---|
| YOLOv8s (temel) | 0,2838 | 0,5454 | 0,191 | 5068 | 1903 | 8,7 |
| RT-DETR-L (alternatif) | 0,3255 | 0,6152 | 0,218 | 5250 | 1625 | 44,2 |
| **Füzyon: EnYüksekGüven** | **0,3335** | **0,6258** | **0,227** | 5033 | 1866 | 55,1 |
| Füzyon: WBF | 0,3264 | 0,6099 | 0,222 | **4695** | 2222 | 59,3 |
| Füzyon: NMS | 0,3225 | 0,6102 | 0,220 | 4711 | 2219 | 53,5 |
| Ablation: YOLO+YOLO | 0,3038 | 0,5819 | 0,206 | 4830 | 2274 | — |

- EnYüksekGüven − RT-DETR-L: mAP50-95 **+0,0080**, zaman bloğu bootstrap %95 GA [0,0025; 0,0113]; FN **−217** [−381; −90] → anlamlı.
- WBF ve NMS mAP'i anlamlı değiştirmedi ama kaçırılan nesneyi ~550 azalttı.
- Aynı mimarinin iki kopyası (YOLO+YOLO) 0,3038'de kaldı → kazanç **mimari çeşitlilikten** geliyor.
- Hata analizi: FN'lerin %58'i küçük nesne; elle incelenen 40 başarısız örneğin 15'i etiket sorunu.

## Klasör düzeni

```
notebooks/      00_sunum (sınıf gösterimi) ve 01–06 (tüm iş akışı), Colab için
configs/        veri ayrımı, eğitim, füzyon ayarları; dondurulmuş füzyon seçimleri; data.yaml
environment/    ortam.json (Python/torch/CUDA/GPU), pip_freeze.txt
experiments/    experiments.csv (deney kayıtları), runs/<run>/ eğitim eğrileri ve args.yaml
results/        01–06 notebook'larının tüm tablo ve görsel çıktıları, veri ayrım manifesti
report/         rapor (DOCX + PDF), rapor şekilleri ve şekil üretim betiği
demo/           gösterim açıklaması
weights/        ağırlık indirme yönergesi (GitHub Releases)
```

## Kurulum ve veri edinme

Tüm notebook'lar **Google Colab (T4 GPU)** için yazılmıştır; dosya yolları tek bir `PROJECT_NAME` değişkeninden türetilir ve Drive'da `MyDrive/BM439_fuzyon_projesi/` altında toplanır. Sabit kişisel yol yoktur.

1. Notebook'u Colab'da açın: *Dosya → Not defterini yükle* veya GitHub sekmesinden bu depoyu seçin. *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*.
2. **Veri:** Udacity Self-Driving Car Dataset, Roboflow düzeltilmiş sürümü (`roboflow-gw7yv/self-driving-car`, sürüm 1, MIT lisansı). Ücretsiz bir Roboflow hesabı açıp API anahtarınızı Colab'da sol menüdeki 🔑 **Secrets** bölümüne `ROBOFLOW_API_KEY` adıyla ekleyin. Anahtar koda yazılmaz.
3. Gerekli paketler her notebook'un ilk hücresinde kurulur (`requirements.txt` ile aynı). Yerelde: `pip install -r requirements.txt`.

## Çalıştırma sırası

| Notebook | İş | GPU |
|---|---|---|
| `01_veri_kesfi` | İndirme, envanter, mükerrer görüntü ve zaman damgası analizi | Gerekmez |
| `02_veri_ayrimi` | Tekilleştirme, 5 sınıf, zaman bloğu + tampon ayrımı, sızıntı ölçümü | Gerekmez |
| `03_sure_olcumu` | 640×400 veri önbelleği, ortam kaydı, eğitim süresi ölçümü | T4 |
| `04_egitim` | `RUN` = `yolov8s_s0` (1,4 sa), `rtdetr-l_s0` (5,9 sa), `yolov8s_s1` (1,2 sa); her biri ayrı çalıştırılır, kesilirse kaldığı yerden devam eder | T4 |
| `05_fuzyon` | Tahminler, doğrulamada füzyon taraması, dondurma, test, ablation, maliyet | T4 |
| `06_hata_analizi` | Bootstrap güven aralıkları, hata türleri, 40 başarısız örnek | Gerekmez |
| `00_sunum` | Sonuçların özeti ve canlı çıkarım (başarılı / başarısız örnek, görsel yükleme) | T4 önerilir |

**Protokol:** En iyi epoch, füzyon stratejisi, IoU eşiği ve güven eşikleri yalnızca doğrulama setinde seçilmiş ve `configs/fuzyon_dondurulmus_secimler.json` dosyasına yazılarak dondurulmuştur; test seti bu dosyadan sonra bir kez değerlendirilmiştir.

**Veri ayrımı:** `results/02_veri_ayrimi/split_manifest.csv` her görüntünün zaman damgasını, sürüşünü, bloğunu ve ayrımını içerir; ayrım bu dosyadan birebir yeniden kurulabilir.

## Tekrarlanabilirlik notları

- Ortam: Python 3.13, PyTorch 2.14.1 + CUDA 13.0, Ultralytics 8.4.225 (bazı oturumlarda 8.4.226), Tesla T4 14,6 GB.
- Tohumlar: veri ayrımı 42; YOLOv8s 0 ve 1; RT-DETR-L 0. `deterministic=True` kullanılmıştır, ancak RT-DETR'ın `grid_sampler` işlemi CUDA'da deterministik değildir; aynı tohumla küçük farklar oluşabilir.
- `results/01_veri_kesfi/boxes_envanter.csv` (40 MB) depoya konmamıştır; `01_veri_kesfi` ile yeniden üretilir.
- Rapor şekilleri: `python report/sekiller_uret.py`.

## Kaynaklar

- Ultralytics YOLOv8 ve RT-DETR (AGPL-3.0): https://github.com/ultralytics/ultralytics
- Y. Zhao ve ark., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024.
- R. Solovyev, W. Wang, T. Gabruseva, "Weighted Boxes Fusion", Image and Vision Computing, 2021 · https://github.com/ZFTurbo/Weighted-Boxes-Fusion
- Roboflow, Self Driving Car Dataset: https://universe.roboflow.com/roboflow-gw7yv/self-driving-car · Udacity: https://github.com/udacity/self-driving-car
- pycocotools (COCO değerlendirmesi)

Tam kaynakça ve yapay zekâ aracı kullanım beyanı raporun 8. bölümündedir. Kod taslakları ve rapor metninin hazırlanmasında Anthropic'in Claude modelinden yararlanılmış; tüm kod öğrenci tarafından çalıştırılıp çıktıları doğrulanmıştır.
