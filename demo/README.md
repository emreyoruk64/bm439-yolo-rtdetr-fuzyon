# Uygulama gösterimi

Gösterim, sınıfta canlı çalıştırılan **`notebooks/00_sunum.ipynb`** ile yapılır (Colab, T4 GPU önerilir):

1. Problem, araştırma sorusu ve hipotez
2. Veri ve sızıntısız ayrım, eğitim ve test sonuçları, bootstrap güven aralıkları
3. **Canlı çıkarım** — her görüntüde YOLOv8s, RT-DETR-L ve iki füzyon yan yana; TP/FP/FN ve süre
   - Başarılı örnek: rastgele 60 kalabalık test görüntüsünden kuralla seçilir
   - Başarısız örnek: hata analizindeki 40 örnekten biri (`BASARISIZ_NO`)
   - İsteğe bağlı: kendi görselini yükleme (`YUKLE = True`)
4. Hata analizi ve sonuç

Notebook eğitim yapmaz; Drive'daki `results/`, `experiments/` ve model ağırlıklarını kullanır.
