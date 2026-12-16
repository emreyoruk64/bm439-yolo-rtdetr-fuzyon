# Model ağırlıkları

Ağırlıklar depo boyutunu büyütmemek için **GitHub Releases** üzerinden paylaşılır (sürüm `v1.0`):

| Dosya | Model | Boyut | Rol |
|---|---|---|---|
| `yolov8s_s0.pt` | YOLOv8s, tohum 0 | 21,5 MB | Temel yöntem |
| `rtdetr-l_s0.pt` | RT-DETR-L, tohum 0 | 63,2 MB | Alternatif yöntem |
| `yolov8s_s1.pt` | YOLOv8s, tohum 1 | 21,5 MB | Ablation (YOLO+YOLO) |

İndirme: https://github.com/emreyoruk64/bm439-yolo-rtdetr-fuzyon/releases/tag/v1.0

`notebooks/00_sunum.ipynb`, ağırlıkları önce Google Drive'daki eğitim klasöründe (`runs/<run>/weights/best.pt`) arar; bulamazsa bu adresten otomatik indirir. Ağırlıklar Ultralytics'in COCO ön eğitimli `yolov8s.pt` ve `rtdetr-l.pt` dosyalarından ince ayarla elde edilmiştir.
