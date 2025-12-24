# Hasar Tespiti Demo 
Bu projede, afet sonrası görüntüler üzerinden hasar tespiti yapmak amacıyla derin öğrenme tabanlı bir görüntü sınıflandırma sistemi geliştirilmiştir. Model, MobileNetV2 mimarisi kullanılarak eğitilmiş ve hasarlı / hasarsız sınıflarını ayırt edecek şekilde fine-tune edilmiştir.
Girdi olarak yüklenen bir görüntü, ön işleme adımlarından (RGB dönüşümü, yeniden boyutlandırma, normalizasyon) geçirilir ve modele verilir. Model, görüntü için hasar olasılığı (probability) üretir. Bu olasılık, kullanıcı tarafından ayarlanabilen bir threshold değeri ile karşılaştırılarak nihai karar oluşturulur. Böylece yanlış alarm oranı kontrol edilebilir.
Uygulama, Gradio tabanlı bir web arayüzü ile sunulmuştur. Kullanıcılar herhangi bir afet sonrası görüntüyü yükleyerek:
Hasar tahmini
Hasar olasılığı
Kullanılan threshold değeri
bilgilerini anlık olarak görüntüleyebilir.


## Kaggle (Notebook içinde)
```bash
python main.py train --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test --out_dir /kaggle/working
python main.py finetune --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test --model_path /kaggle/working/model.h5
python main.py threshold --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test --model_path /kaggle/working/model.h5 --thresholds 0.5 0.55 0.6 0.65 0.7
python main.py serve --model_path /kaggle/working/model.h5 --thr 0.65
```

## Local
```bash
pip install -r requirements.txt
python main.py train --dataset_dir /path/to/xview2 --out_dir ./out
python main.py serve --model_path ./out/model.h5 --thr 0.65
```
