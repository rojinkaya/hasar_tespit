# Hasar Tespiti Demo (xView2) — MobileNetV2 + Fine-tune + Threshold + Gradio

Zip içeriği:
- `main.py` (train + fine-tune + threshold + arayüz)
- `requirements.txt`
- `README.md`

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
