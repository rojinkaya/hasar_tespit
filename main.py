#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""XView2 Building Damage (Binary) — MobileNetV2 + Fine-tune + Threshold + UI (Gradio)

This script mirrors your Kaggle notebook flow in ONE FILE:

1) Dataset paths check
2) Build dataframe from xView2 JSON labels (post_disaster) -> binary label
3) Train/Val split (stratified)
4) tf.data pipeline + tf.image augmentation
5) Train (feature extractor)
6) Fine-tune (unfreeze last N layers)
7) Threshold scan to reduce false alarms (FP)
8) Gradio UI (upload image + threshold slider)

Kaggle:
    python main.py train --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test
    python main.py finetune --model_path /kaggle/working/model.h5 --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test
    python main.py threshold --model_path /kaggle/working/model.h5 --dataset_dir /kaggle/input/xview2-challenge-dataset-train-and-test
    python main.py serve --model_path /kaggle/working/model.h5

Local:
    python main.py train --dataset_dir /path/to/xview2 --out_dir ./out
    python main.py serve --model_path ./out/model.h5

Label rule:
- y=0: all buildings "no-damage" (or no subtype info)
- y=1: otherwise
"""

import os
import json
import glob
import argparse
from dataclasses import dataclass
from typing import Tuple

import numpy as np

import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

try:
    import gradio as gr
except Exception:
    gr = None


@dataclass
class Paths:
    dataset_dir: str
    train_img_dir: str
    train_lbl_dir: str
    test_img_dir: str


def resolve_paths(dataset_dir: str) -> Paths:
    train_img_dir = os.path.join(dataset_dir, "train", "train", "images")
    train_lbl_dir = os.path.join(dataset_dir, "train", "train", "labels")
    test_img_dir = os.path.join(dataset_dir, "test", "test", "images")
    return Paths(dataset_dir, train_img_dir, train_lbl_dir, test_img_dir)


def assert_dataset_ok(p: Paths) -> None:
    def _ok(path): return os.path.exists(path) and os.path.isdir(path)

    if not _ok(p.dataset_dir):
        raise FileNotFoundError(f"dataset_dir not found: {p.dataset_dir}")
    if not _ok(p.train_img_dir):
        raise FileNotFoundError(f"train images dir not found: {p.train_img_dir}")
    if not _ok(p.train_lbl_dir):
        raise FileNotFoundError(f"train labels dir not found: {p.train_lbl_dir}")

    n_imgs = len(glob.glob(os.path.join(p.train_img_dir, "*.png")))
    n_lbls = len(glob.glob(os.path.join(p.train_lbl_dir, "*.json")))
    print("✅ DATASET OK")
    print(f"  - train images: {n_imgs}")
    print(f"  - train labels: {n_lbls}")


def json_to_binary_label(json_path: str) -> int:
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    feats = d.get("features", {}).get("xy", [])
    subtypes = []
    for feat in feats:
        props = feat.get("properties", {})
        subtype = props.get("subtype", None)
        if subtype is not None:
            subtypes.append(str(subtype).lower())

    if len(subtypes) == 0:
        return 0
    if all(st == "no-damage" for st in subtypes):
        return 0
    return 1


def build_arrays(p: Paths, only_post: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    pattern = "*_post_disaster.json" if only_post else "*.json"
    jsons = sorted(glob.glob(os.path.join(p.train_lbl_dir, pattern)))
    if len(jsons) == 0:
        raise FileNotFoundError(f"No label jsons found: {os.path.join(p.train_lbl_dir, pattern)}")

    rows = []
    missing = 0
    for jp in jsons:
        base = os.path.basename(jp).replace(".json", "")
        img_path = os.path.join(p.train_img_dir, base + ".png")
        if not os.path.exists(img_path):
            missing += 1
            continue
        y = json_to_binary_label(jp)
        rows.append((img_path, y))

    if len(rows) == 0:
        raise RuntimeError("No matched (image,label) pairs found. Check folder structure.")

    paths = np.array([r[0] for r in rows], dtype=object)
    ys = np.array([r[1] for r in rows], dtype=np.int32)

    print(f"✅ Pairs: {len(rows)} | missing images: {missing}")
    uniq, cnt = np.unique(ys, return_counts=True)
    print("Label distribution:", {int(k): int(v) for k, v in zip(uniq, cnt)})
    return paths, ys


def split_train_val(paths: np.ndarray, ys: np.ndarray, val_ratio: float, seed: int):
    return train_test_split(
        paths, ys,
        test_size=val_ratio,
        random_state=seed,
        stratify=ys
    )


def decode_resize(path: tf.Tensor, label: tf.Tensor, img_size: int):
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, (img_size, img_size))
    img = tf.cast(img, tf.float32) / 255.0
    label = tf.cast(label, tf.float32)
    return img, label


def augment_tf(img: tf.Tensor, label: tf.Tensor):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.10)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label


def make_ds(paths: np.ndarray, ys: np.ndarray, img_size: int, batch: int, training: bool, seed: int):
    AUTOTUNE = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((paths, ys))
    if training:
        ds = ds.shuffle(2000, seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda pth, y: decode_resize(pth, y, img_size), num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(augment_tf, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch).prefetch(AUTOTUNE)
    return ds


def build_model(img_size: int):
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(img_size, img_size, 3),
        weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="acc"),
            tf.keras.metrics.Precision(name="prec"),
            tf.keras.metrics.Recall(name="rec"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model, base


def finetune_unfreeze_last(base: tf.keras.Model, unfreeze_last: int):
    base.trainable = True
    if unfreeze_last <= 0:
        return
    for layer in base.layers[:-unfreeze_last]:
        layer.trainable = False


def cmd_train(args):
    p = resolve_paths(args.dataset_dir)
    assert_dataset_ok(p)

    paths, ys = build_arrays(p, only_post=True)
    tr_p, va_p, tr_y, va_y = split_train_val(paths, ys, args.val_ratio, args.seed)

    train_ds = make_ds(tr_p, tr_y, args.img_size, args.batch, True, args.seed)
    val_ds = make_ds(va_p, va_y, args.img_size, args.batch, False, args.seed)

    model, _ = build_model(args.img_size)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=1)

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "model.h5")
    model.save(model_path)
    print(f"✅ Model saved: {model_path}")

    y_prob = model.predict(val_ds, verbose=0).ravel()
    y_pred = (y_prob >= args.thr).astype(int)
    print(f"\n--- VAL @ thr={args.thr:.2f} ---")
    print(classification_report(va_y, y_pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(va_y, y_pred))


def cmd_finetune(args):
    p = resolve_paths(args.dataset_dir)
    assert_dataset_ok(p)

    paths, ys = build_arrays(p, only_post=True)
    tr_p, va_p, tr_y, va_y = split_train_val(paths, ys, args.val_ratio, args.seed)

    train_ds = make_ds(tr_p, tr_y, args.img_size, args.batch, True, args.seed)
    val_ds = make_ds(va_p, va_y, args.img_size, args.batch, False, args.seed)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    model = tf.keras.models.load_model(args.model_path)

    backbone = None
    for layer in model.layers:
        if "mobilenetv2" in layer.name.lower():
            backbone = layer
            break
    if backbone is None:
        print("[warn] MobileNetV2 backbone not found by name, fine-tuning whole model (riskier).")
        backbone = model

    finetune_unfreeze_last(backbone, args.unfreeze_last)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="acc"),
            tf.keras.metrics.Precision(name="prec"),
            tf.keras.metrics.Recall(name="rec"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=1)

    out_path = args.out_model_path if args.out_model_path else args.model_path
    model.save(out_path)
    print(f"✅ Fine-tuned model saved: {out_path}")

    y_prob = model.predict(val_ds, verbose=0).ravel()
    y_pred = (y_prob >= args.thr).astype(int)
    print(f"\n--- VAL @ thr={args.thr:.2f} ---")
    print(classification_report(va_y, y_pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(va_y, y_pred))


def cmd_threshold(args):
    p = resolve_paths(args.dataset_dir)
    assert_dataset_ok(p)

    paths, ys = build_arrays(p, only_post=True)
    _, va_p, _, va_y = split_train_val(paths, ys, args.val_ratio, args.seed)
    val_ds = make_ds(va_p, va_y, args.img_size, args.batch, False, args.seed)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    model = tf.keras.models.load_model(args.model_path)
    y_prob = model.predict(val_ds, verbose=0).ravel()

    print("thr\tTN\tFP\tFN\tTP\tprec\trec\tf1\tacc")
    best = None
    for thr in args.thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(va_y, y_pred).ravel()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
        print(f"{thr:.2f}\t{tn}\t{fp}\t{fn}\t{tp}\t{prec:.3f}\t{rec:.3f}\t{f1:.3f}\t{acc:.3f}")

        if rec >= args.min_recall:
            score = (-fp, f1)
            if best is None or score > best["score"]:
                best = {"thr": thr, "fp": fp, "f1": f1, "prec": prec, "rec": rec, "tn": tn, "fn": fn, "tp": tp, "acc": acc, "score": score}

    if best:
        print("\n✅ Suggested threshold (FP minimize, recall>=min_recall):")
        for k in ["thr", "fp", "prec", "rec", "f1", "acc", "tn", "fn", "tp"]:
            v = best[k]
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
    else:
        print("\n[warn] No threshold met min_recall. Try lowering --min_recall or widening --thresholds.")


def preprocess_pil(pil_img, img_size: int) -> np.ndarray:
    img = np.array(pil_img.convert("RGB"))
    img = tf.image.resize(img, (img_size, img_size)).numpy()
    img = img.astype("float32") / 255.0
    return img


def cmd_serve(args):
    if gr is None:
        raise RuntimeError("gradio not installed. Install: pip install gradio")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    model = tf.keras.models.load_model(args.model_path)

    def predict_damage(pil_img, thr):
        x = preprocess_pil(pil_img, args.img_size)
        prob = float(model.predict(np.expand_dims(x, 0), verbose=0).ravel()[0])
        pred = 1 if prob >= float(thr) else 0
        label = "Hasarlı" if pred == 1 else "Hasarsız"
        return label, {"prob": prob, "thr": float(thr)}

    demo = gr.Interface(
        fn=predict_damage,
        inputs=[gr.Image(type="pil"), gr.Slider(0.3, 0.9, value=args.thr, step=0.01)],
        outputs=[gr.Label(), gr.JSON()],
        title="Hasar Tespiti Demo (MobileNetV2 + Fine-tune)"
    )
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--dataset_dir", type=str, default="/kaggle/input/xview2-challenge-dataset-train-and-test")
        sp.add_argument("--out_dir", type=str, default="/kaggle/working")
        sp.add_argument("--img_size", type=int, default=224)
        sp.add_argument("--batch", type=int, default=32)
        sp.add_argument("--val_ratio", type=float, default=0.2)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--thr", type=float, default=0.5)

    sp = sub.add_parser("train")
    add_common(sp)
    sp.add_argument("--epochs", type=int, default=10)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("finetune")
    add_common(sp)
    sp.add_argument("--model_path", type=str, required=True)
    sp.add_argument("--out_model_path", type=str, default="")
    sp.add_argument("--epochs", type=int, default=5)
    sp.add_argument("--unfreeze_last", type=int, default=30)
    sp.add_argument("--lr", type=float, default=1e-5)
    sp.set_defaults(func=cmd_finetune)

    sp = sub.add_parser("threshold")
    add_common(sp)
    sp.add_argument("--model_path", type=str, required=True)
    sp.add_argument("--thresholds", type=float, nargs="+", default=[0.50, 0.55, 0.60, 0.65, 0.70])
    sp.add_argument("--min_recall", type=float, default=0.70)
    sp.set_defaults(func=cmd_threshold)

    sp = sub.add_parser("serve")
    sp.add_argument("--model_path", type=str, required=True)
    sp.add_argument("--img_size", type=int, default=224)
    sp.add_argument("--thr", type=float, default=0.65)
    sp.add_argument("--port", type=int, default=7860)
    sp.add_argument("--share", action="store_true")
    sp.set_defaults(func=cmd_serve)

    return p


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
