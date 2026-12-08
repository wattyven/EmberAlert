# EmberAlert

Wildfire detection (Fire, Smoke, Ground vehicle) for the Wildfire Detection Hackathon: an Ultralytics YOLO26s
detector compressed to a 5.9 MiB ONNX file with mixed 4-bit / INT8 weights, running on CPU.

| Final model | |
|---|---|
| Architecture | YOLO26s (9.47 M parameters after BN fusion), fine-tuned at 832 x 832 |
| File | `models/yolo26s_832_int4w/model.onnx`, 6.19 MB (submission folder 5.92 MiB; limit 6 MiB) |
| Weights | 4-bit (one fp16 scale per 64 weights) for most layers, INT8 for layers 1-4, 6, 16 and the head; 99.7% counted as INT8 |
| Validation, our held-out split (7,278 images, 44 sources) | mAP@0.50:0.95 **0.4141**, mAP@0.50 0.6608 (FP32 before quantization: 0.4165 / 0.6615) |
| Per class (mAP@0.50:0.95) | Fire 0.330, Smoke 0.347, Ground vehicle 0.565 |
| Public leaderboard | mAP@0.50:0.95 **0.5048**, mAP@0.50 0.7511, 487.8 ms per image on the scoring server |

## Run the model

Needs only `numpy`, `opencv-python` and `onnxruntime`.

```bash
python wildfire/yolo/demo.py --model models/yolo26s_832_int4w --images path/to/images --out demo_out
```

draws boxes, class labels and confidences (`--conf 0.25` by default). From Python:

```python
import sys; sys.path.insert(0, "models/yolo26s_832_int4w")
import cv2, predict
model = predict.load_model("models/yolo26s_832_int4w/model.onnx")
dets = predict.predict(model, cv2.imread("image.jpg")[:, :, ::-1])  # RGB in
# [{"label": "Smoke", "box": [x1, y1, x2, y2], "score": 0.87}, ...]
```

`models/yolo26s_ft832.pt` is the PyTorch checkpoint the ONNX file was exported from.

## Reproduce

Commands run from the repository root. Times are for one RTX 5070 Ti (16 GB) and a 16-core CPU.

1. **Environment**: Python 3.12; install CUDA `torch`/`torchvision` from pytorch.org, then
   `pip install -r requirements.txt`.
2. **Data** (not included): unzip the organizers' `train_val.zip` into `data/`, then
   ```bash
   python wildfire/common/prepare_data.py              # -> data_clean/ (split report: data_clean/split_report.json)
   python wildfire/yolo/train.py --cache-only          # Ultralytics label caches
   python -c "from ultralytics import YOLO; YOLO('yolo26s.pt')"   # COCO-pretrained yolo26s.pt into the root
   ```
   `prepare_data.py` keeps the three scored classes, re-splits by source and scene (about 200 validation
   images per source, no scene or near-duplicate in both splits), drops train images that duplicate a
   validation image or hold more than 150 boxes, shrinks train images to at most 1280 px, converts TIFF to PNG and
   adds grayscale copies of 5% of the train images. No external data.
3. **Stage 1**, 640 px from COCO weights (66 epochs x 100k source-balanced images, ~9.6 h):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../yolo26s.pt train.name=yolo26s_qat_night \
     train.epochs=66 train.close_mosaic=8 train.time=null "train.qat={bits: 4, group: 64, start_frac: 0.85}" \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
   This is the exact run. Its `best.pt` is epoch 56, the last full-precision epoch: the 4-bit QAT tail
   (epochs 57-66) scored lower and is not part of the final model. (Our run started with a 54-epoch schedule
   that an end-time fit raised to 66 after epoch 1, so epoch 1's learning rate differs slightly.)
4. **Stage 2**, 832 px fine-tune (18 epochs, ~4.4 h):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../runs/yolo/yolo26s_qat_night/weights/best.pt \
     train.name=yolo26s_ft832 train.imgsz=832 train.batch=16 train.epochs=18 train.close_mosaic=3 train.time=null \
     train.lr0=0.003 train.lrf=0.033 train.warmup_epochs=0.5 train.warmup_bias_lr=0.003 \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
5. **Export** to the mixed 4-bit / INT8 ONNX submission, scored on the full validation split:
   ```bash
   python wildfire/yolo/export.py --set train.name=yolo26s_ft832 export.imgsz=832 inference.imgsz=832 \
     "export.precision=[int4w]" \
     "export.int4={group: 64, mse: true, keep8_patterns: ['^model\.(1|2|3|4|6|16|23)\.'], target_bytes: 6150000, fp16_rest: true}"
   ```
   writes `submissions/yolo_yolo26s_ft832_832_int4w/` and its zip. Add `export.rect=true` for padding-free
   (rectangular) inputs: same accuracy, about 20% faster on non-square images.
6. Optional: `python wildfire/common/kit_check.py submissions/yolo_yolo26s_ft832_832_int4w.zip` runs the
   organizers' `check_submission.py` (starting kit in `Starting Kit/`, not included) on 500 validation images.

Any config value can be overridden with `--set a.b=value`; defaults are in `wildfire/yolo/config.yaml` and
`wildfire/common/data_config.yaml`.

## Layout

```
wildfire/common/  prepare_data.py, data_config.yaml   cleaning + leak-free source-balanced split
                  sources.py                          source of an image, balanced allocation
                  qat.py                              4-bit quantization-aware training (straight-through)
                  onnx_tools.py                       INT8 / packed 4-bit weight export, size + INT8 checks
                  evaluate.py, kit_check.py           server-like scoring (pycocotools, 4 x 2 threads)
                  cfg.py                              config loading and --set overrides
wildfire/yolo/    config.yaml, train.py               source-balanced sampler on top of Ultralytics
                  export.py, predict.py, demo.py      ONNX submission, inference, visualization
models/           final ONNX submission and its PyTorch checkpoint
```

## Notes

- Model size choice: Chetoui and Akhloufi (Université de Moncton), "Fire and Smoke Detection Using Fine-Tuned
  YOLOv8 and YOLOv7 Deep Models", *Fire* 7(4):135, 2024 (doi:10.3390/fire7040135), found the n -> s step the
  largest gain on fire/smoke data. Here YOLO26s at 4-bit beat YOLO26n at INT8 by +0.07 mAP on validation.
- Built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0); the weights derive from
  its COCO-pretrained YOLO26s.
