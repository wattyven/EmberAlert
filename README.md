# EmberAlert

Wildfire detection (Fire, Smoke, Ground vehicle) for the Wildfire Detection Hackathon: an Ultralytics YOLO26s
detector compressed to a 5.9 MiB ONNX file with mixed 4-bit / INT8 weights, running on CPU.

| Final model | |
|---|---|
| Architecture | YOLO26s (9.47 M parameters after BN fusion), fine-tuned at 832 x 832, then 18 more epochs at 832 |
| File | `models/yolo26s_832_int4w/model.onnx`, 6.14 MB (submission folder 6,155,550 bytes = 5.87 MiB; limit 6 MiB) |
| Weights | 4-bit (one fp16 scale per 64 weights) for most layers, INT8 for layers 1-4, 6, 16 and the head; 99.7% counted as INT8 |
| Validation, our held-out split (7,278 images, 44 sources) | mAP@0.50:0.95 **0.4161**, mAP@0.50 0.6665 (FP32 before quantization: 0.4188 / 0.6686) |
| Per class (mAP@0.50:0.95) | Fire 0.329, Smoke 0.351, Ground vehicle 0.569 |
| Public leaderboard | mAP@0.50:0.95 **0.5089**, mAP@0.50 0.7568, 482.8 ms per image on the scoring server |

`models/yolo26s_832_int4w_pl/` is the same model trained on labels where the missing vehicles were filled in
(see [Ground vehicle labels](#ground-vehicle-labels)). It finds cars next to fires that the final model misses,
but scores lower on the leaderboard (0.465), whose labels share the gap. Use it if vehicles near a fire matter.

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

`models/yolo26s_final.pt` is the PyTorch checkpoint the ONNX file was exported from.

Videos (needs `ffmpeg` on the PATH):

```bash
python wildfire/yolo/video_demo.py clip.mp4 models/yolo26s_832_int4w out_b frames_b 0.3      # boxes on every frame
python wildfire/yolo/video_demo.py clip.mp4 models/yolo26s_832_int4w_pl out_a frames_a 0.3
python wildfire/yolo/compare_video.py clip.mp4 out_a/dets.json out_b/dets.json a_vs_b.mp4 frames_ab \
  --stats carsperframe,fireframes --foot "a note under the two panels"                      # side by side
```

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
4. **Stage 2**, 832 px fine-tune (18 epochs, ~4.4 h; public 0.5048):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../runs/yolo/yolo26s_qat_night/weights/best.pt \
     train.name=yolo26s_ft832 train.imgsz=832 train.batch=16 train.epochs=18 train.close_mosaic=3 train.time=null \
     train.lr0=0.003 train.lrf=0.033 train.warmup_epochs=0.5 train.warmup_bias_lr=0.003 \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
5. **Stage 3**, the same schedule restarted for 18 more epochs (~4.6 h; +0.002 validation, +0.004 public):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../runs/yolo/yolo26s_ft832/weights/best.pt \
     train.name=yolo26s_ft832_ctl train.imgsz=832 train.batch=16 train.epochs=18 train.close_mosaic=3 train.time=null \
     train.lr0=0.003 train.lrf=0.033 train.warmup_epochs=0.5 train.warmup_bias_lr=0.003 \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
6. **Export** to the mixed 4-bit / INT8 ONNX submission, scored on the full validation split:
   ```bash
   python wildfire/yolo/export.py --set train.name=yolo26s_ft832_ctl export.imgsz=832 inference.imgsz=832 \
     "export.precision=[int4w]" \
     "export.int4={group: 64, mse: true, keep8_patterns: ['^model\.(1|2|3|4|6|16|23)\.'], target_bytes: 6150000, fp16_rest: true}"
   ```
   writes `submissions/yolo_yolo26s_ft832_ctl_832_int4w/` and its zip. `export.rect=true` gives padding-free
   (rectangular) inputs: 20% faster locally and 11% on the scoring server (430 ms), -0.001 on validation, but
   -0.003 on the leaderboard (0.5056), so the final model keeps square input.
7. Optional: `python wildfire/common/kit_check.py submissions/yolo_yolo26s_ft832_ctl_832_int4w.zip` runs the
   organizers' `check_submission.py` (starting kit in `Starting Kit/`, not included) on 500 validation images.

Any config value can be overridden with `--set a.b=value`; defaults are in `wildfire/yolo/config.yaml` and
`wildfire/common/data_config.yaml`.

## Ground vehicle labels

**The gap.** The training data merges fire/smoke datasets and vehicle datasets, and each labels only its own
classes: only 337 of the 678,854 training images label both fire or smoke and a vehicle. A COCO-pretrained
YOLO26s finds a vehicle in about 1 in 20 of the fire/smoke training images (an estimated 20-27k images, from 60
sampled per source), and all of those vehicles are unlabelled. A model trained on these labels learns that a
vehicle beside a fire is background. On an unseen dashcam clip of the 2016 Fort McMurray fire the final model
finds fire and smoke in every frame but none of the cars (best vehicle score 0.12).

**Pseudo-labels.** `wildfire/common/pseudo_label.py` fills the gap with a two-model cascade:

- Candidates: the 472,500 train images that have no vehicle label and do not come from one of the 8 vehicle-only
  sources (whose vehicle labels are exhaustive).
- A COCO YOLO26s flags images with a car, motorcycle, bus or truck at confidence >= 0.10. COCO YOLO26x (59 M
  parameters) relabels the flagged images at 640 px and keeps boxes at >= 0.50, as Ground vehicle.
- Result: **75,055 vehicle boxes in 33,554 train images** (7.1% of the candidates, 4.9% of all train images).
  Visual spot checks found them mostly correct. 3,307 of them (4.4%) lie mostly inside a labelled Fire box,
  probably most of them burning vehicles.
- The same cascade adds 452 boxes to 268 of the 5,020 validation images that label fire or smoke but no vehicle:
  a "completed" validation view, used only for scoring. It shares the labeller's biases, so the original labels
  stay the reference; the validation labels used during training are not changed.

**Experiment.** Two runs continue the stage 2 model for 18 epochs with the same schedule; run A on the completed
labels, run B (the control, the final model) on the original labels. mAP@0.50:0.95 of the 4-bit / INT8 exports:

| | Validation | Fire | Smoke | Vehicle | Completed validation (vehicle AP) | Dashcam: frames with a car | Public |
|---|---|---|---|---|---|---|---|
| Stage 2 model (start) | 0.4141 | 0.3299 | 0.3472 | 0.5651 | 0.4093 (0.5508) | 0 / 373 | 0.5048 |
| Run B, control (**final**) | **0.4161** | 0.3288 | 0.3507 | 0.5688 | 0.4114 (0.5548) | 0 / 373 | **0.5089** |
| Run A, pseudo-labels | 0.4123 | 0.3274 | 0.3510 | 0.5584 | **0.4172** (0.5732) | **373 / 373** | 0.4652* |

\* padding-free input; run B with the same input scored 0.5056.

- On the original labels run A loses 0.004, all in the vehicle class: those labels count the newly found
  vehicles as false positives. Fire and smoke are unchanged. On the completed view the order flips.
- On the dashcam clip run A boxes the cars in every frame (2.6 per frame, scores up to 0.89) with the same fire
  and smoke detections.
- On a 2.9 s drone clip of a burning car in a parking lot (Fairfax County Fire and Rescue), run A finds the cars
  parked next to the fire (7.3 per frame against 1.0 for run B), but its fire score on the burning car drops from
  a median of 0.65 to 0.47, and it boxes the burning car as a vehicle in 10 of 86 frames.
- **On the leaderboard the pseudo-labels cost 0.040**, 17 times their cost on our validation split, so the test
  labels share the gap and more heavily. Our guess: more fire scenes with unlabelled vehicles, and burning
  vehicles labelled only as fire, where run A adds a vehicle box and a weaker fire box. We cannot check this
  without the test labels.

We submit run B; run A is the better model for use near roads. Scoring it fairly needs test labels that include
the vehicles, and a human check of the 75k pseudo-labels would also catch the labeller's misses.

Neither video clip is included or used for training: no frame has a perceptual-hash match among the dataset's
655k images.

To reproduce run A (after step 4):

```bash
python -c "from ultralytics import YOLO; YOLO('yolo26x.pt')"              # COCO YOLO26x into the root
for k in 0 1 2 3 4 5 6 7 8 9; do                                          # ~47k images per process
  PL_PART=$k/10 python wildfire/common/pseudo_label.py train data_clean/yolo yolo26s.pt yolo26x.pt pseudo_train.json
done
python wildfire/common/pseudo_label.py merge pseudo_train.json 10
python wildfire/common/pseudo_label.py val data_clean/coco/val.json data_clean/yolo/images/val yolo26s.pt yolo26x.pt \
  data_clean/coco/val_completed.json
python wildfire/common/pseudo_dataset.py skeleton data_clean/yolo data_pl/yolo     # hard links + label copies
python wildfire/common/pseudo_dataset.py apply data_pl/yolo pseudo_train.json
python wildfire/yolo/train.py --cache-only --set data_yaml=../../data_pl/yolo/dataset.yaml
# step 5 with: train.name=yolo26s_ft832_pl data_yaml=../../data_pl/yolo/dataset.yaml; export as in step 6, then
python wildfire/common/evaluate.py --submission submissions/yolo_yolo26s_ft832_pl_832_int4w \
  --coco data_clean/coco/val_completed.json --images data_clean/yolo/images/val --procs 8 --threads 2
```

## Layout

```
wildfire/common/  prepare_data.py, data_config.yaml   cleaning + leak-free source-balanced split
                  sources.py                          source of an image, balanced allocation
                  pseudo_label.py, pseudo_dataset.py  vehicle pseudo-labels (COCO YOLO26s -> YOLO26x cascade)
                  qat.py                              4-bit quantization-aware training (straight-through)
                  onnx_tools.py                       INT8 / packed 4-bit weight export, size + INT8 checks
                  evaluate.py, kit_check.py           server-like scoring (pycocotools, 4 x 2 threads)
                  cfg.py                              config loading and --set overrides
wildfire/yolo/    config.yaml, train.py               source-balanced sampler on top of Ultralytics
                  export.py, predict.py, demo.py      ONNX submission, inference, visualization
                  video_demo.py, compare_video.py     video demos, single model and run A vs run B
models/           final ONNX submission (run B), its PyTorch checkpoint, and run A's ONNX submission
```

## Notes

- Model size choice: Chetoui and Akhloufi (Université de Moncton), "Fire and Smoke Detection Using Fine-Tuned
  YOLOv8 and YOLOv7 Deep Models", *Fire* 7(4):135, 2024 (doi:10.3390/fire7040135), found the n -> s step the
  largest gain on fire/smoke data. Here YOLO26s at 4-bit beat YOLO26n at INT8 by +0.07 mAP on validation.
- Built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0); the weights derive from
  its COCO-pretrained YOLO26s and, for the pseudo-labels, YOLO26x.
