# EmberAlert

Wildfire detection (Fire, Smoke, Ground vehicle) for the Wildfire Detection Hackathon: an Ultralytics YOLO26s
detector compressed to a 5.9 MiB ONNX file with mixed 4-bit / INT8 weights, running on CPU.

## Final model: `models/final/`

| | |
|---|---|
| Architecture | YOLO26s (9.47 M parameters after BN fusion): 66 epochs at 640, then 2 x 18 epochs at 832 |
| File | `models/final/model.onnx`, 5.86 MiB; submission folder 6,155,550 bytes = 5.87 MiB (limit 6 MiB = 6,291,456 bytes) |
| Weights | 4-bit (one fp16 scale per 64 weights) for most layers, INT8 for layers 1-4, 6, 16 and the head; 99.7% counted as INT8 |
| Validation, our held-out split (7,278 images, 44 sources) | mAP@0.50:0.95 **0.4161**, mAP@0.50 0.6665 (FP32 before quantization: 0.4188 / 0.6686) |
| Per class (mAP@0.50:0.95) | Fire 0.329, Smoke 0.351, Ground vehicle 0.569 |
| Public leaderboard | mAP@0.50:0.95 **0.5089**, mAP@0.50 0.7568, 482.8 ms per image on the scoring server |

`models/final.pt` is the PyTorch checkpoint it was exported from. The report calls this model "run B".

## Other models we tried: `models/other/`

Each folder is a complete submission (`model.onnx`, `predict.py`, `infer.json`) and runs the same way as the final
model. mAP@0.50:0.95; validation is our 7,278-image split. Sizes are the whole submission folder in MiB
(2^20 bytes), the unit of the 6 MiB limit.

| Folder | Model | Validation | Public | Size (limit 6 MiB) |
|---|---|---|---|---|
| `models/final/` | **final**: YOLO26s, 832 px, mixed 4-bit / INT8, 18 more epochs at 832 | **0.4161** | **0.5089** | 5.87 MiB |
| `nano_640_int8/` | YOLO26n, 640 px, 3 h of training, calibrated INT8 | 0.341 | 0.379 | 2.85 MiB |
| `small_640_qat4bit/` | YOLO26s, 640 px, 4-bit quantization-aware training for the last 10 of 66 epochs | 0.386 | 0.471 | 5.21 MiB |
| `small_640_mixed/` | the same run's best full-precision epoch, mixed 4-bit / INT8, no QAT | 0.407 | 0.488 | 5.92 MiB |
| `small_832_mixed/` | + 18 epochs at 832 px | 0.4141 | 0.5048 | 5.93 MiB |
| `small_832_run_c/` | the final model + 15 more epochs at 832 with a new sampling seed ("run C") | 0.4175 | 0.5059 | 5.87 MiB |
| `small_832_pseudo_labels/` | + 18 epochs at 832 with pseudo-labelled vehicles ("run A") | 0.4123 | 0.4652* | 5.87 MiB |
| `small_832_average_ab/` | weight average of run A and the final model | 0.4172 | not submitted | 5.87 MiB |

\* submitted with padding-free input; the final model with the same input scored 0.5056.

The last two find cars next to fires that the final model misses (see [Ground vehicle labels](#ground-vehicle-labels)).
The leaderboard's labels share that gap, so run A scores 0.040 lower there. The average keeps most of the
vehicles (cars in 366 of 373 dashcam frames) and scores higher on validation than the final model, all of the gain in
fire (+0.0013) and smoke (+0.0023); we did not submit it because run A showed that our validation split understates
the leaderboard's penalty for those vehicles about 17 times. Use one of them where vehicles near a fire matter.

Run C continues the final model for 15 epochs with a new sampling seed (the two 832 passes before it drew the same
image sequence). It gains 0.0014 on validation, with every class slightly up, but scores 0.003 lower on the
leaderboard: within noise, so the final model stays. Averaging its weights with the final model's gives 0.4149;
averaging runs A, B and C gives 0.4191, the best on validation, but it finds cars in 69 of 373 dashcam frames, so
it likely shares part of run A's leaderboard penalty (not included here). Server latency also varies between
submissions: run C took 568 ms per image against 483 ms for the final model, with the same architecture.

## Demo videos: run A vs the final model on unseen footage

Left: run A (pseudo-labelled vehicles). Right: the final model (run B). Boxes at confidence >= 0.3. Neither clip is
in the training data: no frame has a perceptual-hash match among the dataset's 655k images.

![Dashcam, Fort McMurray wildfire: run A finds the cars in every frame, the final model in none](docs/dashcam_a_vs_b.gif)

Dashcam footage of the Fort McMurray wildfire, 4 May 2016 ("Harrowing Fort McMurray wildfire escape").
Full resolution: [docs/dashcam_a_vs_b.mp4](docs/dashcam_a_vs_b.mp4). Both find fire and smoke in at least 370 of 373
frames; only run A finds the cars (median score 0.87), yet it scores 0.465 on the leaderboard against 0.509.

![Drone, car fire: run A finds the parked cars but scores the fire lower](docs/carfire_a_vs_b.gif)

Drone footage of a car fire, Fairfax County Fire and Rescue (@ffxfirerescue), 1 December 2026.
Full resolution: [docs/carfire_a_vs_b.mp4](docs/carfire_a_vs_b.mp4). Run A finds the cars parked beside the fire
(7.3 per frame against 1.0), but its fire score on the burning car drops from a median of 0.65 to 0.47, and it
boxes the burning car as a vehicle in only 10 of 86 frames. No model here reports a burning car as both fire and
vehicle reliably (see the end of [Ground vehicle labels](#ground-vehicle-labels)).

## Run a model

Needs only `numpy`, `opencv-python` and `onnxruntime`.

```bash
python wildfire/yolo/demo.py --model models/final --images path/to/images --out demo_out
```

draws boxes, class labels and confidences (`--conf 0.25` by default). From Python:

```python
import sys; sys.path.insert(0, "models/final")
import cv2, predict
model = predict.load_model("models/final/model.onnx")
dets = predict.predict(model, cv2.imread("image.jpg")[:, :, ::-1])  # RGB in
# [{"label": "Smoke", "box": [x1, y1, x2, y2], "score": 0.87}, ...]
```

Videos (needs `ffmpeg` on the PATH):

```bash
python wildfire/yolo/video_demo.py clip.mp4 models/final out_b frames_b 0.3                         # one model
python wildfire/yolo/video_demo.py clip.mp4 models/other/small_832_pseudo_labels out_a frames_a 0.3
python wildfire/yolo/compare_video.py clip.mp4 out_a/dets.json out_b/dets.json a_vs_b.mp4 frames_ab \
  --stats carsperframe,fireframes --foot "a note under the two panels"                             # side by side
```

## Reproduce

Commands run from the repository root. Times are for one RTX 5070 Ti (16 GB) and a 16-core CPU. Run names
(`train.name`) are free; ours were longer, the settings are exactly those used.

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
   python wildfire/yolo/train.py --set model.weights=../../yolo26s.pt train.name=s640 \
     train.epochs=66 train.close_mosaic=8 train.time=null "train.qat={bits: 4, group: 64, start_frac: 0.85}" \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
   Its `best.pt` is epoch 56, the last full-precision epoch (`small_640_mixed`): the 4-bit QAT tail (epochs
   57-66, `small_640_qat4bit`) scored lower and is not part of the final model. (Our run started with a 54-epoch
   schedule that an end-time fit raised to 66 after epoch 1, so epoch 1's learning rate differs slightly.)
4. **Stage 2**, 832 px fine-tune (18 epochs, ~4.4 h; `small_832_mixed`):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../runs/yolo/s640/weights/best.pt \
     train.name=s832 train.imgsz=832 train.batch=16 train.epochs=18 train.close_mosaic=3 train.time=null \
     train.lr0=0.003 train.lrf=0.033 train.warmup_epochs=0.5 train.warmup_bias_lr=0.003 \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
5. **Stage 3**, the same schedule restarted for 18 more epochs (~4.6 h; +0.002 validation, +0.004 public):
   ```bash
   python wildfire/yolo/train.py --set model.weights=../../runs/yolo/s832/weights/best.pt \
     train.name=final train.imgsz=832 train.batch=16 train.epochs=18 train.close_mosaic=3 train.time=null \
     train.lr0=0.003 train.lrf=0.033 train.warmup_epochs=0.5 train.warmup_bias_lr=0.003 \
     train.sampling.alpha=0.4 "train.sampling.class_boost={1: 2.0}"
   ```
   Run C (`small_832_run_c`, not the final model) is the same command from `runs/yolo/final/weights/best.pt`
   with `train.name=run_c train.epochs=15 train.seed=1` (~4.4 h).
6. **Export** to the mixed 4-bit / INT8 ONNX submission, scored on the full validation split:
   ```bash
   python wildfire/yolo/export.py --set train.name=final export.imgsz=832 inference.imgsz=832 \
     "export.precision=[int4w]" \
     "export.int4={group: 64, mse: true, keep8_patterns: ['^model\.(1|2|3|4|6|16|23)\.'], target_bytes: 6150000, fp16_rest: true}"
   ```
   writes `submissions/final_832_int4w/` and its zip. `export.rect=true` gives padding-free (rectangular)
   inputs: 20% faster locally and 11% on the scoring server (430 ms), -0.001 on validation, but -0.003 on the
   leaderboard (0.5056), so the final model keeps square input. Running the 832 model at 896 px
   (`export.imgsz=896 inference.imgsz=896`) gives 0.4168 on validation, within noise, for 16% more latency;
   960 px gives 0.4133.
7. Optional: `python wildfire/common/kit_check.py submissions/final_832_int4w.zip` runs the organizers'
   `check_submission.py` (starting kit in `Starting Kit/`, not included) on 500 validation images.

Any config value can be overridden with `--set a.b=value`; defaults are in `wildfire/yolo/config.yaml` and
`wildfire/common/data_config.yaml`.

## Ground vehicle labels

**The gap.** The training data merges fire/smoke datasets and vehicle datasets, and each labels only its own
classes: only 337 of the 678,854 training images label both fire or smoke and a vehicle. A COCO-pretrained
YOLO26s finds a vehicle in about 1 in 20 of the fire/smoke training images (an estimated 20-27k images, from 60
sampled per source), and all of those vehicles are unlabelled. A model trained on these labels learns that a
vehicle beside a fire is background: on the dashcam clip above the final model finds fire and smoke in every
frame but none of the cars (best vehicle score 0.12).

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

**Experiment.** Two runs continue the stage 2 model for 18 epochs with the same schedule: run A on the completed
labels, run B (the control, the final model) on the original labels. mAP@0.50:0.95 of the 4-bit / INT8 exports:

| | Validation | Fire | Smoke | Vehicle | Completed validation (vehicle AP) | Dashcam: frames with a car | Public |
|---|---|---|---|---|---|---|---|
| Stage 2 model (start) | 0.4141 | 0.3299 | 0.3472 | 0.5651 | 0.4093 (0.5508) | 0 / 373 | 0.5048 |
| Run B, control (**final**) | 0.4161 | 0.3288 | 0.3507 | 0.5688 | 0.4114 (0.5548) | 0 / 373 | **0.5089** |
| Run A, pseudo-labels | 0.4123 | 0.3274 | 0.3510 | 0.5584 | **0.4172** (0.5732) | **373 / 373** | 0.4652* |
| Average of A and B | **0.4172** | 0.3301 | 0.3530 | 0.5686 | 0.4158 (0.5644) | 366 / 373 | not submitted |

\* padding-free input; run B with the same input scored 0.5056.

- On the original labels run A loses 0.004, all in the vehicle class: those labels count the newly found
  vehicles as false positives. Fire and smoke are unchanged. On the completed view the order flips.
- On the dashcam clip run A boxes the cars in every frame (2.6 per frame, scores up to 0.89) with the same fire
  and smoke detections. On the drone clip it finds the parked cars but scores the burning car lower as fire.
- **On the leaderboard the pseudo-labels cost 0.040**, about 17 times their cost on our validation split with
  the same padding-free input (-0.002), so the test labels share the gap, and more heavily. Our guess: more fire
  scenes with unlabelled vehicles, and burning vehicles labelled only as fire, where run A adds a vehicle box and
  a weaker fire box. We cannot check this without the test labels.
- **Why a burning car is not both.** Ultralytics' label assigner gives each location one target box, so where a
  vehicle box and a fire box overlap, the two classes compete for the same locations and both scores drop. A fix
  needs labels that mark burning vehicles as both and an assigner that lets a location match both.

We submit run B; run A, or the average of A and B, is the better model for use near roads. Scoring them fairly
needs test labels that include the vehicles, and a human check of the 75k pseudo-labels would also catch the
labeller's misses.

To reproduce run A and the average (after step 4):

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
# step 5 with: train.name=pseudo_labels data_yaml=../../data_pl/yolo/dataset.yaml; export as in step 6
python wildfire/common/evaluate.py --submission submissions/pseudo_labels_832_int4w \
  --coco data_clean/coco/val_completed.json --images data_clean/yolo/images/val --procs 8 --threads 2
python wildfire/yolo/average_weights.py runs/yolo/average_ab/weights/best.pt \
  runs/yolo/pseudo_labels/weights/best.pt runs/yolo/final/weights/best.pt  # then export with train.name=average_ab
```

## Layout

```
models/final/     the final submission (model.onnx, predict.py, infer.json); models/final.pt its checkpoint
models/other/     earlier and alternative submissions (table above)
docs/             demo videos (MP4) and their GIF previews
wildfire/common/  prepare_data.py, data_config.yaml   cleaning + leak-free source-balanced split
                  sources.py                          source of an image, balanced allocation
                  pseudo_label.py, pseudo_dataset.py  vehicle pseudo-labels (COCO YOLO26s -> YOLO26x cascade)
                  qat.py                              4-bit quantization-aware training (straight-through)
                  onnx_tools.py                       INT8 / packed 4-bit weight export, size + INT8 checks
                  evaluate.py, kit_check.py           server-like scoring (pycocotools, 4 x 2 threads)
                  cfg.py                              config loading and --set overrides
wildfire/yolo/    config.yaml, train.py               source-balanced sampler on top of Ultralytics
                  export.py, predict.py, demo.py      ONNX submission, inference, visualization
                  average_weights.py                  weight average of checkpoints from the same start
                  video_demo.py, compare_video.py     video demos, one model and side by side
```

## Notes

- Model size choice: Chetoui and Akhloufi (Université de Moncton), "Fire and Smoke Detection Using Fine-Tuned
  YOLOv8 and YOLOv7 Deep Models", *Fire* 7(4):135, 2024 (doi:10.3390/fire7040135), found the n -> s step the
  largest gain on fire/smoke data. Here YOLO26s at 4-bit beat YOLO26n at INT8 by +0.07 mAP on validation.
- Built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0); the weights derive from
  its COCO-pretrained YOLO26s and, for the pseudo-labels, YOLO26x.
- The demo clips are third-party footage, credited above, included only to illustrate the models.
