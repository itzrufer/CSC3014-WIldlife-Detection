# Detection of Wildlife for Conservation Monitoring

Detects animals in camera-trap images and videos and reports a **bounding box**, **species** (99 classes) and **confidence** for each one.

**Authors:** Nur Irin Syazwina Binti Mohd Sobri, Ching Tzai Shuen Phyllis (Computer Vision coursework)

The project:

1. Converts the SA-FARI video annotations to YOLO format and thins out near-duplicate frames.
2. Trains a **YOLOv8n baseline** and a **YOLO11s** model with transfer learning from pretrained weights.
3. Tests **CLAHE** low-light enhancement (OpenCV) in front of the trained YOLOv8n model.
4. Compares both pipelines on **low-light, occluded and cluttered** image sets, with error analysis.
5. Packages a **final pipeline** that handles bad input files without crashing.

## Contents

1. [Repository contents](#1-repository-contents)
2. [Requirements](#2-requirements)
3. [How to run](#3-how-to-run)
4. [Notebook guide](#4-notebook-guide)
5. [Settings](#5-settings)
6. [Results](#6-results)
7. [Try your own image](#7-try-your-own-image)
8. [Method](#8-method)
9. [Troubleshooting](#9-troubleshooting)
10. [Limitations](#10-limitations)
11. [Acknowledgements](#11-acknowledgements)

## 1. Repository contents

```
.
├── CV_latest.ipynb      full pipeline, with saved outputs
├── requirements.txt     Python packages
└── README.md
```

The dataset, trained weights and run folders are not included because of their size. Running the notebook creates:

| Path | Contents |
|---|---|
| `labels/`, `safari.yaml`, `train.txt`, `val.txt` | Converted annotations and image lists |
| `train_sub.txt`, `val_sub.txt`, `safari_fast.yaml` | Subsampled lists used for training |
| `runs/detect/yolov8n_train/`, `runs/detect/yolo11s_train/` | Weights, logs and curves |
| `runs/detect/predict*/` | Videos with detections drawn |
| `challenging_sets/` | Image lists for the three test conditions |
| `outputs/` | Result tables (CSV), graphs, example images, pipeline config |

## 2. Requirements

| Item | What we used |
|---|---|
| Operating system | Windows |
| Python | 3.13 |
| GPU | NVIDIA GeForce RTX 2050, 4 GB |
| RAM | 16 GB |
| PyTorch | 2.11.0 with CUDA 12.8 |
| Ultralytics | 8.4.226 |
| Training time | about 1.5 h (YOLOv8n) and 2.5 h (YOLO11s) |

The notebook also selects Apple MPS or CPU if there is no CUDA GPU, but we only tested it on the GPU above. Internet is needed on the first run to download the pretrained weights.

## 3. How to run

### Step 1: Get the dataset

Download SA-FARI from [Conservation X Labs](https://www.conservationxlabs.com/sa-fari) (licence: CC BY-NC 4.0). Arrange it like this, renaming `sa_fari_train.json` to `train.json` and `sa_fari_test.json` to `validation.json`:

```
safari/                        <- dataset root
├── CV_latest.ipynb
├── annotations/
│   ├── train.json
│   └── validation.json
├── images/
│   ├── training/<video_name>/*.jpg     (6 fps frames)
│   └── validation/<video_name>/*.jpg
└── videos/                    sample .mp4 files for the video test
```

The notebook finds the root automatically, so no path needs editing. Missing frames are skipped and counted, so a partial download still runs.

### Step 2: Create an environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

### Step 3: Install the GPU version of PyTorch

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should end in `True`.

### Step 4: Run the notebook

Open `CV_latest.ipynb` in VS Code (with the Python and Jupyter extensions), select the `.venv` kernel and click **Run All**.

### Optional: run without retraining

If you already have the trained YOLOv8n weights, put them at `runs/detect/yolov8n_train/weights/best.pt`. Run code cells 1 to 3, skip cells 4 and 5 (training), then run cells 6 to 18.

**To retrain**, first delete or rename the old folders in `runs/detect/`. Otherwise the new run is saved as `yolov8n_train2` and the later cells still load the old weights.

## 4. Notebook guide

| Code cell | Purpose |
|---|---|
| 1 | Find the dataset root and select the device |
| 2 | Convert annotations to YOLO labels |
| 3 | Subsample frames (every 3rd training, every 4th validation) |
| 4 | Train the YOLOv8n baseline |
| 5 | Train YOLO11s |
| 6 | Evaluate YOLOv8n on the full validation set and list the worst images |
| 7 | Run YOLOv8n on the sample videos |
| 8 | Load the baseline and build the test pool |
| 9 | CLAHE function and demo |
| 10 | Add CLAHE to the detection pipeline |
| 11 | Build the low-light, occluded and cluttered sets |
| 12 | Run baseline and CLAHE pipelines |
| 13 | Define the evaluation metrics |
| 14 | Comparison tables |
| 15 | Graphs and example detections |
| 16 | Error analysis |
| 17 | Decide whether to use CLAHE |
| 18 | Final pipeline and bad-input demo |

## 5. Settings

| Setting | Value |
|---|---|
| Image size | 480 |
| Epochs / patience | 50 / 20 |
| Batch size | Automatic (20 for YOLOv8n, 10 for YOLO11s on our GPU) |
| YOLOv8n optimiser | SGD, lr 0.01, momentum 0.937, weight decay 0.0005 |
| YOLO11s optimiser | AdamW, lr 0.001, cosine schedule, weight decay 0.0005 |
| Extra YOLO11s augmentation | `hsv_s=0.5`, `hsv_v=0.5`, `mixup=0.1` |
| CLAHE | clip limit 3.0, 8×8 tiles, lightness channel only |
| Confidence threshold | 0.25 (condition tests and final pipeline); 0.5 (full validation and video test); 0.001 (mAP in condition tests) |
| NMS IoU / max detections | 0.7 / 100 |

## 6. Results

### Model comparison (subsampled validation set, 6,347 images)

| Model | Parameters | Precision | Recall | mAP50 | mAP50-95 | Inference time |
|---|---|---|---|---|---|---|
| YOLOv8n (baseline) | 3.16 M | 0.112 | 0.051 | 0.044 | 0.032 | 1.8 ms |
| YOLO11s | 9.45 M | 0.107 | **0.076** | **0.054** | **0.037** | 4.6 ms |

Inference time excludes preprocessing and postprocessing. Parameters are for the fused models.

On the full validation set (24,094 images, confidence 0.5), YOLOv8n scored precision 0.094, recall 0.037, mAP50 0.026 and mAP50-95 0.021.

### YOLOv8n with and without CLAHE (100 images per condition)

| Condition | Pipeline | Precision | Recall | F1 | mAP50 | FPS |
|---|---|---|---|---|---|---|
| Low-light | Baseline | 0.140 | 0.051 | 0.075 | 0.107 | 64 |
| Low-light | CLAHE | 0.115 | 0.051 | 0.071 | 0.106 | 39 |
| Occluded | Baseline | 0.254 | 0.106 | 0.149 | 0.082 | 91 |
| Occluded | CLAHE | 0.278 | 0.088 | 0.134 | 0.047 | 39 |
| Cluttered | Baseline | 0.044 | 0.021 | 0.029 | 0.013 | 92 |
| Cluttered | CLAHE | 0.061 | 0.021 | 0.032 | 0.009 | 36 |

![Baseline and CLAHE comparison](outputs/comparison_graphs.png)

### What the results show

- **YOLO11s detects more animals than YOLOv8n**, but both scores are low.
- **CLAHE did not improve detection.** It reduced wrong-species predictions but missed more animals and was slower.
- **The final pipeline therefore runs YOLOv8n without CLAHE.** YOLO11s was not included in the condition tests or the final pipeline.
- Well-represented species such as gorilla, Baird's tapir, trumpeter and white-nosed coati score far higher than most others, many of which score zero.

## 7. Try your own image

After running the notebook, add a cell:

```python
result = process_image(final_model, final_config, "your_image.jpg")
print(result["status"], result["message"])
for d in result["detections"]:
    print(d["species"], round(d["confidence"], 2), d["box"].round())
```

For a whole folder: `process_folder(final_model, final_config, "my_folder", OUT_DIR / "detections.csv")`.

## 8. Method

1. **Data.** SA-FARI has 11,609 videos and 99 species. Only part of the frames were available to us: 11,704 training and 24,094 validation images with animals, reduced to 3,976 and 6,347 by subsampling.
2. **Training.** Both models start from pretrained weights. Model weights are chosen using the subsampled validation set.
3. **Enhancement.** CLAHE is applied to the lightness channel in LAB colour space before inference, so colours are preserved.
4. **Condition sets.** These are built from 1,500 randomly sampled validation frames that are not in `val_sub.txt`, using simple rules:
   - Low-light: mean brightness below the lower of 70 and the 10th percentile.
   - Occluded: an animal box touches the image border or overlaps another.
   - Cluttered: background edge density (Canny) in the top 20%.
5. **Metrics.** A detection is correct if IoU ≥ 0.5 and the species matches.

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `annotations/train.json not found` | Put the notebook in the dataset root or a folder inside it |
| `torch.cuda.is_available()` is `False` | Reinstall the CUDA build (step 3) and restart the kernel |
| CUDA out of memory | Replace `batch=-1` with a small number such as `8` |
| Training freezes or runs out of RAM | Lower `TRAIN_WORKERS` and `VAL_WORKERS` |
| `best.pt` not found | Check where Ultralytics saved `runs/`; it should be in the dataset root |
| `NameError` after a restart | Run the earlier cells again in order |

## 10. Limitations

- Most of the training frames were not available, and species are heavily imbalanced, so accuracy is too low for unsupervised use.
- The condition test frames come from the validation videos, so some are very similar to frames used to select the weights. There is no separate held-out video set.
- The condition labels come from simple rules, not human annotation.
- Images are resized to 480 px, which loses detail on small or distant animals.
- Each model was trained once.

## 11. Acknowledgements

- **SA-FARI dataset:** Wasmuht et al., [*The SA-FARI Dataset*](https://arxiv.org/abs/2511.15622), Conservation X Labs, Meta and partners (CC BY-NC 4.0).
- **Ultralytics YOLOv8 and YOLO11** (AGPL-3.0) for training and inference.
- **OpenCV** for image processing.
