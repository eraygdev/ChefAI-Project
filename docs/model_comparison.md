# ChefAI Model Architecture Comparison: EfficientNetV2-B0 vs. ResNet-50

Controlled, apples-to-apples benchmark on the curated 30-class Turkish food dataset (6,000 images: 1,500 train / 1,500 val / 3,000 test; stratified 25/25/50 split; identical augmentations, MixUp/CutMix, EMA, AdamW + Cosine schedule, AMP on RTX 5070 12GB, and 4-view TTA evaluation). All numbers below are programmatically generated from `models/experiments/efficientnetv2_b0/metrics.json` and `models/experiments/resnet50/metrics.json`.

## 1. Side-by-Side Benchmark Summary

| Metric | EfficientNetV2-B0 (`tf_efficientnetv2_b0.in1k`) | ResNet-50 (`resnet50`) | Delta (EffNetV2 - ResNet50) |
|---|---:|---:|---:|
| **Backbone (`timm`)** | `tf_efficientnetv2_b0.in1k` | `resnet50` | — |
| **Parameters (M)** | `5.90M` (5,897,134) | `23.57M` (23,569,502) | `-17.67M` (4.00× smaller) |
| **Checkpoint Size (MB)** | `22.87 MB` | `90.22 MB` | `-67.35 MB` (3.94× smaller) |
| **Training Duration** | 11m 55s (50 epochs) | 10m 46s (45 epochs, early stop) | +1m 09s |
| **Best Epoch** | `46` / `50` | `33` / `45` | — |
| **Best Val Acc** | **`0.8907`** (89.07%) | `0.8840` (88.40%) | `+0.67 pp` |
| **Test Acc (4-view TTA)** | **`0.8857`** (88.57%) | `0.8807` (88.07%) | `+0.50 pp` |
| **Macro F1** | **`0.8858`** | `0.8809` | `+0.49 pp` |
| **Weighted F1** | **`0.8858`** | `0.8809` | `+0.49 pp` |
| **Macro Precision** | **`0.8886`** | `0.8845` | `+0.41 pp` |
| **Macro Recall** | **`0.8857`** | `0.8807` | `+0.50 pp` |
| **Test Loss (4-view TTA NLL)** | **`0.5644`** | `0.6091` | `-0.0448` (lower is better) |
| **GPU Latency (BS=1, RTX 5070)** | `5.78 ms` | **`3.87 ms`** | `+1.91 ms` (ResNet-50 1.50× faster) |
| **CPU Latency (BS=1, Core Ultra 5 225F)** | **`23.02 ms`** | `91.58 ms` | `-68.56 ms` (EffNetV2 3.98× faster) |

## 2. Per-Class Performance Analysis

### Top-Performing Classes (by F1)
- **EfficientNetV2-B0:** `hamsi_tava` (`0.98`), `patates_kizartmasi` (`0.96`), `midye` (`0.95`), `avokado_tost` (`0.95`), `lahmacun` (`0.95`)
- **ResNet-50:** `midye` (`0.97`), `hamsi_tava` (`0.97`), `patates_kizartmasi` (`0.96`), `simit` (`0.95`), `lahmacun` (`0.94`)

### Hardest Classes (by F1)
- **EfficientNetV2-B0:** `etli_nohut` (`0.70`), `kuru_fasulye` (`0.73`), `mercimek_corbasi` (`0.77`), `borek` (`0.82`), `firin_sebze` (`0.83`)
- **ResNet-50:** `kuru_fasulye` (`0.70`), `etli_nohut` (`0.74`), `mercimek_corbasi` (`0.78`), `borek` (`0.81`), `firin_sebze` (`0.82`)

### Focus on Visually Similar / Hardest Baseline Classes

| Class | EffNetV2-B0 Precision / Recall / F1 | ResNet-50 Precision / Recall / F1 | F1 Delta (EffNetV2 - ResNet50) |
|---|---|---|---|
| `etli_nohut` | `0.72` / `0.68` / **`0.70`** | `0.67` / `0.83` / **`0.74`** | `-0.0401` |
| `kuru_fasulye` | `0.71` / `0.75` / **`0.73`** | `0.74` / `0.66` / **`0.70`** | `+0.0298` |
| `mercimek_corbasi` | `0.81` / `0.73` / **`0.77`** | `0.91` / `0.69` / **`0.78`** | `-0.0157` |

ResNet-50 improved recall and F1 on `etli_nohut` (+0.0401 F1) and slightly edged out `mercimek_corbasi` (+0.0157 F1), whereas EfficientNetV2-B0 retained a clear lead on `kuru_fasulye` (+0.0298 F1). Both architectures exhibit the same primary confusion cluster between stew-style legume dishes (`etli_nohut` vs. `kuru_fasulye`) and soups (`mercimek_corbasi`).

### Largest Per-Class F1 Deltas

**Where EfficientNetV2-B0 clearly outperformed ResNet-50:**

| Class | EffNetV2-B0 F1 | ResNet-50 F1 | Delta |
|---|---:|---:|---:|
| `gozleme` | `0.8912` | `0.8488` | **`+0.0424`** |
| `zeytinyagli_fasulye` | `0.9406` | `0.9045` | **`+0.0361`** |
| `karniyarik` | `0.9149` | `0.8844` | **`+0.0305`** |
| `bulgur_pilavi` | `0.8585` | `0.8283` | **`+0.0302`** |
| `kuru_fasulye` | `0.7282` | `0.6984` | **`+0.0298`** |

**Where ResNet-50 clearly outperformed EfficientNetV2-B0:**

| Class | EffNetV2-B0 F1 | ResNet-50 F1 | Delta |
|---|---:|---:|---:|
| `simit` | `0.9026` | `0.9505` | **`-0.0479`** |
| `etli_nohut` | `0.7010` | `0.7411` | **`-0.0401`** |
| `pankek` | `0.8980` | `0.9360` | **`-0.0380`** |
| `midye` | `0.9510` | `0.9749` | **`-0.0239`** |
| `baklava` | `0.8878` | `0.9072` | **`-0.0194`** |

## 3. Evaluation & Explainability Artifacts

| Backbone | Confusion Matrix | GradCAM Attribution | Metrics JSON |
|---|---|---|---|
| **EfficientNetV2-B0** | [confusion_matrix.png](../models/experiments/efficientnetv2_b0/confusion_matrix.png) | [gradcam_heatmap.png](../models/experiments/efficientnetv2_b0/gradcam_heatmap.png) | [metrics.json](../models/experiments/efficientnetv2_b0/metrics.json) |
| **ResNet-50** | [confusion_matrix.png](../models/experiments/resnet50/confusion_matrix.png) | [gradcam_heatmap.png](../models/experiments/resnet50/gradcam_heatmap.png) | [metrics.json](../models/experiments/resnet50/metrics.json) |

## 4. Production Model Recommendation

**Recommended Production Champion: `tf_efficientnetv2_b0.in1k` (EfficientNetV2-B0)**

- **Higher Predictive Accuracy & Better Calibration:** Outperforms ResNet-50 across every aggregate accuracy metric on the 3,000-image test set — `88.57%` vs. `88.07%` Test Acc (`+0.50 pp`), `0.8858` vs. `0.8809` Macro F1 (`+0.49 pp`), and lower test NLL loss (`0.5644` vs. `0.6091`).
- **3.98× Faster CPU-Only Production Inference:** Because the production FastAPI Docker container (`docker/Dockerfile`) serves on CPU, single-image latency is decisive: EfficientNetV2-B0 runs in **`23.02 ms`** (~`43.4` req/s per worker) compared to ResNet-50's `91.58 ms` (~`10.9` req/s).
- **3.94× Smaller Deployment Footprint:** `22.87 MB` (`5.90M` params) vs. `90.22 MB` (`23.57M` params), reducing container cold-start time, memory pressure, and artifact storage.
- **When ResNet-50 Would Be Considered:** Only on GPU-backed low-batch serving where its `3.87 ms` GPU latency beats EfficientNetV2-B0's `5.78 ms`, or as a complementary model in a future multi-backbone ensemble (e.g., to boost `etli_nohut`, `pankek`, and `simit`).
