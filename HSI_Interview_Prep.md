# HSI Classification — Interview Prep (Final Version)
*Based on actual results: SigLIP-LPFormer V10 = 96.21% OA | V11 = 95.99% raw*

---

## 🔑 Key Vocabulary (Know These Cold)

- **Pixel:** Smallest unit in an image. Each HSI pixel holds **103 spectral values** (not just 3 like RGB).
- **Patch:** A small square of pixels (15×15 or 21×21) fed into the model, since ViT can't process the full 610×340 image at once.
- **Ground Truth:** Human-verified labels. We only had **30 ground truth pixels per class** = 270 total training pixels.
- **Spatial:** Physical layout — shapes, edges, position (X and Y axes of the image).
- **Spectral:** Hidden depth — the 103 chemical fingerprint values inside one pixel (Z-axis).
- **Spectral Fingerprint / Signature:** The unique pattern of 103 numbers for a material. Like a human fingerprint — asphalt reflects light differently than metal sheets.
- **Semantic Segmentation:** Assigning a class label to *every single pixel* in the image (not just the whole image).
- **Overfitting:** Model memorizes the 270 training pixels perfectly but fails on new data.
- **CLIP (Contrastive Language-Image Pre-training):** OpenAI's model connecting images and text by comparing them. "Contrastive" = learning by matching/not-matching pairs.
- **Transfer Learning:** Using a pre-trained model (CLIP) rather than building from scratch.
- **EMA (Exponential Moving Average):** A technique that averages model weights over time to produce a more stable, better-generalizing model.
- **TTA (Test-Time Augmentation):** At inference, rotate/flip the patch 8 ways and average predictions for better accuracy.
- **OA / AA / Kappa:** Overall Accuracy / Average class Accuracy / Cohen's Kappa (agreement beyond chance).

---

## 1. What is Hyperspectral Imaging?

**The simple version:** "Think of HSI as the futuristic, extended version of a normal RGB camera."

- **Normal camera (RGB):** Captures 3 broad colors — Red, Green, Blue.
- **Hyperspectral sensor:** Captures **100 to 300+ precise spectral bands**, many invisible to the human eye (infrared, near-infrared).

**What is a Spectral Band?**
A very specific slice of light. Where "Red" is a broad bucket, a hyperspectral sensor slices it into dozens of precise micro-colors. Our project's ROSIS sensor recorded exactly **103 bands** (other sensors record 200+).

**Why does it matter?**
Artificial turf and real grass look identical to our eyes — both are just "Green." But across 103 bands, they produce completely different Spectral Fingerprints. We train AI to read those fingerprints to identify materials pixel by pixel.

**Who uses this technology?**
- 🌾 **Agriculture:** Detecting invisible crop disease from space before leaves even turn brown.
- 🔬 **Mining:** Finding copper or lithium in mountains by how bare rock reflects sunlight — no drilling needed.
- 🌍 **NASA/ESA:** Pinpointing invisible river pollution by chemical spectral fingerprints.
- 🚁 **Military:** Camouflage paint looks like real trees to RGB cameras, but its spectral fingerprint is completely different.

---

## 2. The Pavia University Dataset

| Property | Value |
|---|---|
| **Sensor** | ROSIS (airborne) over Pavia University, Italy |
| **Image Size** | 610 × 340 pixels |
| **Spectral Bands** | 103 (originally 115, 12 removed due to noise/water absorption) |
| **Total Labeled Pixels** | ~42,776 |
| **Our Training Limit** | **30 pixels per class = 270 total training pixels** |
| **Test Pixels** | ~42,506 |
| **Target Benchmark** | MambaHSI = **95.80% OA** |

**The 9 Classes:** Asphalt · Meadows · Gravel · Trees · Painted Metal Sheets · Bare Soil · Bitumen · Bricks · Shadows

---

## 3. The Challenge & Our Strategy

**The Core Problem:** 270 training pixels across a 610×340 image = extreme data scarcity. Building a deep model from scratch = instant overfitting.

**Why not use a bigger dataset?**
We tried Cross-Domain Learning — transferring knowledge from a large satellite dataset. It failed because different satellites use different sensors. Another satellite might have 200 bands vs our 103 bands. The spectral fingerprints don't match. Data transfer is practically impossible.

**Our Solution:** Use **OpenAI's CLIP** (ViT-B-32, pretrained on 2 billion image-text pairs). CLIP already understands general visual concepts. We engineered rich spectral features and fine-tuned it for HSI.

**Our Benchmark:** Beat **MambaHSI = 95.80% OA** on PaviaU at 30 samples/class.

---

## 4. The Architecture — SigLIP-LPFormer

### Input Feature Engineering (311 Bands total)
We expanded from 103 raw bands to **311 engineered bands** using 4 channels:

| Channel | Bands | What it captures |
|---|---|---|
| Standard normalized (z-score) | 103 | Absolute spectral values |
| L2-normalized view | 103 | Relative band structure / shape |
| Vegetation indices (NDVI, SAVI, Iron Oxide) | 3 | Vegetation vs soil vs mineral |
| **Spectral derivatives** (band-to-band changes) | 102 | **Key fix in V10 — chemical transition info** |

### How the Model Works

**Step 1 — 311 bands → tokens:**
Group bands into clusters via Multi-Scale Spectral Embedding (groups of 4, 8, and 16 bands simultaneously) → **138 tokens total**.

**Step 2 — Image encoder (ViT):**
Feed 138 tokens through **12 Transformer layers** (weights initialized from CLIP's ViT). Output: a **512-number fingerprint** for that patch.

**Step 3 — Text encoder (Learnable Prompts):**
For each of the 9 classes, create an almost-blank sentence:
`[X][X][X][X][X][X][X][X] Asphalt`
These **8 Context Tokens** are mathematically optimized during training to find the best possible description. Output: a **512-number fingerprint per class**.

**Step 4 — Match & classify:**
Compare image fingerprint vs all 9 class fingerprints → closest match = prediction.

**Step 5 — Two loss functions:**
- **Cross-Entropy:** `L = -log(P_correct_class)` — pushes one correct class to 100%.
- **SigLIP (Sigmoid) Loss:** `P = 1 / (1 + exp(-score))` — treats each image-text pair as an independent Yes/No question. More memory-efficient than CLIP's Softmax which compares everything simultaneously.

---

## 5. Version History

| Version | Key Change | OA Result |
|---|---|---|
| V6 | Multi-scale spectral embedding, 15×15 patch | 87.77% |
| V8 | + TTA + 5×5 spatial voting | 93.16% |
| V9 | + L2 channel + Vegetation indices + 7×7 vote | 95.04% |
| **V10** | + Spectral Derivatives + Fixed Self-Training + Confidence-Weighted 7×7 Vote | **96.21% ✅ Beat MambaHSI!** |
| **V11** | 21×21 patch + 10× data repeat + ST fix → **raw model beats Mamba** | **95.99% raw ✅** |

---

## 6. V10 — The Final Breakthrough (96.21% OA)

**4 targeted fixes to close the 0.76% gap over V9:**

1. **Spectral Derivatives (102 new bands):** Band-to-band rate-of-change. Previously, asphalt and gravel had similar absolute spectral values. Their *change patterns* are very different. This was the key fix.
2. **Fixed Self-Training:** V9's bug searched background pixels for pseudo-labels. V10 correctly scores only test pixels with confidence > 0.995, then pseudo-labels the top-500 per class.
3. **Confidence-Weighted Spatial Voting (7×7):** Neighbors with higher prediction confidence vote more heavily. Cleaner than plain majority vote.
4. **Ensemble:** Average V10 logits with saved V8 logits for additional stability.

**V10 Key Parameters:**
```
Patch size:    15×15
Input bands:   311 (103 std + 103 L2 + 3 veg + 102 deriv)
Epochs:        300 (early stop at 140)
Batch size:    32 (2 GPUs)
EMA decay:     0.998
Label smooth:  0.1
Mixup alpha:   0.4
Spectral noise: 0.05, Band dropout: 10%
Vote window:   7×7 confidence-weighted
```

**Final V10 Results:**
```
Phase 1 (EMA):         93.33%
+ TTA (8 views):       93.79%
+ ConfVote (7×7):      96.21%  ← FINAL
MambaHSI target:       95.80%
Delta:                 +0.41%  ✅ BEAT
```

---

## 7. V11 — Beating Mamba with Raw Model (95.99%)

**Goal:** Win without needing TTA or voting tricks — just a stronger raw model.

**Changes over V10:**

| Parameter | V10 | V11 | Why |
|---|---|---|---|
| Patch size | 15×15 | **21×21** | 96% more spatial context per sample |
| Data repeat | 5× | **10×** | Double the gradient updates per epoch |
| Self-train threshold | 0.995 | **0.90** | 0.995 gave zero pseudo-labels in V10! |
| Dropout | 0.2 | **0.15** | Less regularization needed with 311 bands |
| Epochs | 300 | 200+100 | Phase 1 + Phase 2 (pseudo-label fine-tune) |

**Result:** Phase 1 EMA = **95.99%** — beat MambaHSI with the raw model alone at Epoch 30.

---

## 8. Per-Class Results (V10 Final — 96.21%)

| Class | V9 | V10 | MambaHSI | Δ vs V9 |
|---|---|---|---|---|
| Asphalt | 90.09% | 92.30% | 95% | +2.21% |
| Meadows | 96.57% | **99.25%** | 97% | +2.68% |
| Gravel | 88.40% | 86.71% | 85% | -1.69% |
| Trees | 96.41% | 96.57% | 97% | +0.16% |
| Metal Sheets | 100.00% | **100.00%** | 100% | 0% |
| Bare Soil | 92.70% | 93.34% | 93% | +0.64% |
| Bitumen | 100.00% | 99.00% | 92% | -1.00% |
| Bricks | 97.37% | 93.57% | 96% | -3.80% |
| Shadows | 99.35% | **99.67%** | 99% | +0.32% |
| **OA** | **95.04%** | **96.21%** | **95.80%** | **+1.17%** |
| **AA** | — | **95.60%** | — | — |
| **Kappa** | — | **94.97%** | — | — |

---

## 9. Interview Q&A

**Q: "What is your project about?"**
> "Hyperspectral Image Classification using a Vision-Language model. The goal was to classify every pixel in a satellite image of Pavia University into 9 material classes, using only 30 labeled pixels per class as training data — and to beat the state-of-the-art MambaHSI model at 95.80% accuracy. We achieved **96.21% OA**, beating it."

**Q: "Why use CLIP instead of training from scratch?"**
> "We had only 270 training pixels total. A model trained from scratch with 270 examples would memorize them perfectly and fail completely on new data. CLIP already understood visual concepts from 2 billion images — we just fine-tuned it to understand 103-band hyperspectral data."

**Q: "What is SigLIP? Why not standard CLIP?"**
> "Standard CLIP uses Softmax — it compares an image against all text prompts simultaneously, which is memory-intensive. SigLIP replaces that with a Sigmoid function, treating each image-text pair as an independent Yes/No question: `P = 1 / (1 + exp(-score))`. More memory-efficient and works well for our 9-class setup."

**Q: "What were the spectral derivatives and why did they help?"**
> "We computed the band-to-band differences — how the spectral value *changes* from one wavelength slice to the next. Asphalt and gravel had similar absolute spectral intensities, so the model confused them. But their rate-of-change patterns are different. Adding 102 derivative bands gave the model chemical-transition information that separated these difficult classes."

**Q: "What is self-training and why did V10's version fix V9's bug?"**
> "Self-training (pseudo-labeling) is where a model labels its own unlabeled data based on high-confidence predictions, then retrains on those labels. V9's bug was searching the background pixels for pseudo-labels instead of the test set — finding zero useful samples. V10 correctly scored only test pixels, filtering those with confidence > 0.995, giving real pseudo-labels."

**Q: "What would you do next?"**
> "Build a Hybrid Architecture: combine CLIP's pre-trained spectral knowledge with a full-image model (Swin Transformer or Mamba) that sees the entire 610×340 image at once. The remaining errors are mostly at class boundaries where patch-based models lose spatial context."
