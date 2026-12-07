# Parth's HSI Project — Interview Pitch (Read Aloud)

*Read this straight through. It flows naturally as a spoken answer to "Walk me through your project."*

---

Good morning. My project is on **Hyperspectral Image Classification**.

To give you a quick background: a normal camera captures just 3 broad colors — Red, Green, and Blue. A Hyperspectral sensor is the futuristic version of that. Instead of 3 colors, it captures **100 to 300 precise spectral bands** — many completely invisible to the human eye, like infrared. Different materials on the ground absorb and reflect these slices of light in totally unique ways, creating what we call a **Spectral Fingerprint**.

This technology has massive real-world applications. Agriculture companies scan millions of acres from space to detect invisible crop disease before the leaves even turn brown. Mining companies find buried copper or lithium just by how the bare rock reflects sunlight — no drilling needed. The military uses it to find camouflaged tanks. To an RGB camera, paint and real trees look identical. To a hyperspectral sensor, the spectral fingerprint of paint is completely fake.

---

**The Dataset and the Challenge**

We used the Pavia University dataset — a hyperspectral image captured by the ROSIS sensor flying over the University of Pavia in Italy. The image is 610 by 340 pixels, with **103 spectral bands** per pixel, and 9 material classes to classify: asphalt, meadows, gravel, trees, metal sheets, bare soil, bitumen, bricks, and shadows.

The critical challenge was **extreme data scarcity**. There were about 42,700 total labeled pixels in the dataset. But our project specifically restricted training to only **30 pixels per class — 270 total training samples** — to simulate a real-world scenario where ground-truth data is expensive to collect.

Building a deep model from scratch with 270 samples is impossible. It memorizes those pixels perfectly and fails completely on everything else. We call that overfitting.

---

**Why We Chose This Approach**

We are a team of 4. We did extensive research, reading papers on CNNs, Vision Transformers, Mamba, and CLIP-based models. Each team member implemented a different architecture to compare results. I chose the Vision-Language approach.

Our state-of-the-art benchmark to beat was **MambaHSI**, which achieved 95.80% Overall Accuracy on this exact dataset. Mamba is a new type of AI model — an alternative to Transformers. It reads data sequentially, like a book, and keeps a smart running memory. This lets it process the entire 610x340 image natively, understanding long-range spatial connections — like how a road winds toward a building.

Instead of building from scratch, we leveraged **OpenAI's CLIP** — a Vision-Language model pretrained on 2 billion image-text pairs — and taught it to understand hyperspectral data.

---

**The Architecture — SigLIP-LPFormer**

Our model works in 5 steps.

First, we engineered the input. Instead of feeding 103 raw bands, we created **311 bands** by adding: an L2-normalized view of the same data, 3 vegetation indices (NDVI, SAVI, Iron Oxide), and critically — **102 spectral derivative bands**, which capture how spectral values change from one band to the next, like a chemical gradient.

Second, we group those 311 bands into clusters of 4, 8, and 16 to create 138 spectral tokens, then pass them through 12 Transformer layers initialized from CLIP's weights. The output is a **512-number fingerprint** representing that image patch.

Third, on the text side, for each of the 9 classes we create an almost-blank sentence: 8 blank context tokens followed by the class name — like `[X][X][X][X][X][X][X][X] Asphalt`. During training, the model mathematically figures out the perfect words to fill those blanks. This gives us a 512-number fingerprint for each class description.

Fourth, we compare the image fingerprint against all 9 class fingerprints. The closest match becomes the prediction — like matching a suspect's fingerprint to a database.

Fifth, we train with two loss functions: standard Cross-Entropy for classification, and **SigLIP loss** — which is a Sigmoid function that treats each image-text pair as an independent Yes/No question, more memory-efficient than standard CLIP.

---

**The Results**

Through multiple optimization versions, we progressively improved:

- V6 gave us 87.77%.
- V8 with Test-Time Augmentation and spatial voting reached 93.16%.
- V9, adding vegetation indices, hit 95.04% — close but not enough.

In **Version 10**, we identified the precise gap and closed it with 4 targeted fixes: the spectral derivative bands that gave the model chemical-transition information, fixed self-training that correctly pseudo-labeled high-confidence test pixels, confidence-weighted spatial voting where stronger predictions vote more heavily, and ensembling with previous model logits.

**V10 final result: 96.21% OA — we beat MambaHSI by 0.41%.**

In **Version 11**, we pushed further. We increased the patch size from 15×15 to 21×21, gave the model 10 times more training data per epoch through oversampling, and lowered the self-training confidence threshold to actually generate useful pseudo-labels. The result was that the **raw model alone — without any TTA or voting tricks — hit 95.99% OA**, beating MambaHSI without any post-processing.

---

**Conclusion**

The key insight is this: MambaHSI wins on long-range spatial context because it sees the whole image. Our model wins on spectral richness — by engineering 311 bands and using CLIP's pre-trained knowledge. The spectral derivatives were the breakthrough that separated visually similar classes like asphalt and gravel.

If I were to continue this project, I would build a hybrid architecture — combining CLIP's pre-trained spectral knowledge with a full-image model like Swin Transformer, so we get both the spectral depth and the spatial big-picture simultaneously.

Thank you.
