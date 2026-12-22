# Waste Sorter Interactive

A website that classifies photos of waste into 10 categories and puts them in the matching bin, through two interactive flows. The computer vision model runs directly in the user's browser.

This document has two readers:

- **The project owner**, to learn the project from start to finish.
- **Claude Code**, as working rules for every session. The specific rules are in [section 13](#13-working-rules-for-claude).

**Status (22 December 2026): the real model runs on the website page. MobileNetV3-Large reaches a macro-F1 of 94.60% and an accuracy of 95.38% on the test data. The page was released on 22 December 2026 at [satyamahinsa.my.id/projects/waste-sorter](https://satyamahinsa.my.id/projects/waste-sorter), with a project card on the home page. This repository is on GitHub as [waste-sorter](https://github.com/satyamahinsa/waste-sorter). Remaining: field test, tests on phones and other browsers, and a demo GIF.** Progress is tracked in [section 12](#12-progress-checklist).

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [How the System Works](#2-how-the-system-works)
3. [Dataset](#3-dataset)
4. [Three Models and How to Choose](#4-three-models-and-how-to-choose)
5. [Training](#5-training)
6. [Evaluation](#6-evaluation)
7. [From PyTorch to the Browser](#7-from-pytorch-to-the-browser)
8. [Website and the Two Interactive Flows](#8-website-and-the-two-interactive-flows)
9. [Technology and Folder Structure](#9-technology-and-folder-structure)
10. [Project Stages](#10-project-stages)
11. [Risks and Limitations](#11-risks-and-limitations)
12. [Progress Checklist](#12-progress-checklist)
13. [Working Rules for Claude](#13-working-rules-for-claude)
14. [Glossary](#14-glossary)

---

## 1. Project Overview

### Two Main Flows

**Auto Sort.** The user uploads many images. The model processes them one by one, and each image moves to the bin of its category.

**Throw Mode.** The user uploads one image, pulls it back like a slingshot, sees a dotted trajectory, and throws it at a bin. After it lands, the website shows the full classification result.

### Success Criteria

- Both flows work from start to finish on desktop and phone.
- The model choice is backed by a measured comparison, not preference.
- Predictions in the browser match predictions in Python.
- User images never leave the device.

### Out of Scope

- Detecting several items in one photo. That is object detection, which needs bounding box annotations.
- Login, a database, and image storage.
- Official disposal advice. Recycling rules differ by region.

---

## 2. How the System Works

```text
TRAINING (Kaggle Notebook, sekali di awal)

  Dataset -> Split -> Latih 3 model -> Pilih 1 model -> Ekspor ONNX
                                                            |
                                                            v
WEBSITE (browser pengguna)                        model.onnx + metadata

  Foto -> Preprocessing -> Model ONNX -> Probabilitas -> Keputusan
                        (Web Worker)                         |
                                              +--------------+-------------+
                                              v                            v
                                          Auto Sort                   Throw Mode
```

Only the model file and its metadata connect training and the website, so the website can be developed with mock predictions while the models train.

**Why does the model run in the browser?** It needs no server, static hosting is enough, and privacy is protected. In return, model size and phone speed influence the model choice.

---

## 3. Dataset

Source: [Garbage Dataset on Kaggle](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2), version 12, MIT license, about 1.17 GB.

| Class | Count | Share |
|---|---:|---:|
| clothes | 1,892 | 15.4% |
| glass | 1,736 | 14.2% |
| plastic | 1,597 | 13.0% |
| shoes | 1,449 | 11.8% |
| cardboard | 1,411 | 11.5% |
| paper | 1,336 | 10.9% |
| metal | 930 | 7.6% |
| battery | 756 | 6.2% |
| biological | 699 | 5.7% |
| trash | 453 | 3.7% |
| **Total** | **12,259** | **100%** |

These counts come from the Kaggle file list. The dataset description says 13,348, which does not match its contents.

### Pitfall 1: Every Image Appears Three Times

The dataset has 36,777 files in three folders: `original`, `standardized_256`, and `standardized_384`. All three contain the same file names.

- **Use only the `original` folder.** Combining the folders can put copies of one image in both the training and test data. This is *data leakage*: the score looks high because the model remembers the image.
- The website accepts photos of any size, so `original` also lets training and the browser use the same resize process.

### Pitfall 2: Near-Duplicate Images

Datasets collected from the internet often contain the same photo at another size or compression. Handling:

| Finding | Action |
|---|---|
| Corrupt file | Remove |
| Same pixels, same class | Keep one, remove the copies |
| Same pixels, different class | Remove all, because the label is doubtful |
| Nearly the same (similar *perceptual hash* and thumbnail) | Keep, but they must be in the same split |

Removed images are listed in `results/01_data/excluded.csv`.

### Pitfall 3: Class Imbalance

`clothes` has about 4.2 times as many images as `trash`. Accuracy alone can hide weakness on small classes, so use *class weight* in training and *macro-F1* in evaluation.

### Data Split

| Split | Share | Count | Purpose |
|---|---:|---:|---|
| Train | 70% | 8,578 | Train the models |
| Validation | 15% | 1,840 | Choose the model, hyperparameters, and confidence threshold |
| Test | 15% | 1,841 | Measure the final result |

- The split is made per class (*stratified*) and per group of similar images, with seed 42. It is saved to `splits/*.csv` and committed.
- All three models must use the same split.
- **Do not look at the test data until the final model is chosen.** A score that was used for choosing is no longer honest.

### Data Check Results

Checked on 17 December 2026. Details are in `results/01_data/`.

- All 12,259 images open. There are no corrupt files or pixel-identical copies.
- 27 pairs of near-duplicates form 26 groups. No group is divided between splits.
- One pair with different labels (`cardboard_593` and `glass_139`) was a false match: different objects on a white background. No action needed.
- **The `trash` class is mixed:** toothbrushes, masks, debris, and plastic containers. It is probably often confused with `plastic`.
- **The photo background can be a false clue.** 43% of `metal` and `paper` images are exactly 512 x 384, but no `battery`, `biological`, `clothes`, or `shoes` image is.
  - This points to different photo sources, so the model may recognize the photo style instead of the object.
  - The field test is important to reveal this.
- About 27% of the images have a short side under 224 pixels and must be enlarged.

### Field Test

- Collect at least 10 own photos per class (100 in total) with a phone camera and varied backgrounds and light.
- Do not use this set for training. It measures how far performance drops on real photos.

---

## 4. Three Models and How to Choose

All three use *transfer learning*: a model that already recognizes shapes and textures from ImageNet is retrained for the 10 waste classes.

| | MobileNetV3-Large | EfficientNet-B0 | ConvNeXt-Tiny |
|---|---|---|---|
| **Role** | Light baseline | Main candidate | Accuracy benchmark |
| **`timm` weights** | `mobilenetv3_large_100.ra_in1k` | `efficientnet_b0.ra_in1k` | `convnext_tiny.fb_in22k_ft_in1k` |
| **Original parameters** | 5.5 million | 5.3 million | 28.6 million |
| **Compute** | 0.2 GMAC | 0.4 GMAC | 4.5 GMAC |
| **Estimated ONNX FP32** | ~17 MB | ~16 MB | ~111 MB |
| **Used on the website?** | Possibly | Possibly | No |
| **Strength** | Least compute | Good accuracy for its size | Largest capacity, richer pretraining |
| **Weakness** | More errors on similar classes | About twice the compute of MobileNetV3 | Too large for users to download |

All three use a 224 x 224 input, mean `[0.485, 0.456, 0.406]`, and std `[0.229, 0.224, 0.225]`, so one preprocessing serves all.

ConvNeXt-Tiny uses weights pretrained on ImageNet-22k, so its advantage may come from the architecture or from that data. This is fine for a benchmark, but mention it when reporting results.

### Decision Rules

The rules were set **before** seeing any result, to avoid bias. All figures are macro-F1 on the **validation** data.

```text
Latih MobileNetV3, EfficientNet-B0, dan ConvNeXt-Tiny
                    |
                    v
ConvNeXt unggul lebih dari 3 poin atas EfficientNet-B0?
        |                                |
       YA                              TIDAK
        |                                |
        v                                |
Latih ulang EfficientNet-B0              |
dengan knowledge distillation            |
(pakai jika skornya naik)                |
        |                                |
        +---------------+----------------+
                        v
MobileNetV3 tertinggal paling banyak 1 poin dari EfficientNet-B0?
        |                                |
       YA                              TIDAK
        |                                |
        v                                v
Pakai MobileNetV3                Pakai EfficientNet-B0
```

- **Why 1 point?** With about 1,840 validation images, such a small gap can be random variation. At equal accuracy, speed is worth more.
- **Why 3 points?** Distillation adds time and complexity, so it is only worth it when there is a clear gap to close.

To rule out chance, train MobileNetV3 and EfficientNet-B0 with three seeds (42, 43, 44) and compare the averages. One seed is enough for ConvNeXt-Tiny.

### Decision Results

Decided on 17 December 2026 from `results/02_training/report.json`. All figures are macro-F1 on the validation data.

| Model | Seeds | Macro-F1 | Spread between seeds | Accuracy | F1 `trash` |
|---|---:|---:|---:|---:|---:|
| **MobileNetV3-Large** | 3 | **94.84%** | 0.31 | 95.54% | 85.63% |
| EfficientNet-B0 | 3 | 95.75% | 0.21 | 96.27% | 88.35% |
| ConvNeXt-Tiny | 1 | 97.41% | - | 97.72% | 92.42% |

1. ConvNeXt leads EfficientNet-B0 by 1.65 points (95% interval: 0.83 to 2.40). The limit is 3 points, so **distillation was not done** and notebook 03 was not created.
2. MobileNetV3 trails EfficientNet-B0 by 0.91 points (95% interval: 0.16 to 1.64). The limit is 1 point, so **MobileNetV3-Large is used**, with the weights of seed 43.

Caveats to report:

- The second decision was close. EfficientNet-B0 is probably slightly more accurate, but the rule was not changed after the results were known.
- MobileNetV3 wins on compute, not on file size:
  - Its file is slightly larger (17.1 MB versus 16.5 MB).
  - One photo takes about 31 ms, versus 72 ms for EfficientNet-B0, on the development laptop with the browser runtime (WASM, one thread, Node.js).
  - These times were measured with trial weights and exclude reading the photo.
- **The model is overconfident.** Of 77 errors, 37 have a confidence of at least 90%, so the calibration in Stage 4 matters.
- The most common error is `plastic` predicted as `glass` (13 photos). The weakest class is `trash`.
- Some errors come from doubtful labels, such as `paper_400`, which looks like corrugated cardboard. Labels were not changed, to keep the comparison fair.

### Knowledge Distillation (Only If the Condition Is Met)

ConvNeXt-Tiny is the "teacher" and EfficientNet-B0 the "student". The student learns from the true labels and from the teacher's probabilities. For example, "this is plastic 70%, glass 25%" says more than the label "plastic" alone.

```text
loss = a * CE(murid, label) + (1 - a) * T^2 * KL(guru/T || murid/T)
```

Starting values: `a = 0.5` and `T = 4`.

---

## 5. Training

Training runs in a **Kaggle Notebook** because no NVIDIA GPU was detected on the local computer and the dataset is already there. The local Python (3.10.4) is also older than the latest PyTorch requires (3.11).

Kaggle setup, done by the project owner:

1. Create a notebook with **File > Import Notebook** and choose `notebooks/02_train_compare.ipynb`.
2. Add the dataset `sumn2u/garbage-classification-v2`.
3. Upload `stage1_outputs.zip` as a private dataset. The notebook checks the split fingerprints and stops if they differ.
4. Choose the accelerator **GPU T4 x2** and turn on **Internet**, which is needed to download the pretrained weights.
5. Run it with **Save Version > Save & Run All**, so the browser can be closed.

After the run:

- If the session time is nearly over, the notebook saves its progress and stops. To continue, add that version's output as an input and run it again.
- When everything is finished, download `stage2_outputs.zip` and extract it into the project folder.
- The model weights (`runs/*/best.pt`) stay in the notebook output, because notebooks 03 and 04 use them.

### Preprocessing

| Step | Training | Validation, test, and browser |
|---|---|---|
| 1 | Fix EXIF orientation, convert to RGB | Same |
| 2 | Random resized crop to 224 | Resize the short side to 224, then center crop 224 |
| 3 | Augmentation | None |
| 4 | Normalize with mean and std | Same |

**Why 224 and not 256?** The common recipe resizes to 256 and crops 224, but that loses too much of the photo on this dataset:

| Method | Average visible area | Images losing more than half their area | `trash` only |
|---|---:|---:|---:|
| Resize 256, crop 224 | 59% | 13.5% | 40.6% |
| **Resize 224, crop 224** | **77%** | **2.5%** | **2.2%** |

- Padding the photo to keep it fully visible was deliberately rejected. The padding width follows the photo's shape, which differs between classes, so it could become a false clue.
- Every resize is bilinear with antialiasing, which the browser must reproduce.
- Initial augmentation: horizontal flip, rotation up to 15 degrees, and moderate light and color changes. Do not change colors drastically, because they help distinguish materials.

### Initial Configuration

These values are a starting point, not the result of tuning.

| Setting | Value |
|---|---|
| Phase 1 | 3 epochs, classification layer only, learning rate `1e-3` |
| Phase 2 | At most 25 epochs, whole model, learning rate `1e-4` |
| Optimizer | AdamW, weight decay `1e-2` |
| Learning rate schedule | Cosine |
| Loss | Cross-entropy with class weight |
| Batch size | 64, lowered to 32 if memory runs out |
| Early stopping | Stop if validation macro-F1 does not improve for 5 epochs |
| Dropout and drop path | 0.2 and 0.1 |
| Precision | Mixed precision |

**Why two phases?** The new classification layer starts from random weights. Training all layers at once would send large error signals that can damage the good features the model already has.

Every experiment records its model name, seed, configuration, duration, and metrics in `results/experiments.csv`.

---

## 6. Evaluation

| Measure | Question it answers |
|---|---|
| **Macro-F1** | How good is the model on all classes, without favoring large ones? (main metric) |
| Accuracy | What percentage of the predictions is right? |
| Precision and recall per class | Which classes are often predicted wrongly or missed? |
| Confusion matrix | Which classes are confused with each other? |
| Calibration error (ECE) | When the model is 90% sure, is it right about 90% of the time? |
| Size and latency | Is it comfortable to use in a browser and on a phone? |

- Pairs expected to be confused: plastic and glass, paper and cardboard, and trash with other classes. Check this with the confusion matrix and look at the misclassified images.
- The test data has only 69 `trash` images. One error moves recall by about 1.4 points, so do not draw conclusions from small changes in that class.

### Calibration and "Unsure"

The model always picks one of the 10 classes, even for a photo of a cat. Handling:

1. Apply *temperature scaling* on the validation data to make the confidence more honest.
2. Set the confidence threshold from the validation data and a set of out-of-category photos.
3. If the confidence is below the threshold, put the image in the **Unsure** bin.

This reduces the problem but does not remove it. The model can still be wrong with high confidence.

### Final Results

The test data was opened once, on 17 December 2026, after the model, temperature, and threshold were locked. Details are in `results/04_final/`.

| Measure (1,841 test photos, website model) | Result |
|---|---:|
| Macro-F1 | 94.60% (95% interval: 93.39% to 95.64%) |
| Accuracy | 95.38% (1,756 correct) |
| ECE before and after calibration | 0.028 and 0.009 |
| Accuracy when the model is sure (above the threshold) | 98.53% |

- **Temperature 2.0291 and threshold 78%.** With that threshold, 4.7% of the right answers and 70.6% of the wrong answers in the test data go to Unsure.
- **Out-of-category photos:** 82.5% of 1,000 Imagenette photos go to Unsure; the rest still land in a category bin. Cassette players (47%) and chainsaws (35%) slip through most often.
- **Weakest class:** `trash`, with an F1 of 0.83. Most common error: `plastic` predicted as `glass` (8 photos).
- EfficientNet-B0 and ConvNeXt-Tiny also score higher on the test data, in the same order as on validation. The model choice was not changed because of this.

### Correct Order

1. Choose the model on validation.
2. Lock the choice.
3. Run the test once.
4. Run the field test.

Report the test results of all three models, but do not change the choice because of them.

---

## 7. From PyTorch to the Browser

The final model is exported to **ONNX**, a model format that runs outside PyTorch, and opened in the browser with **ONNX Runtime Web**.

The export has three files:

- `model.onnx`: takes a tensor `[batch, 3, 224, 224]` and returns 10 logits.
- `model-metadata.json`: label order, mean, std, input size, temperature, confidence threshold, and model version.
- `evaluation.json`: overall and per-class test metrics, the most confused class pairs, and the number of test photos. Written by notebook 04.

The website reads its settings and evaluation results from these files. Do not retype the numbers in the website code.

The labels are in alphabetical order:

```json
["battery", "biological", "cardboard", "clothes", "glass", "metal", "paper", "plastic", "shoes", "trash"]
```

### Parity Tests

Small differences in resizing or normalization can lower accuracy without raising an error, so two tests are mandatory:

| Test | Pass condition |
|---|---|
| PyTorch (float64) and ONNX with the same tensor | Largest logit difference below `1e-3` |
| Python and browser with the same 200 validation images | Same top class for at least 99% of the images |

Both passed on 17 December 2026: the largest logit difference was 4.9e-5, and **200 of 200** photos got the same class in Edge. The largest probability difference was 0.018.

- `classifier/resize.ts` reproduces Pillow's bilinear resize with integer arithmetic, so the result is identical pixel for pixel. Do not replace it with `drawImage`, whose result differs slightly.
- Photo color profiles are ignored, as in training.
- Transparent parts of a PNG or WebP get a white background. Python has no reference for this, because all comparison photos are JPEGs.

### Download Size

The WASM runtime file is about 14.8 MB before compression, almost as large as the model. The variant with WebGPU support is about 29 MB. Therefore:

- Start with the WASM-only version (`onnxruntime-web/wasm`). The portfolio site is deployed to Cloudflare, which limits static files to 25 MiB each, so the site itself cannot serve the WebGPU variant. Check this limit again before release.
- The model (17 MB) is downloaded with a progress indicator when the user picks the first photo. Visitors who only browse download nothing.
- The browser caches the model. Its URL contains the model fingerprint, so a new version is always fetched.
- The runtime uses one thread. More threads need special headers that affect the whole site.
- INT8 quantization is optional. MobileNetV3 and EfficientNet can lose accuracy, so measure again before using it.

---

## 8. Website and the Two Interactive Flows

### Layout

- Approved draft: [Waste Sorter Layout canvas](https://claude.ai/artifact/ReFRrubLfhRKEkS2PCWeUj), page "Option A". Website text is in English, like the portfolio site.
- **Choices of the project owner (17 December 2026), already applied:** wheelie-bin shape (page "Bin shapes", option A) and the page order "short story, then play" (page "Page order", option 3). The Throw Mode section and result panel still follow "Option A".
- The website is **one page of the portfolio site** (`satyamahinsa.my.id/projects/waste-sorter`) and follows the pattern of the food calorie estimator project. It reuses the site's navigation, light and dark themes, fonts, and animations.

Page order from top to bottom:

1. Site navigation and the "All projects" link.
2. Intro (`Hero.tsx`): title, short explanation, three headline numbers from `evaluation.json`, the **Start sorting** button, and a picture of bins.
3. Game card (`Sorter.tsx`): the modes **Sort a batch** and **Throw one**, three how-to steps for the chosen mode (`Steps.tsx`), then the stage.
4. The cards "About the project" and "Model results".
5. The section "How it works and where it fails".
6. The site's Contact section.

Reason: visitors first learn what it is for and how good it is, read the instructions right before playing, and can find the full evaluation below.

### Bin Shape

One component draws every bin, `Bin` in `bins.tsx`: body, lid, wheels, and category icon. The 10 category bins are dark blue; Unsure is yellow.

- The lid opens just before the photo arrives. In Auto Sort it closes again.
- `data-rim` marks the rim of the bin. The Auto Sort animation and Throw Mode physics use it, so do not remove it.
- `data-front` marks the front side that covers the photo.

### Shared Rules

- Accepted formats: JPG, PNG, and WebP, at most 10 MB per file.
- Auto Sort accepts at most 50 images per upload.
- A file that cannot be read gets a clear message and does not stop the others.
- The model runs in a **Web Worker**, separate from the interface, so animations do not stutter.
- Users cannot change the model's result. It is only displayed.
- Both modes accept files and photos straight from the camera (`Camera.tsx`), on laptop and phone. Auto Sort can collect several photos before sorting; Throw Mode uses the first photo at once.
- Camera behavior:
  - It only works on HTTPS or localhost.
  - It saves the center square, exactly as shown on screen.
  - It turns off as soon as the dialog closes.
  - If access is denied, offer the user to choose a file instead.

### Flow A: Auto Sort

```text
Unggah -> Antrean -> Prediksi -> Gambar terbang ke wadah -> Ringkasan
```

1. Images appear as small cards in the queue.
2. The worker processes one image at a time.
3. Only the photo flies in an arc to just above the rim, without label or confidence. Predictions first appear in the summary.
4. The photo falls behind the front of the bin. Only once it is fully hidden does the bin bounce, "+1" appear, and the count increase.
5. A summary appears at the end. Bins can be opened, only to view their contents.

There are 11 bins: 10 categories and one **Unsure**. Image animations may overlap so that 50 images do not feel slow, and a skip-animation button is available.

### Flow B: Throw Mode

```text
Unggah -> Prediksi disembunyikan -> Tarik dan bidik -> Lempar -> Mendarat -> Hasil lengkap
```

1. The model predicts in the background. The result is not shown yet.
2. 5 bins appear in random order: the top two predictions and three decoys. Ten bins would be too crowded on a phone.
3. The user pulls the image down. Dots show the first part of the trajectory.
4. The image is released, flies over the rim, and falls into the bin.
5. After landing, an animation shows whether the throw was right or wrong, and the result panel appears below the stage. There are no scores, points, or streaks.

| Throw result | What happens |
|---|---|
| Bin matches the model's answer | The green bin jumps, with a check mark, confetti, and the text "Correct!" |
| Bin differs from the model's answer | The red bin shakes, with a cross and the text "Wrong bin"; the right bin gets a green outline |
| Misses the bins | The result stays hidden and the user throws again |
| Model is unsure | A question mark and the text "Not sure", neither right nor wrong. The result panel names the top two candidates |

"Correct" means the same as the model's answer, because the website does not know what the photo really shows. That is why the text always says "The model says".

#### Result Panel

| Part | Content | Source |
|---|---|---|
| Summary | Top category, confidence, the user's choice, and whether the lead over second place is small | Prediction |
| All categories | Probabilities of the 10 categories, highest first | Prediction |
| Evaluation of that category | Precision, recall, F1, the most confused category, and the number of test photos | `evaluation.json` |
| About this prediction | The 224 x 224 crop the model saw, original photo size, confidence threshold, classification time, model name and version, where the model runs | Prediction and metadata |

- Explain each metric in one plain sentence, because visitors may not know it.
- Distinguish **confidence** (for this photo) from **evaluation** (the average on the test data). A confidence of 71% does not mean an accuracy of 71%.
- Evaluation numbers always come from the evaluation file and are never typed by hand.

#### Court View

The user looks from behind the thrower. The arrangement is the same on desktop and phone.

- **Top:** 5 bins in a row, with empty space above for the peak of the throw.
- **Middle:** a plain floor, without basketball court lines.
- **Bottom center:** the image to throw.
- The image and guide dots shrink with distance to give a sense of depth.
- The target bin is not marked while aiming. The user must estimate it from the dots.
- After landing, the image is visible in the bin and a **Throw again** button is available. The **New photo** button always stays above the court, so its position does not shift.

#### Throw Physics

The pull sets the starting velocity and gravity shapes the curve:

```text
vx = (awal_x - tarik_x) * kekuatan_x
vy = (awal_y - tarik_y) * kekuatan_y

x(t) = awal_x + vx * t
y(t) = awal_y + vy * t + 0.5 * g * t^2
```

On screen the y axis points down, so an upward throw has a negative `vy`.

- The guide dots and the image movement **must use the same function**. Otherwise the image does not follow the dots the user sees.
- Sideways strength scales with the width of the bin row, and upward strength with the court height. This keeps the difficulty similar on phone and desktop.
- Compute positions from time, not frame count, so 60 Hz and 120 Hz screens behave the same.
- The image counts as in only if it is **falling** when it crosses the rim line between the bin's left and right sides. On the way up it passes in front of the bins and does not count.
- The pull direction sets the target bin. A pull that is too weak does not reach the rim; one that is too strong flies far above the screen and lands behind the bins. Both count as a miss.
- The guide dots show only about 60% of the trajectory, to keep some challenge.

### Accessibility

- Throw Mode is playable by keyboard: arrows for direction and strength, Enter to throw.
- With *reduced motion* on, images move at once, without long animations.
- Bins are distinguished by icon and text, not only by color.

---

## 9. Technology and Folder Structure

| Part | Technology | Reason |
|---|---|---|
| Training | PyTorch, timm | All three models are available with the same usage |
| Evaluation | scikit-learn, matplotlib | Standard metrics and charts |
| Model format | ONNX | Connects Python and the browser |
| Web inference | ONNX Runtime Web | Runs ONNX in the browser |
| Website | Next.js, React, TypeScript | Already used by the portfolio site |
| Styling | Tailwind CSS | Already used by the portfolio site |
| Auto Sort animation | Motion | Already used by the site, suits moving elements between positions |
| Throw Mode | Canvas 2D for the guide dots, HTML for the photo and bins | The photo stays reachable by keyboard and screen readers |
| State | React's `useReducer` | Enough for the queue and results, without a new dependency |
| Testing | Vitest, Playwright | Logic tests and browser flow tests |
| Hosting | Cloudflare | Follows the portfolio site's deployment |

- Website versions follow the portfolio site's `package.json`. The only new dependency is `onnxruntime-web`.
- Python versions are in `requirements.txt`.
- The code lives in two repositories. This one holds the machine learning part. The page is in the portfolio site repository.

Contents of this repository:

```text
waste_sorter_interactive/
├── README.md
├── LICENSE                              # MIT
├── CLAUDE.md
├── requirements.txt                     # Python versions
├── pyproject.toml                       # Python line length limit (120) for ruff
├── .gitignore, .gitattributes
├── notebooks/
│   ├── 01_explore_and_split.ipynb
│   ├── 02_train_compare.ipynb
│   └── 04_evaluate_export.ipynb
├── splits/                              # train.csv, val.csv, test.csv
├── results/                             # metrics and charts of each stage, plus experiments.csv
├── model/                               # model.onnx, model-metadata.json, evaluation.json
└── tests/                               # data, model, repository, and notebook tests
```

- `model/` holds the same three files the page uses. When the model changes, update both places.
- `.gitattributes` keeps the line endings of `splits/` and `model/`, because their fingerprints are checked byte for byte.
- `parity/` (200 photos for the parity test) stays on the owner's computer and is not committed.
- The README has no demo GIF yet (Stage 10).

The page is in the portfolio site repository (`portfolio-website`), on the `waste-sorter` branch:

```text
portfolio_website/
├── public/models/waste-sorter/          # model.onnx, model-metadata.json, evaluation.json
├── tests/waste-sorter/                  # page tests, with their own packages
└── src/
    ├── app/projects/waste-sorter/page.tsx
    └── components/waste-sorter/
        ├── Hero.tsx                     # intro with the headline numbers
        ├── Sorter.tsx                   # game card and mode choice
        ├── Steps.tsx                    # how to use each mode
        ├── bins.tsx                     # bin drawing
        ├── Camera.tsx                   # photos straight from the camera
        ├── classifier/                  # worker, resize, model, calibration
        ├── auto-sort/                   # queue, animation, summary
        └── throw/                       # physics, court, result panel
```

### Running the Website

| Goal | Folder | Command |
|---|---|---|
| Open the page at `localhost:3000/projects/waste-sorter` | Portfolio site, `waste-sorter` branch | `npm run dev` |
| Data and model tests | Project folder | `python -m unittest discover -s tests` |
| Notebooks on generated data (about 10 minutes) | `tests/` | `python -m unittest -v slow_notebooks` |
| Logic tests of the page | Portfolio site, `tests/waste-sorter/` | `npm test` |
| Flow tests in Edge (the site must be running) | Portfolio site, `tests/waste-sorter/` | `npm run e2e` |

The page tests need `npm install` in their own folder once, and `PARITY_DIR` set to the `parity/` folder of this repository. Without it, the comparison with Python is skipped.

The Python tests look for the site in `../../portfolio_website`, seen from the project folder. Set the environment variable `SITE_DIR` if the `waste-sorter` branch is checked out somewhere else.

### Replacing the Model

1. Replace all three files in `public/models/waste-sorter/` together. Notebook 04 writes them and `classifier/model.ts` reads them, so no number in the code needs to change.
2. Run `npm test` and `npm run e2e` in `tests/waste-sorter/`, with `PARITY_DIR` set. They check the model fingerprint and repeat the 200-photo comparison with Python.

After the field test, fill in `field` in `evaluation.json` with the number of photos and the number correct. The page then shows it automatically.

Do not commit the dataset, `.pt` checkpoints, field test photos, `kaggle.json`, or the ConvNeXt-Tiny model, which exceeds GitHub's limit of 100 MB per file.

---

## 10. Project Stages

Stages 5 to 7 can run in parallel with training, because they use mock predictions.

### Stage 0: Setup

- **Do:** initialize git, create the folder structure and `.gitignore`.
- **Done when:** the structure exists and git ignores large and secret files.

### Stage 1: Understand and Split the Data

- **Do:** count images, find corrupt files and similar images, view examples of each class, create the split.
- **Notebook:** `notebooks/01_explore_and_split.ipynb`, without GPU. Download `stage1_outputs.zip` and extract it into the project folder.
- **Check by eye:** wrong labels, objects cut off by the center crop, and whether the similar-image pairs are right.
- **Learn:** data leakage, stratified split, class imbalance.
- **Done when:** three CSVs are saved and no image or group of similar images appears in two splits.

### Stage 2: Train the Three Models

- **Do:** test the pipeline on a small part of the data, then train all three models with the same split and configuration.
- **Notebook:** `notebooks/02_train_compare.ipynb`, with GPU. Section 5 explains how to run it.
- **Learn:** transfer learning, fine-tuning, overfitting, learning rate.
- **Done when:** all experiments are recorded and the best checkpoints are saved.

### Stage 3: Compare and Choose

- **Do:** apply the decision rules, distill if the condition is met, lock the choice, then open the test data.
- **Learn:** macro-F1, confusion matrix, knowledge distillation.
- **Done when:** the model choice and its reasons are written down with the numbers.

### Stage 4: Calibrate and Export

- **Do:** temperature scaling, confidence threshold, export of ONNX and `evaluation.json`, PyTorch and ONNX test.
- **Notebook:** `notebooks/04_evaluate_export.ipynb`, on Kaggle because the model weights and dataset are there.
  - Its inputs are those of notebook 02 plus the output of notebook 02.
  - It also opens the test data, after the model choice is locked.
  - Download `stage4_outputs.zip` and extract it into the project folder.
- **EfficientNet-B0 fails the parity test.**
  - On Kaggle's processor (AVX512) the difference is 0.94 to 1.9 at every optimization level. PyTorch float32 itself differs from float64 by 0.56.
  - So ONNX Runtime optimization is not the cause, as first suspected. The weights may be sensitive to rounding, but this is not proven.
  - The website does not use this model. Its test score was computed with PyTorch.
- **Threshold rule:** as high as possible, while at most 5% of the right answers in the validation data go to Unsure. Set before seeing the results.
- **Learn:** calibration, the ONNX format, logits and softmax.
- **Done when:** the model and metadata exist and the first parity test passes.

### Stage 5: Website Foundation

- **Do:** new route in the portfolio site repository, mode choice, upload component, bins, and a mock classifier with the same interface as the real one.
- **Learn:** Web Workers, file validation, state management.
- **Done when:** images can be uploaded and get a mock prediction.

### Stage 6: Auto Sort

- **Do:** queue, animation to the bins, summary.
- **Done when:** 50 images are processed, even when some files are corrupt.

### Stage 7: Throw Mode

- **Do:** court, pull and aim, trajectory dots, physics, landing detection, result panel, keyboard controls.
- **Learn:** projectile motion, animation loops, collision detection.
- **Done when:** the image follows the guide dots and all throw results in section 8 are tested.

### Stage 8: Install the Real Model

- **Do:** replace the mock classifier, match the preprocessing, measure latency on laptop and phone.
- **Done when:** the Python and browser parity test passes and animations stay smooth while the model works.

### Stage 9: Test and Release

- **Do:** test Chrome, Edge, Firefox, Safari, and phones; run the field test; deploy.
- **Done when:** both flows work in the online version and no image is sent over the network.

### Stage 10: Portfolio

- **Do:** README with a demo GIF, comparison table, confusion matrix, reasons for the model choice, and limitations.
- **Done when:** others can understand and run the project from the README alone.

---

## 11. Risks and Limitations

| Risk | Handling |
|---|---|
| Accuracy drops on real photos | Measure with the field test, report it as it is, strengthen augmentation |
| Out-of-category photos | Calibration and the Unsure bin |
| Photos with several objects | Advise users to photograph one object |
| Objects at the edge cut off by the center crop | Already reduced by the 224 resize. The website shows the crop the model saw, so users can retake the photo |
| Model recognizes the background, not the object | Augmentation, field test, and looking at the misclassified images |
| Slow first download | Load when needed, show progress, cache |
| Slow phones | Run one prediction at a time in a Web Worker |
| iPhone HEIC photos cannot be read | Show a message to use JPG or PNG |

---

## 12. Progress Checklist

- [x] Check the dataset structure
- [x] Decide on three models and the decision rules
- [x] Stage 0: Setup
- [x] Choose the website layout (option A, Throw Mode with bins in a row at the top and a result panel)
- [x] Stage 1: Understand and split the data
- [x] Stage 2: Train the three models (7 trainings, 3.1 hours on a Tesla T4)
- [x] Stage 3: Compare and choose
- [x] Stage 4: Calibrate and export
- [x] Stage 5: Website foundation
- [x] Stage 6: Auto Sort (50 files, including 4 corrupt or rejected ones, in about 22 seconds, including the model download on the same computer)
- [x] Stage 7: Throw Mode
- [ ] Stage 8: Install the real model (installed and passes the parity test; phone latency not measured yet)
- [ ] Stage 9: Test and release (released; the field test and tests on phones and other browsers are still open)
- [ ] Stage 10: Portfolio

### Experiment Results

Fill in measured numbers only.

| Model | Macro-F1 val | Macro-F1 test | Macro-F1 field | ONNX size | Laptop latency | Phone latency |
|---|---|---|---|---|---|---|
| **MobileNetV3-Large** (on the website) | 94.84% | 94.99% | - | 17.1 MB | about 100 ms | - |
| EfficientNet-B0 | 95.75% | 95.92% | - | 16.5 MB | - | - |
| ConvNeXt-Tiny | 97.41% | 97.65% | - | 111.9 MB | - | - |

- Validation and test scores are averages over all seeds (one seed for ConvNeXt-Tiny). The website model uses seed 43, with a test score of 94.60%.
- Laptop latency is the median for one photo in Edge, from reading the photo to getting an answer.

---

## 13. Working Rules for Claude

**Communication**

- Explain in Indonesian. Write code, comments, notebook Markdown, variable names, and commits in English.
- The project owner is learning. Briefly explain the reasons behind decisions and any new terms.

**Machine learning**

- Use only the `original` folder.
- Do not change the split after training starts. If it is unavoidable, all models must be retrained.
- Do not use the test data to choose the model, hyperparameters, or confidence threshold.
- Do not change the 1-point and 3-point limits after the results are out.
- Do not make up metrics. Write `-` if something is not measured yet.
- Find the dataset inside `/kaggle/input` with code, because its structure can change.

**Website**

- Do not send user images to a server, including through analytics.
- Do not retype labels, mean, std, the confidence threshold, or evaluation numbers in code. Read them from the exported files.
- Preprocessing changes must be made in both Python and the browser, and the parity tests rerun.
- The guide dots and the throw movement use one shared function.
- Follow the layout draft in section 8. Reuse the portfolio site's components, colors, and fonts; do not create a new style.
- In the portfolio site repository, work on the `waste-sorter` branch, created from `main`. Do not change other pages, including the food calorie estimator, which has its own branch.
- The project card is the `waste-sorter` entry in the site's `src/content/profile.ts`. The page reads its category and year from there.
- A push to the site's `main` updates the live site at once. Push it only after approval.

**Workflow**

- Work on one stage until its "Done when" condition is met, then update the checklist.
- The project owner runs training in their own Kaggle account. Do not ask for tokens or passwords.
- Commit only when asked.
- Add install, development, and test commands to this document once they exist and are proven to work.

---

## 14. Glossary

| Term | Short meaning |
|---|---|
| Augmentation | Artificial variations of training images, such as flips or rotations |
| Backbone | The part of the model that recognizes shapes, colors, and textures |
| Class weight | A weight that makes errors on small classes count more |
| Data leakage | Test data information leaking into training, which makes the score too high |
| Epoch | One pass over all training data |
| Fine-tuning | Retraining an existing model for a new task |
| GMAC | Compute load of one prediction, in billions of operations |
| Inference | Using a trained model to predict |
| Calibration | Adjusting confidence values to match reality |
| Logit | The model's raw score before it becomes a probability |
| Macro-F1 | The average F1 score of all classes, equally weighted |
| Overfitting | The model memorizes the training data but is weak on new data |
| Softmax | The formula that turns logits into probabilities that sum to 100% |
| Transfer learning | Using what a model learned from an earlier task |
