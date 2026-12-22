# Waste Sorter Interactive

An image classifier that sorts photos of waste into ten categories: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, and trash. The model is small enough to run in the browser, so photos never leave the user's device.

This repository holds the machine learning part: data preparation, training, evaluation, and the exported model. **[Try it live](https://satyamahinsa.my.id/projects/waste-sorter).** The code of the page is in my [portfolio site repository](https://github.com/satyamahinsa/portfolio-website).

## Results

The website model is a MobileNetV3-Large, measured once on 1,841 test photos after every choice was locked.

| Measure | Result |
|---|---:|
| Macro-F1 | 94.60% (95% interval: 93.39% to 95.64%) |
| Accuracy | 95.38% (1,756 correct) |
| Calibration error (ECE), before and after calibration | 0.028 and 0.009 |
| Accuracy when the model is sure (confidence of at least 78%) | 98.53% |

![Confusion matrix of the website model on the test data](results/04_final/confusion_test.png)

## Choosing the model

Three models were trained on the same split. The decision rule was written down before any result was seen.

| Model | Runs | Macro-F1, validation | Macro-F1, test | ONNX size |
|---|---:|---:|---:|---:|
| **MobileNetV3-Large** (chosen) | 3 | 94.84% | 94.99% | 17.1 MB |
| EfficientNet-B0 | 3 | 95.75% | 95.92% | 16.5 MB |
| ConvNeXt-Tiny | 1 | 97.41% | 97.65% | 111.9 MB |

Scores are averages over the runs.

- **The rule:** use MobileNetV3-Large if it trails EfficientNet-B0 by at most 1 point on validation, because it needs about half the compute. The gap was 0.91 points.
- **It was close.** EfficientNet-B0 is probably slightly more accurate, but the rule was not changed afterwards.
- **ConvNeXt-Tiny is a benchmark.** It is too large to download on a web page.

## Data

The photos come from the [Garbage Dataset](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) on Kaggle (version 12, MIT license). They are not in this repository.

- Only the `original` folder is used. The dataset contains every image three times, and mixing the folders would leak training images into the test data.
- The 12,259 photos are split 70/15/15 per class. Near-duplicates always stay in the same split.
- `clothes` has about four times as many photos as `trash`, so training uses class weights and macro-F1 is the main metric.

## Use the model

```sh
pip install -r requirements.txt
```

```python
import json
import numpy as np
import onnxruntime
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

meta = json.load(open("model/model-metadata.json"))
preprocess = v2.Compose([
    v2.Resize(meta["input_size"], antialias=True),
    v2.CenterCrop(meta["input_size"]),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(meta["mean"], meta["std"]),
])
photo = ImageOps.exif_transpose(Image.open("photo.jpg")).convert("RGB")

session = onnxruntime.InferenceSession("model/model.onnx")
logits = session.run(None, {"image": preprocess(photo).numpy()[None]})[0][0] / meta["temperature"]
probabilities = np.exp(logits - logits.max())
probabilities /= probabilities.sum()

best = probabilities.argmax()
sure = probabilities[best] >= meta["threshold"]
print(meta["labels"][best] if sure else "not sure", f"{probabilities[best]:.0%}")
```

## Reproduce the training

The notebooks are written for Kaggle and find the dataset by themselves. Turn on **Internet** for notebooks 02 and 04, which download model weights or packages.

| Notebook | What it does | Add as input |
|---|---|---|
| `01_explore_and_split.ipynb` | Checks the images and makes the split | The dataset |
| `02_train_compare.ipynb` | Trains and compares the models (GPU, about 3 hours on a T4) | The dataset and `stage1_outputs.zip` from notebook 01 |
| `04_evaluate_export.ipynb` | Calibrates, runs the test, and exports to ONNX | The inputs of notebook 02 and its output |

There is no notebook 03. It was reserved for knowledge distillation, which the decision rule did not call for.

## Tests

```sh
python -m unittest discover -s tests
```

The tests check the split for leakage, recompute the model choice, compare the documented numbers with the result files, and run the ONNX model. Tests that need the portfolio site or the 200 private comparison photos are skipped when those are missing.

`tests/slow_notebooks.py` runs all three notebooks on generated images in about 10 minutes. It also needs `pip install nbclient`:

```sh
cd tests
python -m unittest -v slow_notebooks
```

## Repository structure

```text
├── notebooks/    # the three notebooks
├── splits/       # train, validation, and test lists
├── results/      # metrics and charts of every stage
├── model/        # ONNX model, its settings, and its evaluation
├── tests/        # data, model, and notebook tests
└── CLAUDE.md     # detailed project notes and working rules
```

## Limitations

- **Real photos are not measured yet.** The model may have learned the photo style of the dataset instead of the objects. A field test with phone photos is planned.
- **Photos of other things.** The model always picks a category. The confidence threshold sends 82.5% of 1,000 unrelated photos to "not sure"; the rest still get a category.
- **`trash` is the weakest class**, with an F1 of 0.83. It mixes very different objects.
- **One object per photo.** The model does not detect several items.
- **This is not disposal advice.** Recycling rules differ by region.

## License

The code is available under the [MIT License](LICENSE). The dataset has its own MIT license from its author.
