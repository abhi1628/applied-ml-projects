# Plant Disease Classification

Classify leaf photos as healthy or diseased for three crops (corn, potato, tomato) with a small CNN, and compare three optimizers and two loss functions on it fairly.

Notebook: [plant_disease_classification.ipynb](plant_disease_classification.ipynb)

## Data

1,652 colour images from PlantVillage (Mohanty, Hughes and Salathé, 2016; CC BY-SA 3.0), six classes:

| Class | Images | Leaves |
|---|---|---|
| Corn, common rust | 300 | 300 |
| Corn, healthy | 300 | 160 |
| Potato, early blight | 300 | 75 |
| Potato, healthy | 152 | 38 |
| Tomato, bacterial spot | 300 | 75 |
| Tomato, healthy | 300 | 150 |

`manifest.csv` lists the exact files; `plant_data.py` downloads them (about 30 MB) from the PlantVillage GitHub repository into `data/` on first run. PlantVillage photographs most leaves four times, so the `group` column carries the leaf id from the dataset's leaf map and all splits keep a leaf's photos together. Potato has only 152 healthy images in the whole dataset.

## Approach

- Train / validation / test = 64 / 16 / 20, split by leaf within each class (1,056 / 265 / 331 images).
- Baseline: 512-bin HSV colour histogram with logistic regression.
- CNN: four conv + batch-norm blocks, global average pooling, dropout; 243k parameters, 128×128 input, random flips and rotations. The model rescales raw 0-255 RGB itself.
- Adam (lr 0.001), RMSprop (0.001) and SGD (0.01) × categorical cross-entropy and MSE, each configuration trained from a fresh model with 3 seeds for 12 epochs, cosine learning-rate decay. Ranked on validation; the winner is retrained on train + validation and scored once on test.

## Results

| Optimizer | Loss | Validation accuracy (mean of 3 seeds) | Worst seed |
|---|---|---|---|
| Adam | cross-entropy | 0.994 | 0.985 |
| Adam | MSE | 0.991 | 0.989 |
| RMSprop | cross-entropy | 0.985 | 0.977 |
| RMSprop | MSE | 0.996 | 0.992 |
| SGD | cross-entropy | 0.980 | 0.977 |
| SGD | MSE | 0.923 | 0.879 |

RMSprop + MSE on the test set: **accuracy 0.997, one error in 331 images** (a close-up of a healthy corn leaf called potato early blight). Five of the six configurations are within about one validation image of each other; only plain SGD with MSE is clearly slower to converge at these settings.

![Validation curves](figures/optimizer_loss_curves.png)

The colour-histogram baseline scores **0.997 on the same test set**. PlantVillage photos are taken one leaf at a time on a plain background under similar light, and colour alone separates these classes. The CNN does not beat that, and neither number says anything about photos taken in a field. Treat this project as a study of training methodology, not as evidence of a deployable disease detector.

Splitting by leaf made no measurable difference here (three seeds each: 0.998 leaf split, 0.996 random split), most likely because the four shots of a leaf are rotations that the augmentation already produces.

![Confusion matrix](figures/confusion_matrix.png)

## Changes from the first version

The first version ([`original/`](original/), unchanged) reported 98.89% test accuracy and ranked RMSprop first, Adam last. Its numbers do not support that:

- **One model was reused for all six configurations.** The loop compiled the same `model` six times, so Adam started from random weights and every later configuration continued from the previous one's. The notebook reruns that loop: after one epoch the reused model already scores 0.94-1.00 on validation for RMSprop and SGD, against 0.16-0.46 for a fresh model.
- **The test set was the validation set**, watched during training and while choosing the configuration.
- **Three classes, three crops.** Rust on corn, blight on potato and spot on tomato can be told apart by the crop alone (the colour baseline gets 1.000 on that task). Healthy leaves of each crop were added so the classes differ by disease.
- **Adam's stuck 32.78% was not overfitting.** It is one class predicted for everything. The likely cause is batch-norm moving averages lagging behind the weights: with Keras' default momentum (0.99) and ~30 batches per epoch, an early run of this notebook also sat near chance on validation for ten epochs while training accuracy was over 95%. Momentum 0.9 fixes it.
- Without learning-rate decay validation accuracy swung by up to 40 points between epochs, and a model retrained for a fixed number of epochs scored anywhere from 0.62 to 0.98 on test. Cosine decay made the runs consistent.
- Labels were attached by `listdir()` order to a hard-coded name list, which is not guaranteed to match. Labels now come from the manifest.
- The model had 57.9M parameters (221 MB, over GitHub's 100 MB limit), almost all in one dense layer after `Flatten`. Global average pooling brings it to 243k parameters and a 2 MB file.
- `lr=` no longer works in Keras 3, images were loaded BGR by OpenCV and displayed as RGB, and the README listed data augmentation that the code did not do.

## Use the model

```
python predict.py leaf1.jpg leaf2.jpg
```

prints the predicted class and its probability for each image, using `models/plant_cnn.keras`.

## Run

```
pip install -r ../../requirements.txt tensorflow
jupyter lab plant_disease_classification.ipynb
```

The notebook takes about 50 minutes on a 4-core CPU (18 comparison runs plus the final model and checks). Outputs were produced with TensorFlow 2.22 and Keras 3.16; reruns give slightly different decimals because TensorFlow CPU kernels are not fully deterministic.
