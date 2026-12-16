# Project results (team findings)

## Exploratory data analysis (notebooks/01_eda.ipynb)
- Train/val class imbalance is moderate (largest/smallest ratio 1.63); the test set is more imbalanced (ratio 3.95). Macro-averaged F1 is therefore the main metric.
- Channel statistics on train (pixels in [0, 1]): mean R/G/B = 0.7405 / 0.5330 / 0.7058, std = 0.1404 / 0.1952 / 0.1388. They are far from ImageNet statistics, so the project normalises with dataset-specific values.
- Data quality: no corrupted or constant image, no exact duplicate inside or between splits. 13 near-blank patches (0.01%) are labelled as tissue classes and are probably annotation noise.
- Mean images per class are uniform: the class information is in colour and texture, not in position, and tissue has no orientation. Flips and 90-degree rotations are therefore valid augmentations.
- Least separated class pairs in pixel space: smooth muscle / stroma, lymphocytes / tumour, debris / normal mucosa, normal mucosa / tumour.

## Traditional machine learning baseline (notebooks/02_baseline.ipynb)
- Hand-crafted features: colour (RGB moments + HSV histograms, 54 values), LBP texture at 2 scales (28), GLCM texture (18). HOG was tested but rejected (orientation-dependent, almost no gain for 4 times more dimensions). Raw 8x8 pixels only reach a macro F1 of 0.50.
- Classifiers compared on validation: logistic regression (0.93), random forest (0.96), gradient boosting (0.98), SVM with RBF kernel (best: C = 100, macro F1 0.984).
- Final model: RBF SVM with Platt calibration. Validation macro F1 0.984; test macro F1 0.748, accuracy 0.774.
- Main test errors: debris predicted as background (46%), adipose predicted as smooth muscle (33%), mucus predicted as tumour (18%). The colour features do not transfer well to the external centre.

## Deep learning classifier (notebooks/03_dl_classifier.ipynb)
- Models compared: a small CNN trained from scratch (3 convolution blocks, global average pooling, dropout), ResNet18 with a frozen ImageNet backbone, and ResNet18 fully fine-tuned.
- Hyperparameters explored on the small CNN: learning rate, batch size, width (base channels), dropout, weight decay. Training uses flips, 90-degree rotations and light colour jitter.
- Best model: ResNet18 fine-tuned (Adam, learning rate 1e-4, batch size 64, with augmentation). Validation macro F1 0.995; test macro F1 0.936, accuracy 0.950.
- The CNN reduces the validation-to-test drop a lot compared with the baseline (test macro F1 0.936 vs 0.748).

## Generative model
A class-conditional variational autoencoder (cVAE) generates 64x64 images of a requested class. Generated images are passed through the classifiers to check whether the requested class is recognised.
