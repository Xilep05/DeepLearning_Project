# The PathMNIST dataset

## What it is
PathMNIST is one of the 2D datasets of the MedMNIST collection (Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification", Scientific Data, 2023). It contains RGB image patches of colorectal histology slides stained with hematoxylin and eosin (H&E). The task is multi-class classification into 9 tissue types.

## Origin of the images
PathMNIST is built from two public datasets released by Kather, Halama and Marx (Zenodo, 2018, DOI 10.5281/zenodo.1214456), used in Kather et al., "Predicting survival from colorectal cancer histology slides using deep learning: a retrospective multicenter study", PLOS Medicine, 2019.
- NCT-CRC-HE-100K: 100,000 non-overlapping patches manually extracted from 86 H&E stained slides of formalin-fixed paraffin-embedded (FFPE) tissue, from the NCT Biobank (National Center for Tumor Diseases, Heidelberg) and the pathology archive of the University Medical Center Mannheim (Germany). Original patches are 224x224 pixels at 0.5 microns per pixel and are colour-normalised with Macenko's method.
- CRC-VAL-HE-7K: 7,180 patches from 50 patients with colorectal adenocarcinoma, with no patient overlap with NCT-CRC-HE-100K. It is used as an independent external test set.

## Splits used in MedMNIST
- Train: 89,996 images and validation: 10,004 images. Both come from NCT-CRC-HE-100K (random 9:1 split at the patch level).
- Test: 7,180 images, the whole CRC-VAL-HE-7K set.
The original patches were resized. In this project we use the 64x64 version (MedMNIST+ offers 28, 64, 128 and 224 pixels). The dataset licence is CC BY 4.0.

## The 9 classes (label id: name, abbreviation)
0: adipose (ADI), 1: background (BACK), 2: debris (DEB), 3: lymphocytes (LYM), 4: mucus (MUC), 5: smooth muscle (MUS), 6: normal colon mucosa (NORM), 7: cancer-associated stroma (STR), 8: colorectal adenocarcinoma epithelium (TUM).

## Why the test set is harder
Train and validation come from the same source and the same patients can appear in both, so validation scores are optimistic. The test set comes from different patients and has different class proportions (more adipose, mucus and tumour; less debris, stroma and muscle) and a different appearance for some classes. Scores on the test set measure generalisation to new data.
