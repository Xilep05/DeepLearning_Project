# Hematoxylin and eosin (H&E) staining

## Principle
H&E is the standard stain in histopathology. Hematoxylin binds to acidic structures, mainly the DNA in cell nuclei, and colours them blue to dark purple. Eosin binds to basic proteins in the cytoplasm and the extracellular matrix (collagen, muscle fibres) and colours them pink to red. Fat dissolves during tissue processing, so adipose cells look like empty white spaces.

## What this means for the images
- Purple and dark areas mean many nuclei: lymphocytes, tumour epithelium, normal glands, debris.
- Pink areas mean cytoplasm and fibres: smooth muscle, stroma.
- Pale, almost white areas mean fat (adipose) or empty glass.
- Mucus looks pale blue-grey to light pink, with a wispy texture and few nuclei.
In PathMNIST the mean pixel values are high for red and blue and lower for green, which is the typical signature of H&E (both dyes absorb green light).

## Stain variation and normalisation
Colours vary between laboratories, scanners and staining protocols. This "domain shift" is one of the main difficulties of computational pathology: a model trained on one centre can fail on images from another. Macenko's method (2009) estimates the hematoxylin and eosin colour vectors of each image and maps them to a reference, which reduces this variation. Colour augmentation during training (random changes in brightness, contrast, saturation and hue) is another common way to make models more robust.
