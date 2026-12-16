# Class 1 — Background (BACK)

Background patches contain no useful tissue: empty glass, slide background, out-of-focus areas, dust, ink or other artefacts. In real pipelines this class is used to ignore areas of the slide that should not be analysed.

Appearance in PathMNIST: very heterogeneous. Some patches are uniform dark grey or purple, others are almost white, others contain dark artefacts or scattered fragments. In this project's EDA it was by far the most variable class (about twice the within-class spread of any other class) and its brightness ranged from almost black to almost white.

Possible confusions: debris on the external test set (46% of test debris was predicted as background by the baseline), and adipose for pale patches.
