# Data

`wdbc.csv` is the Breast Cancer Wisconsin (Diagnostic) dataset: 569 tumours, 30 numeric
features and a `diagnosis` column (`B` benign, `M` malignant). There are no missing values
and no duplicate rows.

Each feature is computed from a digitised image of a fine needle aspirate of a breast mass.
Ten properties of the cell nuclei are measured, and each appears three times:

| Suffix | Meaning | Example |
|---|---|---|
| `1` | mean over the nuclei in the image | `radius1` |
| `2` | standard error | `radius2` |
| `3` | "worst": mean of the three largest values | `radius3` |

Source: W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository
(1993), <https://doi.org/10.24432/C5DW2B>, licensed under CC BY 4.0. The copy here was exported
from scikit-learn's bundled version with the column names used by `ucimlrepo` (dataset id 17).
The patient ID column is left out because it is not used.

UCI also hosts an older dataset with a similar name, *Breast Cancer Wisconsin (Original)*
(id 15, 699 rows, 9 features). This project does not use it.
