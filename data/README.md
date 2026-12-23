# Data

`california_housing.csv`: 20,640 rows, one per California census block group, from the 1990 U.S. Census.

- Origin: R. Kelley Pace and Ronald Barry, "Sparse Spatial Autoregressions", *Statistics and Probability Letters*, 33 (1997) 291-297. Distributed through the StatLib repository and `sklearn.datasets.fetch_california_housing`.
- Licence: U.S. Census data is a work of the U.S. Government and is in the public domain.
- Columns were renamed to snake_case by `hpm/data.py` (`download()`), which rebuilds this file if it is missing.
- Target `median_house_value` is in units of $100,000 and is capped at 5.0 in the source, so the model cannot predict above about $500,000.
