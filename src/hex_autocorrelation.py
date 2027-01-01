"""
Our copy of the autocorrelation in res_analysis/radial_autocor_npz.py (the lab's file, which we do not edit), with one new
option: the distance between two rows of cells.

  row_spacing = sqrt(3) / 2    the default: the true distance between the rows of a hex grid, 0.866 cells
  row_spacing = 1.0            the lab's code, called directly, so the result is identical

What is still not exact with 0.866: every other row also sits half a cell to the right. The option does not correct this.
"""
import numpy as np
import pandas as pd

from constants import HEX_ROW_SPACING
from res_analysis.radial_autocor_npz import analyze_image_autocorrelation as _lab_version
from res_analysis.radial_autocor_npz import autocorrelation_2d


def analyze_image_autocorrelation(im, nbins=100, row_spacing=HEX_ROW_SPACING):
    """In: a field, the number of distance bins, and the distance between two rows in cells.
    Out: the 2D autocorrelation, and a table with bin_centers, n_observations and radial_autocorrelation, as in the lab's code."""
    if row_spacing == 1.0:
        return _lab_version(im, nbins=nbins)
    A = autocorrelation_2d(im)
    rows, cols = A.shape
    width = min(rows, cols) / 2 / nbins                      # the same bin width as the lab's code: 0.5 cells for 100 x 100
    nbins = int(min(rows * row_spacing, cols) / 2 / width)   # stop at the nearest edge, so that every direction is included
    r, c = np.mgrid[:rows, :cols]
    distance = np.hypot((r - rows / 2) * row_spacing, c - cols / 2)
    which = np.ceil(distance / width).astype(int) - 1        # as in the lab's code: low edge < distance <= high edge
    keep = (which >= 0) & (which < nbins)
    count = np.bincount(which[keep], minlength=nbins)
    total = np.bincount(which[keep], weights=A[keep], minlength=nbins)
    mean = np.full(nbins, np.nan)
    np.divide(total, count, out=mean, where=count > 0)
    return A, pd.DataFrame({"bin_centers": (np.arange(nbins) + 0.5) * width, "n_observations": count,
                            "radial_autocorrelation": mean})
