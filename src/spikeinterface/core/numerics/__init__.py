"""Fast array routines, each computing the same result as a numpy or scipy reference and tested against it."""

from .convolution import OverlapSaveConvolver
from .median import row_median
