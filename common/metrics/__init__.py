"""Expose Keras metrics for generated samples and synthetic replay evaluation.

FID, KID and GenerativePrecisionRecall compare caller-supplied real/generated
embedding matrices, with independent population sizes and no sample weights.
FID streams sufficient statistics; KID and precision/recall retain bounded
feature populations for explicit single-device evaluation. Feature extraction
and image preprocessing remain the caller's responsibility.

ConditionalLabelConsistency compares intended sparse labels with independent
classifier scores, or calls a supplied classifier in inference mode. TSTR adds
an eager evaluate method that trains a fresh caller-created classifier on
synthetic examples and measures accuracy on held-out real examples. Their
ordinary update_state methods only accumulate accuracy and never train models.

All five classes expose Keras state, reset and configuration interfaces.
Importing this package creates no model, downloads no weights and runs no
evaluation. See each class for shapes, dtypes, sample limits and score meaning.
"""

from common.metrics.conditional_label_consistency import ConditionalLabelConsistency
from common.metrics.fid import FID
from common.metrics.generative_precision_recall import GenerativePrecisionRecall
from common.metrics.kid import KID
from common.metrics.tstr import TSTR


__all__ = ["ConditionalLabelConsistency", "FID", "GenerativePrecisionRecall", "KID", "TSTR"]
