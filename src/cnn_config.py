"""Settings of the 1D CNN control model.

Everything about the data and training comes from src/config.py, so the CNN is
trained exactly like RNN, GRU and LSTM. Only the layer settings are new.
"""

from .config import PACKAGE_ROOT

CHANNELS = 6            # 277 parameters, close to GRU (297) and LSTM (393)
KERNEL_SIZE = 3
DILATIONS = (1, 2, 4)   # each output sees 1 + 2 * (1 + 2 + 4) = 15 days

CNN_CHECKPOINT_PATH = PACKAGE_ROOT / "checkpoints" / "cnn_weights.pt"
PREDICTIONS_DIR = PACKAGE_ROOT / "results" / "predictions"
SEED_PREDICTIONS_DIR = PREDICTIONS_DIR / "seeds"
CNN_RESULTS_DIR = PACKAGE_ROOT / "results" / "cnn"
CNN_DEMO_OUTPUT = PACKAGE_ROOT / "results" / "cnn_demo_predictions.csv"
