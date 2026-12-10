from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PACKAGE_ROOT / "checkpoints" / "recurrent_weights.pt"
DEMO_INPUT = PACKAGE_ROOT / "demo" / "sample_returns.csv"
DEMO_OUTPUT = PACKAGE_ROOT / "results" / "demo_predictions.csv"
TRAINING_DATA = PACKAGE_ROOT / "data" / "core_log_returns.csv"

WINDOWS = (30, 60)
SEEDS = (11, 22, 33, 44, 55)
HORIZON_DAYS = 20
HIDDEN_SIZE = 8
LEARNING_RATE = 0.001
BATCH_SIZE = 1024
MAX_EPOCHS = 50
PATIENCE = 5
DATA_START = "2019-01-01"
TRAIN_END = "2022-12-31"
VALIDATION_END = "2023-12-31"
