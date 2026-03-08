"""Auto-evaluate best model after training. Import and call from audio_train.py."""
from audio_test import main as evaluate
def run(config):  evaluate({"train_conf": config}, use_wandb=True)
