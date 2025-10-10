import pickle
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_training_curves(history_path="../models/training_history.pkl"):
    if not os.path.exists(history_path):
        print(f"❌ Training history file not found at {history_path}")
        return
    with open(history_path, 'rb') as f:
        history = pickle.load(f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(history['accuracy']) + 1)
    ax1.plot(epochs, history['accuracy'], 'b-', label='Train Acc')
    ax1.plot(epochs, history['val_accuracy'], 'r-', label='Val Acc')
    ax1.set_title('Accuracy')
    ax1.legend()
    ax2.plot(epochs, history['loss'], 'b-', label='Train Loss')
    ax2.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax2.set_title('Loss')
    ax2.legend()
    plt.tight_layout()
    plt.savefig("../models/training_curves_presentation.png", dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    plot_training_curves()
