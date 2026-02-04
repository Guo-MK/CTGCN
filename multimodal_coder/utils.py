# utils.py
import torch
import matplotlib.pyplot as plt
import os
import pandas as pd

def save_loss_plot(losses, output_dir):
    epochs = range(1, len(losses) + 1)
    train_loss, val_loss = zip(*losses)
    plt.figure()
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "logs", "loss_curve.png"))
    plt.close()

