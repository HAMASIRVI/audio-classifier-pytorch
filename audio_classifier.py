# -*- coding: utf-8 -*-
"""
PyTorch Audio Classifier: Cat vs. Dog Sounds

This script demonstrates a complete workflow for building a simple audio classifier
using PyTorch and Librosa. It trains a Convolutional Neural Network (CNN) to
distinguish between cat meows and dog barks.

Project Steps:
1.  Setup: Install necessary libraries and configure the Kaggle API.
2.  Data Download: Automatically download and unzip the audio dataset from Kaggle.
3.  Data Exploration & Preprocessing:
    -   Load audio files using librosa.
    -   Convert audio waveforms into Mel Spectrograms (a visual representation of sound).
    -   Visualize the waveform and spectrogram of a sample audio clip.
4.  PyTorch Dataset Creation:
    -   Create a custom Dataset class to handle loading, transforming, and labeling audio data.
    -   Apply transformations to ensure all spectrograms are of a fixed size.
5.  Model Definition:
    -   Build a simple CNN architecture suitable for image-like data (spectrograms).
6.  Training:
    -   Set up the training device (GPU if available, otherwise CPU).
    -   Define the loss function (CrossEntropyLoss) and optimizer (Adam).
    -   Implement a training loop to train the model.
    -   Implement a testing loop to evaluate the model's performance.
7.  Inference:
    -   Create a function to take a single audio file, process it, and make a prediction.
"""

# --- 1. SETUP ---
# Install necessary libraries if you don't have them.
# !pip install torch torchvision torchaudio
# !pip install librosa matplotlib numpy pandas scikit-learn
# !pip install kaggle

import os
import zipfile
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import shutil
import re

# --- Kaggle API Configuration ---
# To download the data, you need a Kaggle account and an API token.
# 1. Go to your Kaggle account page, scroll to the "API" section, and click
#    "Create New API Token". This will download a 'kaggle.json' file.
# 2. Place this 'kaggle.json' file in the expected directory: 'C:\\Users\\<Your-Username>\\.kaggle\\kaggle.json'

# --- 2. DATA DOWNLOAD ---
def download_and_unzip_dataset():
    """
    Downloads the cats and dogs sound dataset from Kaggle and unzips it.
    Includes robust error checking for the download process.
    """
    # --- DATASET FIX ---
    # Using a new, verified audio dataset.
    dataset_slug = 'andradaolteanu/cats-and-dogs-sound-classification'
    # This dataset unzips into a folder named 'cats_and_dogs'.
    dataset_path = './cats_and_dogs' 

    if not os.path.exists(dataset_path):
        print(f"Downloading new dataset '{dataset_slug}' from Kaggle...")
        exit_code = os.system(f"kaggle datasets download -d {dataset_slug} -p . --unzip")

        if exit_code != 0:
            print("\n--- KAGGLE DOWNLOAD FAILED ---")
            print("The command to download data from Kaggle failed (non-zero exit code).")
            print("This can happen for two main reasons:")
            print("1. Your 'kaggle.json' API token is missing or incorrect.")
            print("   - Ensure it's located at 'C:\\Users\\YourUsername\\.kaggle\\kaggle.json'")
            print("2. You have not accepted the rules for this dataset on the Kaggle website.")
            print(f"   - Please visit: https://www.kaggle.com/datasets/{dataset_slug} and accept the rules.")
            return None

        print("Kaggle command executed successfully.")
        
        # Check if the expected folder exists after unzipping
        if not os.path.exists(dataset_path):
            print(f"Error: The expected folder '{dataset_path}' was not found after unzipping.")
            print("Please check the contents of the downloaded zip file.")
            return None

    else:
        print("Dataset folder already exists.")
    return dataset_path


# Execute the download
DATASET_ROOT = download_and_unzip_dataset()

# --- 3. DATA EXPLORATION & PREPROCESSING ---
def visualize_sample(audio_path, class_name):
    """Loads, processes, and visualizes a sample audio file."""
    try:
        y, sr = librosa.load(audio_path)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

        fig, ax = plt.subplots(2, 1, figsize=(10, 8))
        fig.suptitle(f'Visualizations for a {class_name} Sound', fontsize=16)
        librosa.display.waveshow(y, sr=sr, ax=ax[0])
        ax[0].set_title('Waveform')
        img = librosa.display.specshow(mel_spectrogram_db, sr=sr, x_axis='time', y_axis='mel', ax=ax[1])
        ax[1].set_title('Mel Spectrogram (dB)')
        fig.colorbar(img, ax=ax[1], format='%+2.0f dB')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")

# Visualize a sample if the dataset was downloaded
if DATASET_ROOT:
    try:
        all_files_in_root = [f for f in os.listdir(DATASET_ROOT) if f.endswith('.wav')]
        if all_files_in_root:
            sample_file = all_files_in_root[0]
            # Determine class from filename
            sample_class = "Dog" if "dog" in sample_file else "Cat"
            visualize_sample(os.path.join(DATASET_ROOT, sample_file), sample_class)
    except Exception as e:
        print(f"Could not visualize sample files. Please check the directory structure. Error: {e}")


# --- 4. PYTORCH DATASET CREATION ---
class AudioDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.class_map = {"cat": 0, "dog": 1}

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label_str = self.labels[idx]
        label = self.class_map[label_str]
        try:
            y, sr = librosa.load(file_path, sr=None)
            mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
            spectrogram_tensor = torch.tensor(mel_spectrogram_db, dtype=torch.float32).unsqueeze(0)
            if self.transform:
                spectrogram_tensor = self.transform(spectrogram_tensor)
            return spectrogram_tensor, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            print(f"Error loading or processing file {file_path}: {e}")
            return torch.zeros((1, 128, 128)), torch.tensor(0, dtype=torch.long)

fixed_size_transform = transforms.Compose([
    transforms.Resize((128, 128), antialias=True),
])

def prepare_dataloaders(dataset_root, batch_size=32):
    if not dataset_root:
        print("Dataset root not found. Cannot prepare data loaders.")
        return None, None

    all_files = []
    all_labels = []
    # --- DATA LOADING FIX ---
    # This dataset has all files in one folder. We get the label from the filename.
    for filename in os.listdir(dataset_root):
        if filename.endswith('.wav'):
            all_files.append(os.path.join(dataset_root, filename))
            # Use regex to find 'cat' or 'dog' in the filename
            match = re.search(r'(cat|dog)', filename)
            if match:
                all_labels.append(match.group(1))
            else:
                # Skip files that don't match the naming convention
                all_files.pop()

    if not all_files:
        print("No .wav files with 'cat' or 'dog' in the name were found. Please check the dataset structure.")
        return None, None

    train_files, val_files, train_labels, val_labels = train_test_split(
        all_files, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    train_dataset = AudioDataset(train_files, train_labels, transform=fixed_size_transform)
    val_dataset = AudioDataset(val_files, val_labels, transform=fixed_size_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"DataLoaders created. Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    return train_loader, val_loader

# --- 5. MODEL DEFINITION ---
class AudioCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(AudioCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2, 2),
        )
        self.flatten = nn.Flatten()
        self.linear_layers = nn.Sequential(
            nn.Linear(64 * 16 * 16, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.flatten(x)
        x = self.linear_layers(x)
        return x

# --- 6. TRAINING ---
def train_model(model, train_loader, val_loader, num_epochs=15, learning_rate=0.001, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)
    print(f"Starting training on {device} for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_running_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        val_epoch_loss = val_running_loss / len(val_loader.dataset)
        accuracy = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_epoch_loss:.4f} | Val Accuracy: {accuracy:.4f}")
    print("Training finished.")
    return model

# --- 7. INFERENCE ---
def predict_single_file(model, file_path, transform, device='cpu'):
    """
    Manually processes a single audio file and makes a prediction.
    This is a more robust way to handle inference than relying on the Dataset class.
    """
    model.eval()
    model.to(device)
    
    class_names = {0: 'Cat', 1: 'Dog'}

    try:
        # 1. Load audio file
        y, sr = librosa.load(file_path, sr=None) 

        # 2. Create Mel Spectrogram (same as in Dataset)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

        # 3. Convert to tensor and add a channel dimension
        spectrogram_tensor = torch.tensor(mel_spectrogram_db, dtype=torch.float32).unsqueeze(0)

        # 4. Apply transformations (the resize)
        if transform:
            spectrogram_tensor = transform(spectrogram_tensor)
        
        # 5. Add a batch dimension and send to device
        # The model expects a 4D tensor: (batch_size, channels, height, width)
        spectrogram_tensor = spectrogram_tensor.unsqueeze(0).to(device)

        # 6. Make prediction
        with torch.no_grad():
            output = model(spectrogram_tensor)
            _, predicted_idx = torch.max(output, 1)
            prediction = class_names[predicted_idx.item()]
            print(f"The model predicts: {prediction}")
            return prediction
            
    except Exception as e:
        print(f"Error during inference: {e}")
        return None

# Main execution block
if __name__ == '__main__':
    if DATASET_ROOT:
        train_loader, val_loader = prepare_dataloaders(DATASET_ROOT)
        if train_loader and val_loader:
            DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            audio_model = AudioCNN(num_classes=2)
            trained_model = train_model(audio_model, train_loader, val_loader, num_epochs=20, device=DEVICE)
            MODEL_SAVE_PATH = './cat_dog_audio_classifier.pth'
            torch.save(trained_model.state_dict(), MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH}")
            
            if val_loader and len(val_loader.dataset) > 0:
                sample_file, sample_label = val_loader.dataset.file_paths[0], val_loader.dataset.labels[0]
                print(f"\n--- Running Inference Example ---")
                print(f"File: {os.path.basename(sample_file)}")
                print(f"True Label: {sample_label.capitalize()}")
                # --- INFERENCE FIX ---
                # Call the updated prediction function, passing the transform
                predict_single_file(trained_model, sample_file, transform=fixed_size_transform, device=DEVICE)
    else:
        print("\nScript finished without training due to data download failure.")

