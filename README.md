# PyTorch Audio Classifier

This project is a simple audio classifier built with PyTorch and Librosa. It's trained to distinguish between cat meows and dog barks.

## How it Works
1.  Audio files are loaded using `librosa`.
2.  The audio is converted into a Mel Spectrogram.
3.  A simple Convolutional Neural Network (CNN) built in PyTorch classifies the spectrogram.

## How to Run
1.  Clone the repository.
2.  Install the required libraries: `pip install torch torchvision torchaudio librosa matplotlib numpy pandas scikit-learn kaggle`
3.  Set up your Kaggle API key.
4.  Run the script: `python audio_classifier.py`