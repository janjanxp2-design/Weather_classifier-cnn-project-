# Weather Image Classification Using CNN

## Project Overview

This project uses a Convolutional Neural Network (CNN) built with TensorFlow and Keras to classify weather images into five categories: **cloudy, foggy, rainy, snowy, and sunny**.

The notebook covers dataset extraction, image loading, image validation, visualization, data augmentation, CNN model development, training, saving the model, making sample predictions, and evaluating the predictions with a confusion matrix and classification report.

## Dataset

The notebook uses an image dataset extracted from a ZIP file stored in Google Drive.

The extracted dataset is expected at:

```text
/content/data/
├── cloudy/
├── foggy/
├── rainy/
├── snowy/
└── sunny/
```

Dataset information recorded in the notebook:

- Total images: **17,977**
- Training images: **14,382**
- Validation images: **3,595**
- Number of classes: **5**
- Image size: **160 × 160**
- Batch size: **32**

The class names detected by the notebook are:

1. Cloudy
2. Foggy
3. Rainy
4. Snowy
5. Sunny

## Technologies and Libraries

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Seaborn
- Pillow (PIL)
- Scikit-learn

## Installation

Install the required packages:

```bash
pip install tensorflow numpy matplotlib seaborn pillow scikit-learn
```

## Project Workflow

1. **Import libraries** – Imports TensorFlow/Keras, NumPy, Matplotlib, and Seaborn. Random seeds are set to `42`.
2. **Extract the dataset** – Extracts the weather image ZIP archive from the Google Drive path specified in the notebook.
3. **Load the images** – Creates training and validation datasets with an 80/20 split using `image_dataset_from_directory()`.
4. **Normalize images** – Rescales pixel values from the `0–255` range to the `0–1` range.
5. **Clean the dataset** – Checks image files with Pillow and TensorFlow image decoding, removing invalid or unreadable files. The recorded notebook outputs report that no corrupted files were removed.
6. **Visualize samples** – Displays example weather images with their class labels.
7. **Apply data augmentation** – Uses random horizontal flipping, rotation, zoom, contrast adjustment, and translation.
8. **Build the CNN** – Creates five convolutional blocks followed by dense classification layers.
9. **Compile the model** – Uses the Adam optimizer, sparse categorical cross-entropy loss, and accuracy.
10. **Train the model** – Trains for up to 100 epochs using the training and validation datasets.
11. **Use callbacks** – Early stopping, model checkpointing, and learning-rate reduction are configured.
12. **Save and reload the model** – Saves the trained model and loads it again for prediction.
13. **Test sample images** – Displays actual and predicted labels with prediction confidence for five validation images.
14. **Evaluate predictions** – Generates a confusion matrix and a classification report for the validation dataset.

## Model Architecture

The Sequential CNN includes:

- Input layer: `160 × 160 × 3`
- Data augmentation
- Five convolutional layers with 32, 64, 128, 256, and 512 filters
- Batch normalization
- Max-pooling layers
- Flatten layer
- Dense layer with 256 units
- Dense layer with 128 units
- Dropout layers with rates of 0.5 and 0.3
- Five-unit softmax output layer

## Training Configuration

| Setting | Value |
|---|---|
| Image size | 160 × 160 |
| Batch size | 32 |
| Maximum epochs | 100 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Validation split | 20% |

The callbacks are configured as follows:

- **EarlyStopping:** monitors validation loss with a patience of 10 and restores the best weights.
- **ModelCheckpoint:** saves the model when validation accuracy improves.
- **ReduceLROnPlateau:** reduces the learning rate when validation loss stops improving.

## Evaluation Results

The notebook's classification report on the validation dataset records an overall accuracy of approximately **86%**.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Cloudy | 0.88 | 0.83 | 0.86 |
| Foggy | 0.83 | 0.82 | 0.82 |
| Rainy | 0.74 | 0.81 | 0.77 |
| Snowy | 0.84 | 0.85 | 0.84 |
| Sunny | 0.89 | 0.92 | 0.90 |

The notebook also displays a confusion matrix to show the relationship between actual and predicted weather classes.

## Saved Model

The notebook saves the model at:

```text
/content/drive/MyDrive/CNN first/models/Weather.keras
```

It also configures a best-validation-accuracy checkpoint named `Weather.keras` in the current working directory during training.

## How to Run

1. Open `Weather.ipynb` in Google Colab or Jupyter Notebook.
2. Install the required libraries.
3. Place the dataset ZIP file in the Google Drive location referenced in the notebook.
4. Make sure the extracted data is arranged in one folder per weather class.
5. Update the dataset and model paths if necessary.
6. Run the notebook cells in order.

## Notes

- The notebook uses Google Drive paths and a Google Colab-style environment. Adjust the paths for local execution.
- The reported evaluation metrics are from the validation dataset, not an independent test dataset.
- The model expects RGB images with dimensions of `160 × 160` when making predictions.

## Author

Add your name here.
