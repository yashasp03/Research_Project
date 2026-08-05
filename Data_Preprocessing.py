## Importing Required Packages

# Necessary Packages for the Project are imported
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import numpy as np
import os
import cv2
from PIL import Image
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score, f1_score, jaccard_score
from sklearn.utils import resample
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, BatchNormalization, Activation
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, UpSampling2D
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, Add, LayerNormalization, MultiHeadAttention

## Image Preprocessing

# Image preprocessing - loading, resizing and normalizing
def load_and_preprocess_image(image_path, target_size=(256, 256)):
    try:
        img = image.load_img(image_path, target_size=target_size)
        img_array = image.img_to_array(img)
        img_array = preprocess_input(img_array)
        return img_array
    except Exception as e:
        print(f"Error occurred while loading and processing images {image_path}: {e}")
        return None

def create_dataset(image_dir, target_size=(256, 256)):
    images = []
    for img_name in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_name)
        img_array = load_and_preprocess_image(img_path, target_size)
        if img_array is not None:
            images.append(img_array)
    return np.array(images)

# Datasets are fetched through the paths from goolge drive
training_Images = create_dataset('/content/drive/My Drive/3233081_Amazon 1 (Regular 3-dim Dataset)/Amazon Forest Dataset/Amazon Forest Dataset/Training/images/')
validation_Images = create_dataset('/content/drive/My Drive/3233081_Amazon 1 (Regular 3-dim Dataset)/Amazon Forest Dataset/Amazon Forest Dataset/Validation/images/')
testing_Images = create_dataset('/content/drive/My Drive/3233081_Amazon 1 (Regular 3-dim Dataset)/Amazon Forest Dataset/Amazon Forest Dataset/Test/')

print(f'Training images shape: {training_Images.shape}')
print(f'Validation images shape: {validation_Images.shape}')
print(f'Test images shape: {testing_Images.shape}')
