"""Train the EcoVision classifier and export it for the browser.

  pip install tensorflow==2.18.0 scikit-learn
  python training/train_model.py <folder with one sub-folder of photos per bin> <output folder>

Then convert the result to the files the app loads (on Windows, do this step in WSL or Google Colab):

  pip install tensorflowjs==4.22.0
  tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model \
      --quantize_float16="*" <output folder>/saved_model public/models/waste_classifier

The output order is the alphabetical folder order: compost, containers, paper, waste.
LABELS in components/waste-classifier-integration.ts must match it.
"""
import os
import sys

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

LABELS = ["compost", "containers", "paper", "waste"]
SIZE = (224, 224)
CLASS_WEIGHTS = {0: 1.2, 1: 1.0, 2: 1.0, 3: 1.1}

photos, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
keras.utils.set_random_seed(3)


def split(subset):
    """The same seeded 80/20 split as the original project. The 20% is only used for the final score."""
    ds = keras.utils.image_dataset_from_directory(
        photos, validation_split=0.2, subset=subset, seed=123, image_size=SIZE
    )
    assert ds.class_names == LABELS, ds.class_names
    files = ds.file_paths
    return files, np.array([LABELS.index(os.path.basename(os.path.dirname(f))) for f in files])


def load(path):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image = tf.image.resize(image, SIZE)
    image.set_shape((*SIZE, 3))
    return image  # 0 to 255: the base model does its own scaling


# The base model is frozen, so its output for each photo only has to be worked out once.
base = keras.applications.EfficientNetV2B0(include_top=False, input_shape=(*SIZE, 3), pooling="avg")
base.trainable = False


def features(files):
    ds = tf.data.Dataset.from_tensor_slices(files).map(load, num_parallel_calls=4).batch(32).prefetch(2)
    return base.predict(ds, verbose=0)


train_files, y = split("training")
test_files, y_test = split("validation")
x, x_test = features(train_files), features(test_files)
fit, check = train_test_split(np.arange(len(y)), test_size=0.15, random_state=1, stratify=y)

head = keras.Sequential(
    [
        keras.Input((x.shape[1],)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(len(LABELS), activation="softmax"),
    ]
)
head.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
head.fit(
    x[fit],
    y[fit],
    validation_data=(x[check], y[check]),
    epochs=50,
    batch_size=32,
    class_weight=CLASS_WEIGHTS,
    verbose=0,
    callbacks=[
        keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.2, patience=3, min_lr=1e-6),
    ],
)

guess = head.predict(x_test, verbose=0).argmax(1)
print(f"Accuracy on {len(y_test)} photos the model never saw: {(guess == y_test).mean():.1%}")
print(classification_report(y_test, guess, target_names=LABELS, digits=3))
print("Rows are the true bin, columns the predicted bin\n", confusion_matrix(y_test, guess))

model = keras.Sequential([keras.Input((*SIZE, 3)), base, head])
model.save(os.path.join(out, "waste_classifier.keras"))
model.export(os.path.join(out, "saved_model"), verbose=False)
