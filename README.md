# tensorflow-100-days-12-dataset-split-utility

This repository implements a utility function using TensorFlow's `tf.data` API to split image data into training, validation, and test sets directly from a class-folder structured directory. It is Project 12 of a 100-day TensorFlow coding challenge.

## Description
When working with custom image datasets, data is typically stored in directories structured by class name (e.g. `cats/`, `dogs/`). Deep learning pipelines require split datasets to evaluate model performance without bleeding information between sets.

This utility function `split_image_directory` programmatically:
1. **Discovers Classes**: Scans the dataset directory for subdirectories, automatically assigning integer class labels.
2. **Collects Paths**: Gathers paths to all image files (`*.jpg`).
3. **Deterministic Splitting**: Shuffles the aggregated file paths with a set random seed, preventing train-test leakage. Slices the paths according to user-defined ratios (e.g., 70% Train, 15% Val, 15% Test).
4. **tf.data Pipeline Construction**: Creates distinct `tf.data.Dataset` objects from the sliced partitions, mapping parallel image decoding, resizing, and normalization (`/ 255.0`).
5. **Model Integration**: Feeds training and validation pipelines directly into a CNN's `fit()` execution loop, evaluating final performance on the test split.

## How to Run
1. Ensure TensorFlow 2 and Matplotlib are installed:
   ```bash
   pip install tensorflow matplotlib numpy
   ```
2. Execute the verification script:
   ```bash
   python main.py
   ```

## Results and Visualizations
Running the script generates `split_results.png` which displays:
1. **Split Distribution**: A bar chart demonstrating the precise allocation of files to each split (28 train, 6 validation, 6 test).
2. **Sample Gallery**: Visualizes random sample images extracted from each of the sliced datasets (`Train Split`, `Val Split`, `Test Split`) showing their class folder labels.

![Split Results Visualization](split_results.png)

## Tags
`tensorflow2` `tf-data` `dataset-splitting` `data-engineering` `image-preprocessing` `cnn` `keras` `100-days-of-code` `python`
