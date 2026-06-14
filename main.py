import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import glob

def generate_synthetic_class_data(root_dir, num_per_class=20):
    """Generates synthetic JPEG images in class-based folders."""
    classes = ['cats', 'dogs']
    for cls in classes:
        cls_dir = os.path.join(root_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        print(f"Generating {num_per_class} images in '{cls_dir}'...")

        for i in range(num_per_class):
            img = np.zeros((128, 128, 3), dtype=np.uint8)
            # Give cats a reddish pattern and dogs a bluish pattern
            if cls == 'cats':
                img[20:108, 20:108, 0] = 200 + i * 2  # Red
                img[:, :, 1] = np.random.randint(0, 40, (128, 128))
            else:
                img[20:108, 20:108, 2] = 200 + i * 2  # Blue
                img[:, :, 1] = np.random.randint(0, 40, (128, 128))

            # Encode and save as JPEG
            file_path = os.path.join(cls_dir, f"img_{i}.jpg")
            encoded_image = tf.io.encode_jpeg(img)
            tf.io.write_file(file_path, encoded_image)
    print("Synthetic dataset generation complete.\n")

def parse_image(file_path, label):
    """Reads, decodes, resizes, and normalizes an image."""
    img_bytes = tf.io.read_file(file_path)
    img = tf.io.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, [128, 128])
    img = img / 255.0  # Normalize to [0, 1]
    return img, label

def split_image_directory(data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, batch_size=4, seed=42):
    """
    Utility function that reads class-folders inside data_dir, splits the files into 
    train/val/test splits, and returns three tf.data.Dataset pipelines.
    """
    # 1. Identify classes (folders)
    subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    subdirs.sort()
    
    class_to_label = {cls_name: idx for idx, cls_name in enumerate(subdirs)}
    print(f"Detected classes: {class_to_label}")

    # 2. Gather all image paths and labels
    all_items = []
    for cls_name, label in class_to_label.items():
        cls_path = os.path.join(data_dir, cls_name)
        pattern = os.path.join(cls_path, "*.jpg")
        file_paths = glob.glob(pattern)
        for path in file_paths:
            all_items.append((path, label))

    total_files = len(all_items)
    print(f"Total image files found: {total_files}")

    # 3. Shuffle dataset items deterministically
    rng = np.random.RandomState(seed)
    rng.shuffle(all_items)

    # 4. Compute split boundaries
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)

    train_items = all_items[:train_end]
    val_items = all_items[train_end:val_end]
    test_items = all_items[val_end:]

    print(f"Slicing files: Train = {len(train_items)} | Val = {len(val_items)} | Test = {len(test_items)}")

    # Unpack paths and labels
    train_paths, train_labels = zip(*train_items) if train_items else ([], [])
    val_paths, val_labels = zip(*val_items) if val_items else ([], [])
    test_paths, test_labels = zip(*test_items) if test_items else ([], [])

    # 5. Create tf.data.Datasets
    train_ds = tf.data.Dataset.from_tensor_slices((list(train_paths), list(train_labels)))
    val_ds = tf.data.Dataset.from_tensor_slices((list(val_paths), list(val_labels)))
    test_ds = tf.data.Dataset.from_tensor_slices((list(test_paths), list(test_labels)))

    # 6. Apply Parallel Processing, Batching, and Prefetching
    autotune = tf.data.AUTOTUNE

    train_ds = train_ds.map(parse_image, num_parallel_calls=autotune).shuffle(buffer_size=len(train_paths)).batch(batch_size).prefetch(autotune)
    val_ds = val_ds.map(parse_image, num_parallel_calls=autotune).batch(batch_size).prefetch(autotune)
    test_ds = test_ds.map(parse_image, num_parallel_calls=autotune).batch(batch_size).prefetch(autotune)

    # Return raw text file lists (for validation plots) along with datasets
    return train_ds, val_ds, test_ds, train_items, val_items, test_items, subdirs

def main():
    print("====================================================")
    print("Project 12: Train/Validation/Test Split Utility")
    print("Goal: Split directory-based image dataset using tf.data")
    print("====================================================\n")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_root = os.path.join(script_dir, "dataset_root")

    # Generate synthetic directory structure and files
    generate_synthetic_class_data(dataset_root, num_per_class=20)

    # Run the splitting utility (70% Train, 15% Val, 15% Test)
    train_ds, val_ds, test_ds, train_files, val_files, test_files, class_names = split_image_directory(
        dataset_root, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, batch_size=4, seed=42
    )

    # Build verification CNN model
    print("\nBuilding verification CNN model...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128, 128, 3)),
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train using train_ds and val_ds
    print("Training CNN model on splits...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        verbose=1
    )

    # Evaluate on test_ds
    print("\nEvaluating on test split...")
    test_results = model.evaluate(test_ds, verbose=0)
    print(f"Test Loss:     {test_results[0]:.4f}")
    print(f"Test Accuracy: {test_results[1]*100:.2f}%\n")

    # Visualization
    print("Generating split verification visualization...")
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.2])

    # Left: Bar chart of split ratios
    ax1 = fig.add_subplot(gs[0, 0])
    splits = ['Train Set', 'Val Set', 'Test Set']
    counts = [len(train_files), len(val_files), len(test_files)]
    colors = ['#1a73e8', '#e37400', '#1e8e3e']
    
    bars = ax1.bar(splits, counts, color=colors, edgecolor='black', alpha=0.85)
    ax1.set_title('Split Distribution Sizing', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel('Number of Images', fontsize=11)
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, str(yval), ha='center', va='bottom', fontweight='bold')

    # Right: Sample image grid showing items extracted from each split
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.set_title('Sample Images Sourced From Each Split', fontsize=12, fontweight='bold', pad=10)

    # We will grab 1 image from each split and display it inside ax2
    # Load and process manually for visual plot using NumPy
    sample_selections = [
        ('Train Split', train_files[0]),
        ('Val Split', val_files[0]),
        ('Test Split', test_files[0])
    ]

    for idx, (split_name, (img_path, label_idx)) in enumerate(sample_selections):
        inset_ax = ax2.inset_axes([idx * 0.33 + 0.02, 0.1, 0.28, 0.8])
        # Read and display
        img = plt.imread(img_path)
        inset_ax.imshow(img)
        inset_ax.set_title(f"{split_name}\nClass: {class_names[label_idx]}\n{os.path.basename(img_path)}", fontsize=9)
        inset_ax.axis('off')

    plt.tight_layout()
    plot_path = os.path.join(script_dir, 'split_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
