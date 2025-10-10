"""
VISUAL PIPELINE DEMONSTRATION
=============================

This script visually demonstrates how each factor is calculated and applied
to images in the lettuce water quality detection pipeline.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle

def create_visual_pipeline_demo():
    """
    Create visual demonstration of the complete pipeline
    """
    print("🎨 VISUAL PIPELINE DEMONSTRATION")
    print("=" * 50)
    
    # Create a sample image for demonstration
    sample_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Step 1: Original Image
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 4, 1)
    plt.imshow(sample_img)
    plt.title("Step 1: Original Image\n(480×640×3)\n921,600 bytes", fontsize=10)
    plt.axis('off')
    
    # Add text annotations
    plt.text(320, 240, "RGB Values:\n[120, 85, 200]", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
             ha='center', va='center', fontsize=8)
    
    # Step 2: Resized Image
    resized_img = cv2.resize(sample_img, (128, 128))
    
    plt.subplot(2, 4, 2)
    plt.imshow(resized_img)
    plt.title("Step 2: Resized Image\n(128×128×3)\n49,152 bytes\n94.7% smaller", fontsize=10)
    plt.axis('off')
    
    # Add resize calculation
    plt.text(64, 64, "cv2.resize()\nINTER_LINEAR", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
             ha='center', va='center', fontsize=8)
    
    # Step 3: Normalized Image
    normalized_img = resized_img.astype(np.float32) / 255.0
    
    plt.subplot(2, 4, 3)
    plt.imshow(normalized_img)
    plt.title("Step 3: Normalized Image\n[0,255] → [0.0,1.0]\nValues: [0.47, 0.33, 0.78]", fontsize=10)
    plt.axis('off')
    
    # Add normalization formula
    plt.text(64, 64, "÷ 255.0", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7),
             ha='center', va='center', fontsize=10, weight='bold')
    
    # Step 4: Batch Dimension
    batch_img = np.expand_dims(normalized_img, axis=0)
    
    plt.subplot(2, 4, 4)
    plt.imshow(normalized_img)  # Show the same image
    plt.title("Step 4: Batch Dimension\n(1,128,128,3)\nReady for TensorFlow", fontsize=10)
    plt.axis('off')
    
    # Add batch dimension info
    plt.text(64, 64, "np.expand_dims()\naxis=0", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.7),
             ha='center', va='center', fontsize=8)
    
    # Step 5: Feature Maps (simulated)
    feature_maps = np.random.rand(32, 126, 126) * 0.5
    
    plt.subplot(2, 4, 5)
    plt.imshow(feature_maps[0], cmap='viridis')
    plt.title("Step 5: Feature Maps\n32 filters (3×3)\n(126×126×32)\nEdge detection", fontsize=10)
    plt.axis('off')
    
    # Add convolution info
    plt.text(63, 63, "Conv2D\n32 filters", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7),
             ha='center', va='center', fontsize=8)
    
    # Step 6: Pooled Features
    pooled_features = cv2.resize(feature_maps[0], (63, 63))
    
    plt.subplot(2, 4, 6)
    plt.imshow(pooled_features, cmap='viridis')
    plt.title("Step 6: Pooled Features\nMaxPooling2D(2,2)\n(63×63×32)\nDimensionality reduction", fontsize=10)
    plt.axis('off')
    
    # Add pooling info
    plt.text(31, 31, "MaxPool\n2×2", 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="purple", alpha=0.7),
             ha='center', va='center', fontsize=8)
    
    # Step 7: Flattened Features
    flattened = np.random.rand(16384) * 0.5
    
    plt.subplot(2, 4, 7)
    plt.plot(flattened[:100])  # Show first 100 features
    plt.title("Step 7: Flattened Features\n16,384 features\nReady for classification", fontsize=10)
    plt.xlabel("Feature Index")
    plt.ylabel("Feature Value")
    
    # Step 8: Classification Results
    probabilities = [0.57, 0.43]
    classes = ['Fresh Water', 'Contaminated']
    colors = ['green', 'red']
    
    plt.subplot(2, 4, 8)
    bars = plt.bar(classes, probabilities, color=colors, alpha=0.7)
    plt.title("Step 8: Classification\nSoftmax Output\nDecision: Fresh Water", fontsize=10)
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    
    # Add probability values on bars
    for bar, prob in zip(bars, probabilities):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{prob:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../models/visual_pipeline_demo.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Visual pipeline demonstration created!")
    print("📊 Image saved as: ../models/visual_pipeline_demo.png")

def demonstrate_calculations():
    """
    Demonstrate mathematical calculations step by step
    """
    print("\n🧮 MATHEMATICAL CALCULATIONS DEMONSTRATION")
    print("=" * 50)
    
    # Original image calculations
    print("📏 STEP 1: IMAGE RESIZING CALCULATIONS")
    print("-" * 40)
    
    original_height, original_width = 480, 640
    original_channels = 3
    original_memory = original_height * original_width * original_channels
    
    print(f"Original dimensions: {original_height} × {original_width} × {original_channels}")
    print(f"Original memory: {original_memory:,} bytes")
    
    target_size = 128
    resized_memory = target_size * target_size * original_channels
    memory_savings = ((original_memory - resized_memory) / original_memory) * 100
    
    print(f"Target size: {target_size} × {target_size} × {original_channels}")
    print(f"Resized memory: {resized_memory:,} bytes")
    print(f"Memory savings: {memory_savings:.1f}%")
    
    # Normalization calculations
    print("\n🔢 STEP 2: PIXEL NORMALIZATION CALCULATIONS")
    print("-" * 40)
    
    original_pixels = [120, 85, 200]
    normalized_pixels = [x/255.0 for x in original_pixels]
    
    print(f"Original pixel values: {original_pixels}")
    print(f"Normalized values: {[f'{x:.3f}' for x in normalized_pixels]}")
    print(f"Range transformation: [0, 255] → [0.0, 1.0]")
    
    # Feature extraction calculations
    print("\n🔍 STEP 3: FEATURE EXTRACTION CALCULATIONS")
    print("-" * 40)
    
    input_size = 128
    filter_size = 3
    num_filters = 32
    
    # First conv layer
    conv1_output = input_size - filter_size + 1
    print(f"Input size: {input_size} × {input_size}")
    print(f"Conv2D filter size: {filter_size} × {filter_size}")
    print(f"Conv1 output: {conv1_output} × {conv1_output} × {num_filters}")
    print(f"Calculation: {input_size} - {filter_size} + 1 = {conv1_output}")
    
    # Pooling layer
    pool_size = 2
    pool_output = conv1_output // pool_size
    print(f"Pooling size: {pool_size} × {pool_size}")
    print(f"Pool output: {pool_output} × {pool_output} × {num_filters}")
    print(f"Calculation: {conv1_output} ÷ {pool_size} = {pool_output}")
    
    # Classification calculations
    print("\n🎯 STEP 4: CLASSIFICATION CALCULATIONS")
    print("-" * 40)
    
    logits = [2.1, 1.8]
    exp_logits = [np.exp(x) for x in logits]
    sum_exp = sum(exp_logits)
    probabilities = [x/sum_exp for x in exp_logits]
    
    print(f"Input logits: {logits}")
    print(f"Exponential values: {[f'{x:.2f}' for x in exp_logits]}")
    print(f"Sum of exponentials: {sum_exp:.2f}")
    print(f"Softmax probabilities: {[f'{x:.3f}' for x in probabilities]}")
    print(f"Prediction: {'Contaminated' if probabilities[1] > 0.5 else 'Fresh Water'}")
    
    # Metrics calculations
    print("\n📊 STEP 5: VERIFICATION METRICS CALCULATIONS")
    print("-" * 40)
    
    tp, tn, fp, fn = 95, 92, 8, 5
    total = tp + tn + fp + fn
    
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1_score = 2 * (precision * recall) / (precision + recall)
    
    print(f"Confusion Matrix:")
    print(f"  True Positives (TP): {tp}")
    print(f"  True Negatives (TN): {tn}")
    print(f"  False Positives (FP): {fp}")
    print(f"  False Negatives (FN): {fn}")
    print(f"  Total: {total}")
    print()
    print(f"Accuracy = (TP + TN) / Total = ({tp} + {tn}) / {total} = {accuracy:.3f} ({accuracy*100:.1f}%)")
    print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision:.3f} ({precision*100:.1f}%)")
    print(f"Recall = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall:.3f} ({recall*100:.1f}%)")
    print(f"F1-Score = 2 × (Precision × Recall) / (Precision + Recall) = {f1_score:.3f} ({f1_score*100:.1f}%)")

def show_processing_timeline():
    """
    Show processing timeline and throughput
    """
    print("\n⏱️ PROCESSING TIMELINE")
    print("=" * 50)
    
    # Processing times in milliseconds
    times = {
        "Image Loading": 5,
        "Resizing": 2,
        "Normalization": 1,
        "Batch Preparation": 1,
        "Model Inference": 50,
        "Post-processing": 2
    }
    
    total_time = sum(times.values())
    throughput = 1000 / total_time  # images per second
    
    print("📊 STEP-BY-STEP PROCESSING TIME:")
    print("-" * 40)
    
    for step, time_ms in times.items():
        percentage = (time_ms / total_time) * 100
        print(f"{step:20} {time_ms:3d}ms ({percentage:5.1f}%)")
    
    print("-" * 40)
    print(f"{'TOTAL':20} {total_time:3d}ms (100.0%)")
    print(f"Throughput: {throughput:.1f} images/second")
    
    # Create timeline visualization
    plt.figure(figsize=(12, 6))
    
    steps = list(times.keys())
    times_ms = list(times.values())
    colors = ['lightblue', 'lightgreen', 'yellow', 'orange', 'red', 'purple']
    
    bars = plt.barh(steps, times_ms, color=colors, alpha=0.7)
    plt.xlabel('Processing Time (milliseconds)')
    plt.title('Image Processing Pipeline Timeline')
    
    # Add time labels on bars
    for bar, time_ms in zip(bars, times_ms):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{time_ms}ms', ha='left', va='center', fontweight='bold')
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('../models/processing_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Processing timeline visualization created!")
    print("📊 Image saved as: ../models/processing_timeline.png")

if __name__ == "__main__":
    print("🎨 VISUAL PIPELINE DEMONSTRATION")
    print("=" * 50)
    
    # Create visual demonstration
    create_visual_pipeline_demo()
    
    # Demonstrate calculations
    demonstrate_calculations()
    
    # Show processing timeline
    show_processing_timeline()
    
    print("\n" + "=" * 50)
    print("✅ COMPLETE VISUAL DEMONSTRATION FINISHED")
    print("=" * 50) 