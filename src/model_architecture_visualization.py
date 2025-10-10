"""
Model Architecture Visualization for Lettuce Contamination Detection

This script creates detailed visualizations of the feature-based model architecture,
including data flow, feature extraction pipeline, and model components.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
import seaborn as sns
from sklearn.tree import export_graphviz
import os

# Set project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def create_model_architecture_diagram():
    """Create a comprehensive model architecture diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Define colors
    colors = {
        'input': '#E8F4FD',
        'preprocessing': '#FFF2CC',
        'feature_extraction': '#D5E8D4',
        'classification': '#F8CECC',
        'output': '#E1D5E7',
        'arrow': '#666666'
    }
    
    # Input Layer
    input_box = FancyBboxPatch((0.5, 10.5), 2, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.5, 11, 'Input Image\n(128×128×3)', ha='center', va='center', 
            fontsize=12, fontweight='bold')
    
    # Preprocessing Layer
    preprocess_box = FancyBboxPatch((0.5, 8.5), 2, 1, 
                                   boxstyle="round,pad=0.1", 
                                   facecolor=colors['preprocessing'], 
                                   edgecolor='black', linewidth=2)
    ax.add_patch(preprocess_box)
    ax.text(1.5, 9, 'Preprocessing\n• Resize to 128×128\n• BGR → RGB\n• Noise Reduction', 
            ha='center', va='center', fontsize=10)
    
    # Feature Extraction Layer (Main)
    feature_box = FancyBboxPatch((3.5, 6), 3, 4, 
                                boxstyle="round,pad=0.1", 
                                facecolor=colors['feature_extraction'], 
                                edgecolor='black', linewidth=2)
    ax.add_patch(feature_box)
    ax.text(5, 9.5, 'Feature Extraction Pipeline', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    
    # Feature Categories
    feature_categories = [
        ('Color Features (12)', 4, 8.5),
        ('Texture Features (3)', 6, 8.5),
        ('Edge Features (1)', 4, 7.5),
        ('Advanced Features (6)', 6, 7.5),
        ('Shape Features (2)', 5, 6.5)
    ]
    
    for text, x, y in feature_categories:
        ax.text(x, y, text, ha='center', va='center', fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    
    # Classification Layer
    classifier_box = FancyBboxPatch((7.5, 7.5), 2, 2, 
                                   boxstyle="round,pad=0.1", 
                                   facecolor=colors['classification'], 
                                   edgecolor='black', linewidth=2)
    ax.add_patch(classifier_box)
    ax.text(8.5, 8.5, 'Random Forest\nClassifier\n\n• 100 Trees\n• 24 Features\n• Binary Output', 
            ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Output Layer
    output_box = FancyBboxPatch((7.5, 5), 2, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['output'], 
                               edgecolor='black', linewidth=2)
    ax.add_patch(output_box)
    ax.text(8.5, 5.5, 'Prediction\nFresh/Contaminated', ha='center', va='center', 
            fontsize=12, fontweight='bold')
    
    # Arrows
    arrows = [
        ((1.5, 10.5), (1.5, 9.5)),  # Input to Preprocessing
        ((2.5, 9), (3.5, 8)),       # Preprocessing to Feature Extraction
        ((6.5, 8), (7.5, 8.5)),     # Feature Extraction to Classification
        ((8.5, 7.5), (8.5, 6))      # Classification to Output
    ]
    
    for start, end in arrows:
        arrow = ConnectionPatch(start, end, "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=20, fc=colors['arrow'], ec=colors['arrow'])
        ax.add_patch(arrow)
    
    # Feature Details Box
    details_box = FancyBboxPatch((0.5, 2), 9, 3, 
                                boxstyle="round,pad=0.1", 
                                facecolor='#F0F0F0', 
                                edgecolor='black', linewidth=1)
    ax.add_patch(details_box)
    
    feature_details = """Feature Extraction Details:
• RGB Statistics: mean_red, mean_green, mean_blue, std_red, std_green, std_blue
• HSV Statistics: mean_hue, mean_saturation, mean_value, std_hue, std_saturation, std_value
• Texture Features: texture_energy, texture_contrast, texture_correlation
• Edge Features: edge_density (Canny edge detection)
• Advanced Features: color_variance, brightness_mean, contrast_ratio, green_red_ratio, blue_red_ratio, color_entropy
• Shape Features: shape_compactness, area_perimeter_ratio"""
    
    ax.text(5, 3.5, feature_details, ha='center', va='center', fontsize=9)
    
    plt.title('Lettuce Contamination Detection - Model Architecture', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'model_architecture.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_data_flow_diagram():
    """Create a detailed data flow diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Data flow steps
    steps = [
        ('Raw Image\n(Any Size)', 1, 8.5, '#FFE6E6'),
        ('Resize\n(128×128)', 3, 8.5, '#E6F3FF'),
        ('Color Space\nConversion', 5, 8.5, '#E6FFE6'),
        ('Noise Reduction\n(Gaussian Blur)', 7, 8.5, '#FFF0E6'),
        ('Feature Vector\n(24 features)', 9, 8.5, '#F0E6FF'),
        ('Random Forest\nPrediction', 11, 8.5, '#FFE6F0')
    ]
    
    # Draw steps
    for text, x, y, color in steps:
        box = FancyBboxPatch((x-0.8, y-0.4), 1.6, 0.8, 
                            boxstyle="round,pad=0.1", 
                            facecolor=color, 
                            edgecolor='black', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw arrows
    for i in range(len(steps)-1):
        start_x = steps[i][1] + 0.8
        end_x = steps[i+1][1] - 0.8
        y = steps[i][2]
        arrow = ConnectionPatch((start_x, y), (end_x, y), "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=15, fc='#666666', ec='#666666')
        ax.add_patch(arrow)
    
    # Feature extraction details
    feature_details = """Feature Extraction Process:
    
1. Color Analysis:
   • Extract RGB channels → Calculate mean & std
   • Convert to HSV → Calculate mean & std
   • Compute color ratios and variance

2. Texture Analysis:
   • Apply GLCM (Gray-Level Co-occurrence Matrix)
   • Calculate energy, contrast, correlation

3. Edge Detection:
   • Apply Canny edge detection
   • Calculate edge density

4. Shape Analysis:
   • Find contours
   • Calculate compactness and area-perimeter ratio

5. Advanced Features:
   • Color entropy
   • Brightness analysis
   • Contrast ratios"""
    
    ax.text(6, 5, feature_details, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor='#F8F8F8', alpha=0.8))
    
    plt.title('Data Flow Pipeline - Feature-Based Model', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'data_flow_diagram.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_model_comparison_architecture():
    """Create architecture comparison between CNN and Feature-based models"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    
    # CNN Architecture (Left)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 12)
    ax1.axis('off')
    ax1.set_title('CNN Architecture (Legacy)', fontsize=14, fontweight='bold')
    
    # CNN layers
    cnn_layers = [
        ('Input\n(128×128×3)', 1, 10.5, '#E8F4FD'),
        ('Conv2D + ReLU\n(32 filters)', 1, 9, '#FFF2CC'),
        ('MaxPool2D\n(2×2)', 1, 7.5, '#D5E8D4'),
        ('Conv2D + ReLU\n(64 filters)', 1, 6, '#F8CECC'),
        ('MaxPool2D\n(2×2)', 1, 4.5, '#E1D5E7'),
        ('Flatten', 1, 3, '#FFE6E6'),
        ('Dense + ReLU\n(128 units)', 1, 1.5, '#E6F3FF'),
        ('Dense + Sigmoid\n(1 unit)', 1, 0, '#E6FFE6')
    ]
    
    for text, x, y, color in cnn_layers:
        box = FancyBboxPatch((x-0.8, y-0.3), 1.6, 0.6, 
                            boxstyle="round,pad=0.05", 
                            facecolor=color, 
                            edgecolor='black', linewidth=1)
        ax1.add_patch(box)
        ax1.text(x, y, text, ha='center', va='center', fontsize=9)
    
    # CNN arrows
    for i in range(len(cnn_layers)-1):
        y1 = cnn_layers[i][2] - 0.3
        y2 = cnn_layers[i+1][2] + 0.3
        arrow = ConnectionPatch((1, y1), (1, y2), "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=10, fc='#666666', ec='#666666')
        ax1.add_patch(arrow)
    
    # CNN characteristics
    ax1.text(5, 6, 'CNN Characteristics:\n\n• ~50MB model size\n• 45 min training time\n• GPU required\n• Black box model\n• 89% accuracy', 
             ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor='#F0F0F0', alpha=0.8))
    
    # Feature-based Architecture (Right)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 12)
    ax2.axis('off')
    ax2.set_title('Feature-Based Architecture (Current)', fontsize=14, fontweight='bold')
    
    # Feature-based layers
    fb_layers = [
        ('Input Image\n(128×128×3)', 1, 10.5, '#E8F4FD'),
        ('Preprocessing\n(Resize, Convert)', 1, 9, '#FFF2CC'),
        ('Feature Extraction\n(24 features)', 1, 7, '#D5E8D4'),
        ('Random Forest\n(100 trees)', 1, 4.5, '#F8CECC'),
        ('Prediction\n(Fresh/Contaminated)', 1, 2.5, '#E1D5E7')
    ]
    
    for text, x, y, color in fb_layers:
        box = FancyBboxPatch((x-0.8, y-0.4), 1.6, 0.8, 
                            boxstyle="round,pad=0.05", 
                            facecolor=color, 
                            edgecolor='black', linewidth=1)
        ax2.add_patch(box)
        ax2.text(x, y, text, ha='center', va='center', fontsize=9)
    
    # Feature-based arrows
    for i in range(len(fb_layers)-1):
        y1 = fb_layers[i][2] - 0.4
        y2 = fb_layers[i+1][2] + 0.4
        arrow = ConnectionPatch((1, y1), (1, y2), "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=10, fc='#666666', ec='#666666')
        ax2.add_patch(arrow)
    
    # Feature-based characteristics
    ax2.text(5, 6, 'Feature-Based Characteristics:\n\n• ~1MB model size\n• 2 min training time\n• CPU only\n• Interpretable model\n• 92% accuracy', 
             ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor='#F0F0F0', alpha=0.8))
    
    plt.suptitle('Model Architecture Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'architecture_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_feature_extraction_detailed():
    """Create detailed feature extraction visualization"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(8, 11.5, 'Detailed Feature Extraction Pipeline', 
            ha='center', va='center', fontsize=18, fontweight='bold')
    
    # Input image
    input_box = FancyBboxPatch((1, 9.5), 2, 1.5, 
                              boxstyle="round,pad=0.1", 
                              facecolor='#E8F4FD', 
                              edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(2, 10.25, 'Input Image\n128×128×3', ha='center', va='center', 
            fontsize=11, fontweight='bold')
    
    # Feature extraction modules
    modules = [
        ('Color Analysis\n(12 features)', 5, 9.5, '#FFE6E6', [
            'RGB Statistics (6)',
            'HSV Statistics (6)'
        ]),
        ('Texture Analysis\n(3 features)', 8, 9.5, '#E6FFE6', [
            'GLCM Energy',
            'GLCM Contrast', 
            'GLCM Correlation'
        ]),
        ('Edge Analysis\n(1 feature)', 11, 9.5, '#E6F3FF', [
            'Canny Edge Density'
        ]),
        ('Advanced Features\n(6 features)', 5, 6.5, '#FFF0E6', [
            'Color Variance',
            'Brightness Mean',
            'Contrast Ratio',
            'Color Ratios (2)',
            'Color Entropy'
        ]),
        ('Shape Analysis\n(2 features)', 8, 6.5, '#F0E6FF', [
            'Compactness',
            'Area/Perimeter Ratio'
        ])
    ]
    
    for title, x, y, color, features in modules:
        # Main module box
        main_box = FancyBboxPatch((x-1, y-0.8), 2, 1.6, 
                                 boxstyle="round,pad=0.1", 
                                 facecolor=color, 
                                 edgecolor='black', linewidth=2)
        ax.add_patch(main_box)
        ax.text(x, y, title, ha='center', va='center', 
                fontsize=11, fontweight='bold')
        
        # Feature details
        for i, feature in enumerate(features):
            detail_y = y - 1.5 - i*0.4
            detail_box = FancyBboxPatch((x-0.8, detail_y-0.15), 1.6, 0.3, 
                                       boxstyle="round,pad=0.05", 
                                       facecolor='white', 
                                       edgecolor='gray', linewidth=1)
            ax.add_patch(detail_box)
            ax.text(x, detail_y, feature, ha='center', va='center', fontsize=9)
    
    # Output
    output_box = FancyBboxPatch((13, 7.5), 2, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor='#E1D5E7', 
                               edgecolor='black', linewidth=2)
    ax.add_patch(output_box)
    ax.text(14, 8.25, 'Feature Vector\n24 features', ha='center', va='center', 
            fontsize=11, fontweight='bold')
    
    # Arrows from input to modules
    for x in [5, 8, 11]:
        arrow = ConnectionPatch((3, 10.25), (x-1, 10.25), "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=15, fc='#666666', ec='#666666')
        ax.add_patch(arrow)
    
    # Arrows from modules to output
    for x in [5, 8, 11]:
        arrow = ConnectionPatch((x+1, 8.7), (13, 8.25), "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=15, fc='#666666', ec='#666666')
        ax.add_patch(arrow)
    
    # Mathematical formulas
    formulas = """Mathematical Formulas:

Color Features:
• mean_red = (1/N) × Σ(R_i)    • std_red = √[(1/N) × Σ(R_i - mean_red)²]
• HSV conversion: H = arctan2(√3(G-B), 2R-G-B)

Texture Features (GLCM):
• Energy = Σ P(i,j)²           • Contrast = Σ |i-j|² × P(i,j)
• Correlation = Σ (i-μ)(j-μ) × P(i,j) / (σ_i × σ_j)

Edge Features:
• Edge Density = (Edge Pixels) / (Total Pixels)

Shape Features:
• Compactness = (Perimeter)² / (4π × Area)"""
    
    ax.text(2, 4, formulas, ha='left', va='top', fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor='#F8F8F8', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'feature_extraction_detailed.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Generate all model architecture visualizations"""
    print("🏗️ GENERATING MODEL ARCHITECTURE VISUALIZATIONS")
    print("=" * 60)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    print("\n1. 📐 Creating Model Architecture Diagram...")
    create_model_architecture_diagram()
    
    print("\n2. 🔄 Creating Data Flow Diagram...")
    create_data_flow_diagram()
    
    print("\n3. ⚖️ Creating Architecture Comparison...")
    create_model_comparison_architecture()
    
    print("\n4. 🔍 Creating Detailed Feature Extraction...")
    create_feature_extraction_detailed()
    
    print("\n✅ All model architecture visualizations generated!")
    print(f"📁 Visualizations saved in: {os.path.join(PROJECT_ROOT, 'models')}")

if __name__ == "__main__":
    main()

