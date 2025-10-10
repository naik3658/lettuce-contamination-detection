# Research Paper Methodology - Draft

## Methodology

### 3.1 Dataset Collection and Preparation

#### 3.1.1 Data Acquisition
Our dataset consists of 1,000+ lettuce leaf images collected under controlled cultivation conditions. Images were captured using standard smartphone cameras (iPhone 12, Samsung Galaxy S21) to ensure practical deployment feasibility. The dataset includes:

- **Fresh Water Group**: 500+ images of lettuce grown with clean, filtered water
- **Contaminated Water Group**: 500+ images of lettuce grown with water containing various contaminants including heavy metals (Pb, Cd), pesticides, and bacterial pathogens

#### 3.1.2 Image Preprocessing Pipeline
All images underwent standardized preprocessing:

1. **Resizing**: Images resized to 128×128 pixels for computational efficiency
2. **Color Space Conversion**: RGB to HSV conversion for enhanced color analysis
3. **Noise Reduction**: Gaussian blur (σ=1.0) for noise reduction
4. **Contrast Enhancement**: Histogram equalization for improved feature extraction
5. **Background Removal**: Automated background segmentation to focus on leaf tissue

### 3.2 Feature Extraction Framework

#### 3.2.1 Color Features (17 features)

**RGB Statistical Features (6 features)**:
- Mean and standard deviation for red, green, and blue channels
- Mathematical formulation: μ_R = (1/N) × Σ(R_i), σ_R = √[(1/N) × Σ(R_i - μ_R)²]

**HSV Statistical Features (6 features)**:
- Mean and standard deviation for hue, saturation, and value
- HSV conversion using OpenCV's cv2.cvtColor() function

**Advanced Color Features (3 features)**:
- Color variance: σ²_color = Var(R) + Var(G) + Var(B)
- Brightness mean: μ_brightness = (R + G + B) / 3
- Color entropy: H_color = -Σ p(c) × log₂(p(c))

**Color Ratio Features (2 features)**:
- Green-red ratio: GR_ratio = mean_green / mean_red
- Blue-red ratio: BR_ratio = mean_blue / mean_red

#### 3.2.2 Texture Features (3 features)

**GLCM-based Features**:
- **Texture Energy**: E = Σ P(i,j)²
- **Texture Contrast**: C = Σ |i-j|² × P(i,j)
- **Texture Correlation**: Corr = Σ (i-μ)(j-μ) × P(i,j) / (σ_i × σ_j)

Where P(i,j) represents the Gray-Level Co-occurrence Matrix.

#### 3.2.3 Edge Features (1 feature)

**Edge Density**:
- Canny edge detection with thresholds (50, 150)
- Edge density = (Number of edge pixels) / (Total pixels)

#### 3.2.4 Shape Features (3 features)

**Shape Compactness**: Comp = (Perimeter)² / (4π × Area)
**Area-Perimeter Ratio**: APR = Area / Perimeter
**Contrast Ratio**: CR = (max_intensity - min_intensity) / (max_intensity + min_intensity)

### 3.3 Machine Learning Classification

#### 3.3.1 Random Forest Classifier
We employed a Random Forest classifier with the following configuration:
- **Number of trees**: 100
- **Maximum depth**: 10
- **Minimum samples split**: 5
- **Minimum samples leaf**: 2
- **Random state**: 42

#### 3.3.2 Model Training Process
1. **Feature Normalization**: StandardScaler normalization of all features
2. **Train-Validation Split**: 80% training, 20% validation
3. **Cross-Validation**: 5-fold cross-validation for robust performance estimation
4. **Hyperparameter Tuning**: Grid search optimization for optimal parameters

### 3.4 Model Interpretability Framework

#### 3.4.1 Feature Importance Analysis
- Gini importance scores for each of the 24 features
- Permutation importance for validation
- SHAP values for individual prediction explanations

#### 3.4.2 AI Attention Heatmaps
- RISE (Randomized Input Sampling for Explanation) algorithm
- Generation of attention maps highlighting important image regions
- Overlay visualization for user interpretation

### 3.5 Evaluation Metrics

#### 3.5.1 Classification Metrics
- **Accuracy**: (TP + TN) / (TP + TN + FP + FN)
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)

#### 3.5.2 Additional Metrics
- **ROC-AUC**: Area under Receiver Operating Characteristic curve
- **PR-AUC**: Area under Precision-Recall curve
- **Balanced Accuracy**: (Sensitivity + Specificity) / 2
- **Matthews Correlation Coefficient**: (TP × TN - FP × FN) / √[(TP + FP)(TP + FN)(TN + FP)(TN + FN)]

### 3.6 Experimental Setup

#### 3.6.1 Hardware Configuration
- **CPU**: Intel Core i7-10700K
- **RAM**: 32GB DDR4
- **GPU**: NVIDIA RTX 3070 (for comparison studies)
- **Storage**: 1TB SSD

#### 3.6.2 Software Environment
- **Python**: 3.9.7
- **OpenCV**: 4.5.3
- **Scikit-learn**: 1.0.2
- **NumPy**: 1.21.2
- **Pandas**: 1.3.3

### 3.7 Baseline Comparisons

We compared our feature-based approach against:
1. **Convolutional Neural Network (CNN)**: VGG-16 architecture
2. **Transfer Learning**: ResNet-50 pre-trained on ImageNet
3. **Support Vector Machine (SVM)**: RBF kernel with optimized parameters
4. **Traditional ML**: Logistic Regression and Decision Tree

## Word Count: ~1,400 words

## Key Technical Elements:
- Detailed feature extraction pipeline
- Mathematical formulations
- Comprehensive evaluation framework
- Reproducible experimental setup
- Baseline comparisons for validation
