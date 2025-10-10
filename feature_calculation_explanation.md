# Primary Feature Calculation Methods - Complete Mathematical Explanation

## Overview
This document explains the mathematical formulas and implementation details for calculating each primary feature used in color-based defect detection for lettuce leaves.

---

## 🎨 RGB Color Features

### **1. Mean RGB Values**

#### **Mathematical Formula:**
```
mean_red = (1/N) × Σ(red_pixel_values)
mean_green = (1/N) × Σ(green_pixel_values)  
mean_blue = (1/N) × Σ(blue_pixel_values)
```
Where N = total number of pixels

#### **Code Implementation:**
```python
# Extract RGB channels
red_channel = img[:, :, 0]    # All red values
green_channel = img[:, :, 1]  # All green values
blue_channel = img[:, :, 2]   # All blue values

# Calculate means
mean_red = np.mean(red_channel)     # Average red intensity
mean_green = np.mean(green_channel) # Average green intensity
mean_blue = np.mean(blue_channel)   # Average blue intensity
```

#### **Example Calculation:**
```
Image size: 128×128 = 16,384 pixels
Red values: [120, 125, 118, 122, ...] (16,384 values)
mean_red = (120 + 125 + 118 + 122 + ...) / 16,384 = 121.5
```

#### **Biological Significance:**
- **mean_green**: Primary indicator of chlorophyll content
- **mean_red**: Indicates carotenoid pigments
- **mean_blue**: Shows anthocyanin content

---

### **2. Standard Deviation RGB Values**

#### **Mathematical Formula:**
```
std_red = √[(1/N) × Σ(red_pixel - mean_red)²]
std_green = √[(1/N) × Σ(green_pixel - mean_green)²]
std_blue = √[(1/N) × Σ(blue_pixel - mean_blue)²]
```

#### **Code Implementation:**
```python
# Calculate standard deviations
std_red = np.std(red_channel)     # Red variation
std_green = np.std(green_channel) # Green variation
std_blue = np.std(blue_channel)   # Blue variation
```

#### **Example Calculation:**
```
Red values: [120, 125, 118, 122, ...]
mean_red = 121.5
variance = [(120-121.5)² + (125-121.5)² + (118-121.5)² + ...] / N
std_red = √variance = 8.2
```

#### **Biological Significance:**
- **High std_green**: Irregular chlorophyll distribution (disease spots)
- **High std_red**: Uneven pigmentation (stress indicators)
- **Low std_blue**: Uniform anthocyanin distribution

---

## 🌈 HSV Color Features

### **3. HSV Conversion Process**

#### **Mathematical Formula:**
```
# RGB to HSV conversion
max_val = max(R, G, B)
min_val = min(R, G, B)
delta = max_val - min_val

# Value (Brightness)
V = max_val / 255

# Saturation
S = delta / max_val (if max_val ≠ 0, else S = 0)

# Hue
if delta == 0: H = 0
elif max_val == R: H = 60 × ((G-B)/delta) mod 360
elif max_val == G: H = 60 × (2 + (B-R)/delta)
elif max_val == B: H = 60 × (4 + (R-G)/delta)
```

#### **Code Implementation:**
```python
# Convert RGB to HSV
hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

# Extract HSV channels
h_channel = hsv_img[:, :, 0]    # Hue (0-179 in OpenCV)
s_channel = hsv_img[:, :, 1]    # Saturation (0-255)
v_channel = hsv_img[:, :, 2]    # Value/Brightness (0-255)
```

---

### **4. Mean HSV Values**

#### **Mathematical Formula:**
```
mean_hue = (1/N) × Σ(hue_pixel_values)
mean_saturation = (1/N) × Σ(saturation_pixel_values)
mean_value = (1/N) × Σ(value_pixel_values)
```

#### **Code Implementation:**
```python
# Calculate HSV means
mean_hue = np.mean(h_channel)         # Average color type
mean_saturation = np.mean(s_channel)  # Average color intensity
mean_value = np.mean(v_channel)       # Average brightness
```

#### **Biological Significance:**
- **mean_hue**: Color type (60-120 = green, 10-30 = brown)
- **mean_saturation**: Color intensity (high = vibrant, low = faded)
- **mean_value**: Brightness (high = healthy, low = dark/diseased)

---

### **5. Standard Deviation HSV Values**

#### **Mathematical Formula:**
```
std_hue = √[(1/N) × Σ(hue_pixel - mean_hue)²]
std_saturation = √[(1/N) × Σ(saturation_pixel - mean_saturation)²]
std_value = √[(1/N) × Σ(value_pixel - mean_value)²]
```

#### **Code Implementation:**
```python
# Calculate HSV standard deviations
std_hue = np.std(h_channel)         # Hue variation
std_saturation = np.std(s_channel)  # Saturation variation
std_value = np.std(v_channel)       # Brightness variation
```

---

## 🔬 Advanced Color Features

### **6. Color Variance**

#### **Mathematical Formula:**
```
color_variance = (1/N) × Σ[(pixel_value - mean_pixel_value)²]
color_variance_mean = (variance_red + variance_green + variance_blue) / 3
```

#### **Code Implementation:**
```python
# Calculate color variance across all channels
color_variance = np.var(img, axis=(0, 1))  # Variance for each channel
color_variance_mean = np.mean(color_variance)  # Average variance
```

#### **Example Calculation:**
```
For 128×128 image:
variance_red = np.var(red_channel) = 67.5
variance_green = np.var(green_channel) = 89.2
variance_blue = np.var(blue_channel) = 45.8
color_variance_mean = (67.5 + 89.2 + 45.8) / 3 = 67.5
```

#### **Biological Significance:**
- **High variance**: Irregular color patterns (disease, stress)
- **Low variance**: Uniform color distribution (healthy)

---

### **7. Brightness Mean**

#### **Mathematical Formula:**
```
# Grayscale conversion (weighted average)
gray_value = 0.299×R + 0.587×G + 0.114×B
brightness_mean = (1/N) × Σ(gray_value)
```

#### **Code Implementation:**
```python
# Convert to grayscale and calculate mean
brightness_mean = np.mean(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
```

#### **Example Calculation:**
```
RGB pixel: [120, 150, 80]
gray_value = 0.299×120 + 0.587×150 + 0.114×80 = 35.88 + 88.05 + 9.12 = 133.05
brightness_mean = average of all gray values
```

#### **Biological Significance:**
- **High brightness**: Healthy, well-lit leaves
- **Low brightness**: Dark, diseased, or shaded areas

---

### **8. Contrast Ratio**

#### **Mathematical Formula:**
```
contrast_ratio = std_deviation / (mean_value + ε)
```
Where ε = 1e-8 (small constant to avoid division by zero)

#### **Code Implementation:**
```python
# Calculate contrast ratio
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
contrast_ratio = np.std(gray) / (np.mean(gray) + 1e-8)
```

#### **Example Calculation:**
```
gray_mean = 133.05
gray_std = 25.8
contrast_ratio = 25.8 / (133.05 + 1e-8) = 0.194
```

#### **Biological Significance:**
- **High contrast**: Sharp color differences (disease spots)
- **Low contrast**: Uniform appearance (healthy)

---

## 📊 Color Ratio Features

### **9. Green-Red Ratio**

#### **Mathematical Formula:**
```
green_red_ratio = mean_green / (mean_red + ε)
```

#### **Code Implementation:**
```python
# Calculate color ratios
red_mean = np.mean(img[:, :, 0])
green_mean = np.mean(img[:, :, 1])
blue_mean = np.mean(img[:, :, 2])

green_red_ratio = green_mean / (red_mean + 1e-8)
```

#### **Example Calculation:**
```
mean_green = 150.2
mean_red = 120.5
green_red_ratio = 150.2 / (120.5 + 1e-8) = 1.246
```

#### **Biological Significance:**
- **Ratio > 1.5**: Healthy chlorophyll dominance
- **Ratio < 1.2**: Chlorophyll deficiency
- **Ratio < 1.0**: Severe chlorosis

---

### **10. Blue-Red Ratio**

#### **Mathematical Formula:**
```
blue_red_ratio = mean_blue / (mean_red + ε)
```

#### **Code Implementation:**
```python
blue_red_ratio = blue_mean / (red_mean + 1e-8)
```

#### **Example Calculation:**
```
mean_blue = 85.3
mean_red = 120.5
blue_red_ratio = 85.3 / (120.5 + 1e-8) = 0.708
```

#### **Biological Significance:**
- **High ratio**: Blue pigment dominance (stress response)
- **Low ratio**: Red pigment dominance (carotenoids)

---

## 🎯 Color Entropy

### **11. Color Entropy**

#### **Mathematical Formula:**
```
# Histogram calculation
hist[i,j,k] = count of pixels with RGB values [i,j,k]

# Normalize histogram
p[i,j,k] = hist[i,j,k] / total_pixels

# Calculate entropy
entropy = -Σ(p[i,j,k] × log₂(p[i,j,k]))
```

#### **Code Implementation:**
```python
# Calculate color histogram
hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
hist = hist.flatten()

# Normalize histogram
hist = hist / np.sum(hist)

# Calculate entropy
color_entropy = -np.sum(hist * np.log2(hist + 1e-8))
```

#### **Example Calculation:**
```
8×8×8 histogram = 512 bins
hist = [0.001, 0.002, 0.001, 0.003, ...] (512 values)
entropy = -(0.001×log₂(0.001) + 0.002×log₂(0.002) + ...) = 6.8
```

#### **Biological Significance:**
- **High entropy**: Complex color patterns (disease, stress)
- **Low entropy**: Simple, uniform colors (healthy)

---

## 🔍 Edge Features

### **12. Edge Density**

#### **Mathematical Formula:**
```
# Canny edge detection
edges = canny(gray_image, low_threshold=50, high_threshold=150)

# Edge density
edge_density = (number_of_edge_pixels) / (total_pixels)
```

#### **Code Implementation:**
```python
# Apply Canny edge detection
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(gray, 50, 150)

# Calculate edge density
edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
```

#### **Example Calculation:**
```
Image size: 128×128 = 16,384 pixels
Edge pixels: 2,456
edge_density = 2,456 / 16,384 = 0.15 (15%)
```

#### **Biological Significance:**
- **High edge density**: Physical damage, disease spots
- **Low edge density**: Smooth, healthy surface

---

## 📈 Feature Calculation Summary

| **Feature** | **Formula** | **Range** | **Biological Meaning** |
|-------------|-------------|-----------|----------------------|
| mean_green | Σ(green)/N | 0-255 | Chlorophyll content |
| mean_value | Σ(brightness)/N | 0-255 | Leaf brightness |
| mean_saturation | Σ(saturation)/N | 0-255 | Color intensity |
| green_red_ratio | green/red | 0-∞ | Chlorophyll dominance |
| color_variance | Σ(pixel-mean)²/N | 0-∞ | Color uniformity |
| color_entropy | -Σ(p×log₂(p)) | 0-8 | Color complexity |
| edge_density | edge_pixels/total | 0-1 | Physical damage |

---

## 🚀 Practical Implementation Example

```python
def calculate_all_features(img):
    """Complete feature calculation example"""
    
    # 1. RGB Features
    red_channel = img[:, :, 0]
    green_channel = img[:, :, 1]
    blue_channel = img[:, :, 2]
    
    mean_red = np.mean(red_channel)
    mean_green = np.mean(green_channel)
    mean_blue = np.mean(blue_channel)
    
    std_red = np.std(red_channel)
    std_green = np.std(green_channel)
    std_blue = np.std(blue_channel)
    
    # 2. HSV Features
    hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_channel = hsv_img[:, :, 0]
    s_channel = hsv_img[:, :, 1]
    v_channel = hsv_img[:, :, 2]
    
    mean_hue = np.mean(h_channel)
    mean_saturation = np.mean(s_channel)
    mean_value = np.mean(v_channel)
    
    # 3. Advanced Features
    color_variance = np.mean(np.var(img, axis=(0, 1)))
    brightness_mean = np.mean(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    
    # 4. Ratios
    green_red_ratio = mean_green / (mean_red + 1e-8)
    blue_red_ratio = mean_blue / (mean_red + 1e-8)
    
    # 5. Entropy
    hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist = hist.flatten() / np.sum(hist)
    color_entropy = -np.sum(hist * np.log2(hist + 1e-8))
    
    return {
        'mean_green': mean_green,
        'mean_value': mean_value,
        'mean_saturation': mean_saturation,
        'green_red_ratio': green_red_ratio,
        'color_variance': color_variance,
        'color_entropy': color_entropy
    }
```

This comprehensive explanation shows how each primary feature is mathematically calculated and what biological significance it holds for detecting defects in lettuce leaves.
