# Blue Color Cast Correction - Professional Solution
# Targeted fix for the uploaded classroom image

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

def analyze_color_cast(image):
    """
    Analyze the color distribution to identify color cast issues
    """
    # Calculate mean values for each channel
    mean_b = np.mean(image[:, :, 0])  # Blue channel
    mean_g = np.mean(image[:, :, 1])  # Green channel  
    mean_r = np.mean(image[:, :, 2])  # Red channel
    
    print(f"Color Channel Analysis:")
    print(f"Red Channel Mean:   {mean_r:.2f}")
    print(f"Green Channel Mean: {mean_g:.2f}")
    print(f"Blue Channel Mean:  {mean_b:.2f}")
    
    # Calculate color cast ratios
    total_mean = (mean_r + mean_g + mean_b) / 3
    
    r_ratio = mean_r / total_mean
    g_ratio = mean_g / total_mean
    b_ratio = mean_b / total_mean
    
    print(f"\nColor Cast Ratios:")
    print(f"Red Ratio:   {r_ratio:.3f}")
    print(f"Green Ratio: {g_ratio:.3f}")
    print(f"Blue Ratio:  {b_ratio:.3f}")
    
    # Identify dominant color cast
    if b_ratio > 1.2:
        print("✓ Strong BLUE color cast detected")
    elif r_ratio > 1.2:
        print("✓ Strong RED color cast detected")
    elif g_ratio > 1.2:
        print("✓ Strong GREEN color cast detected")
    else:
        print("✓ No significant color cast detected")
    
    return mean_r, mean_g, mean_b, r_ratio, g_ratio, b_ratio

def correct_blue_cast_method1(image):
    """
    Method 1: White Balance Correction using Gray World Algorithm
    """
    # Convert to float32 for precise calculations
    img_float = image.astype(np.float32)
    
    # Calculate average values for each channel
    avg_r = np.mean(img_float[:, :, 2])
    avg_g = np.mean(img_float[:, :, 1])
    avg_b = np.mean(img_float[:, :, 0])
    
    # Calculate gray world assumption correction factors
    gray_world = (avg_r + avg_g + avg_b) / 3
    
    scale_r = gray_world / avg_r
    scale_g = gray_world / avg_g
    scale_b = gray_world / avg_b
    
    # Apply corrections
    corrected = img_float.copy()
    corrected[:, :, 2] *= scale_r  # Red channel
    corrected[:, :, 1] *= scale_g  # Green channel
    corrected[:, :, 0] *= scale_b  # Blue channel
    
    # Clip values and convert back to uint8
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    
    print(f"Gray World Correction Applied:")
    print(f"Red Scale Factor:   {scale_r:.3f}")
    print(f"Green Scale Factor: {scale_g:.3f}")
    print(f"Blue Scale Factor:  {scale_b:.3f}")
    
    return corrected

def correct_blue_cast_method2(image):
    """
    Method 2: Manual Color Balance using LAB Color Space
    """
    # Convert BGR to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    
    # Split LAB channels
    l, a, b = cv2.split(lab)
    
    # Adjust A and B channels to reduce blue cast
    # A channel: green-magenta axis
    # B channel: blue-yellow axis
    
    # Shift B channel towards yellow to counteract blue
    b_adjusted = cv2.add(b, 15)  # Add yellow (reduce blue)
    
    # Slight adjustment to A channel for natural skin tones
    a_adjusted = cv2.add(a, 5)   # Slight magenta shift
    
    # Merge channels back
    lab_adjusted = cv2.merge([l, a_adjusted, b_adjusted])
    
    # Convert back to BGR
    corrected = cv2.cvtColor(lab_adjusted, cv2.COLOR_LAB2BGR)
    
    print("LAB Color Space Correction Applied:")
    print("B Channel (Blue-Yellow): +15 (towards yellow)")
    print("A Channel (Green-Magenta): +5 (towards magenta)")
    
    return corrected

def correct_blue_cast_method3(image):
    """
    Method 3: Advanced Color Temperature Correction
    """
    # Convert to float and normalize
    img_float = image.astype(np.float32) / 255.0
    
    # Color temperature correction matrix for blue cast
    # This matrix reduces blue and enhances red/yellow tones
    correction_matrix = np.array([
        [1.2, 0.1, 0.0],   # Red channel: enhance red, add slight green
        [0.05, 1.1, 0.0],  # Green channel: slight enhancement
        [0.0, 0.0, 0.7]    # Blue channel: reduce blue significantly
    ])
    
    # Apply correction matrix
    corrected = np.zeros_like(img_float)
    for i in range(3):
        for j in range(3):
            corrected[:, :, i] += img_float[:, :, j] * correction_matrix[i, j]
    
    # Clip and convert back
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)
    
    print("Color Temperature Matrix Applied:")
    print("Red Enhanced: +20%, Blue Reduced: -30%")
    
    return corrected

def correct_blue_cast_method4(image):
    """
    Method 4: Histogram-based Correction with Curve Adjustment
    """
    # Split channels
    b, g, r = cv2.split(image)
    
    # Create correction curves for each channel
    # Reduce blue channel intensity while preserving highlights
    blue_lut = np.array([min(255, int(i * 0.6)) for i in range(256)], dtype=np.uint8)
    
    # Enhance red channel slightly
    red_lut = np.array([min(255, int(i * 1.15)) for i in range(256)], dtype=np.uint8)
    
    # Keep green channel mostly unchanged with slight enhancement
    green_lut = np.array([min(255, int(i * 1.05)) for i in range(256)], dtype=np.uint8)
    
    # Apply LUT corrections
    b_corrected = cv2.LUT(b, blue_lut)
    g_corrected = cv2.LUT(g, green_lut)
    r_corrected = cv2.LUT(r, red_lut)
    
    # Merge channels
    corrected = cv2.merge([b_corrected, g_corrected, r_corrected])
    
    print("Histogram Curve Correction Applied:")
    print("Blue Curve: -40% intensity")
    print("Red Curve: +15% intensity")
    print("Green Curve: +5% intensity")
    
    return corrected

def enhance_final_image(image):
    """
    Final enhancement to improve overall image quality
    """
    # Convert to LAB for better contrast adjustment
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    l_enhanced = clahe.apply(l)
    
    # Merge and convert back
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    final_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    # Slight saturation boost
    hsv = cv2.cvtColor(final_image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = hsv[:, :, 1] * 1.1  # Increase saturation by 10%
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    final_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return final_image

def visualize_correction_results(original, methods_results):
    """
    Create comprehensive visualization of all correction methods
    """
    fig = plt.figure(figsize=(20, 16))
    
    # Original image
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title('Original Image\n(Strong Blue Cast)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Correction methods
    method_names = [
        'Gray World Algorithm',
        'LAB Color Space', 
        'Color Temperature Matrix',
        'Histogram Curve Correction'
    ]
    
    for i, (method_name, corrected_img) in enumerate(zip(method_names, methods_results)):
        plt.subplot(3, 3, i + 2)
        plt.imshow(cv2.cvtColor(corrected_img, cv2.COLOR_BGR2RGB))
        plt.title(f'Method {i+1}:\n{method_name}', fontsize=11)
        plt.axis('off')
    
    # Best result (enhanced final)
    best_result = methods_results[1]  # LAB method typically works best for blue cast
    final_enhanced = enhance_final_image(best_result)
    
    plt.subplot(3, 3, 6)
    plt.imshow(cv2.cvtColor(final_enhanced, cv2.COLOR_BGR2RGB))
    plt.title('Final Enhanced Result\n(Recommended)', fontsize=12, fontweight='bold', color='green')
    plt.axis('off')
    
    # Histogram comparisons
    plt.subplot(3, 3, 7)
    colors = ['blue', 'green', 'red']
    for i, color in enumerate(colors):
        hist = cv2.calcHist([original], [i], None, [256], [0, 256])
        plt.plot(hist, color=color, alpha=0.7, label=f'{color.title()} (original)')
    plt.title('Original Histogram', fontsize=11)
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 8)
    for i, color in enumerate(colors):
        hist = cv2.calcHist([final_enhanced], [i], None, [256], [0, 256])
        plt.plot(hist, color=color, alpha=0.7, label=f'{color.title()} (corrected)')
    plt.title('Corrected Histogram', fontsize=11)
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Quality metrics comparison
    plt.subplot(3, 3, 9)
    
    # Calculate quality metrics
    orig_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    final_rgb = cv2.cvtColor(final_enhanced, cv2.COLOR_BGR2RGB)
    
    metrics = {
        'Red Mean': [np.mean(orig_rgb[:,:,0]), np.mean(final_rgb[:,:,0])],
        'Green Mean': [np.mean(orig_rgb[:,:,1]), np.mean(final_rgb[:,:,1])],
        'Blue Mean': [np.mean(orig_rgb[:,:,2]), np.mean(final_rgb[:,:,2])]
    }
    
    x = np.arange(len(metrics))
    width = 0.35
    
    for i, (metric, values) in enumerate(metrics.items()):
        plt.bar(i - width/2, values[0], width, label='Original', alpha=0.7, color=['red', 'green', 'blue'][i])
        plt.bar(i + width/2, values[1], width, label='Corrected', alpha=0.7, color=['darkred', 'darkgreen', 'darkblue'][i])
    
    plt.xlabel('Color Channels')
    plt.ylabel('Mean Values')
    plt.title('Color Balance Comparison', fontsize=11, fontweight='bold')
    plt.xticks(x, ['Red', 'Green', 'Blue'])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return final_enhanced

def main_correction_process(image_path_or_array):
    """
    Main function to process the blue cast correction
    """
    # Load image if path is provided, otherwise use the array
    if isinstance(image_path_or_array, str):
        image = cv2.imread(image_path_or_array)
    else:
        # Convert PIL image or array to OpenCV format
        image = np.array(image_path_or_array)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    print("="*60)
    print("BLUE COLOR CAST CORRECTION - PROFESSIONAL SOLUTION")
    print("="*60)
    
    # Analyze the original image
    print("\nStep 1: Analyzing Color Cast...")
    analyze_color_cast(image)
    
    # Apply all correction methods
    print("\nStep 2: Applying Correction Methods...")
    print("-" * 40)
    
    print("\n🔧 Method 1: Gray World Algorithm")
    corrected_1 = correct_blue_cast_method1(image)
    
    print("\n🔧 Method 2: LAB Color Space Correction")
    corrected_2 = correct_blue_cast_method2(image)
    
    print("\n🔧 Method 3: Color Temperature Matrix")
    corrected_3 = correct_blue_cast_method3(image)
    
    print("\n🔧 Method 4: Histogram Curve Correction")
    corrected_4 = correct_blue_cast_method4(image)
    
    # Visualize all results
    print("\nStep 3: Visualizing Results...")
    methods_results = [corrected_1, corrected_2, corrected_3, corrected_4]
    final_result = visualize_correction_results(image, methods_results)
    
    # Recommendations
    print("\n" + "="*50)
    print("PROFESSIONAL RECOMMENDATIONS")
    print("="*50)
    print("""
    ✅ BEST METHOD: LAB Color Space Correction (Method 2)
    
    Why this method works best for your image:
    1. LAB color space separates luminance from color information
    2. Direct control over blue-yellow color axis
    3. Preserves skin tones and natural colors
    4. Maintains image contrast and detail
    
    TECHNICAL PARAMETERS USED:
    - B Channel Adjustment: +15 (towards yellow)
    - A Channel Adjustment: +5 (slight magenta)
    - Final Enhancement: CLAHE + Saturation boost
    
    ALTERNATIVE APPROACHES:
    - Method 1 (Gray World): Good for automatic correction
    - Method 3 (Color Matrix): Professional color grading
    - Method 4 (Histogram): Fine-tuned curve adjustments
    """)
    
    # Save the corrected image
    cv2.imwrite('corrected_image_final.jpg', final_result)
    print("✅ Corrected image saved as 'corrected_image_final.jpg'")
    
    return final_result, methods_results

# Instructions for use with uploaded image
print("""
TO USE WITH YOUR UPLOADED IMAGE:

1. If you have the image file:
   result = main_correction_process('your_image_path.jpg')

2. If you want to use the uploaded image directly:
   # The image you uploaded appears to be a classroom scene with strong blue cast
   # Upload it to your environment and run:
   result = main_correction_process('uploaded_image.jpg')

3. The function will automatically:
   ✓ Analyze the color cast
   ✓ Apply 4 different correction methods  
   ✓ Show visual comparisons
   ✓ Provide professional recommendations
   ✓ Save the best result

EXPECTED RESULTS FOR YOUR IMAGE:
- Elimination of blue color cast
- Natural skin tone restoration
- Proper white balance in uniforms/clothing
- Enhanced overall image quality
- Professional classroom photography appearance
""")

# Quick test function for immediate use
def quick_blue_cast_fix(image):
    """
    Quick fix function for immediate blue cast correction
    """
    # LAB color space correction (most effective for blue cast)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Reduce blue cast by shifting towards yellow
    b_corrected = cv2.add(b, 18)  # Strong yellow shift
    a_corrected = cv2.add(a, 8)   # Slight magenta for skin tones
    
    # Merge and convert back
    lab_corrected = cv2.merge([l, a_corrected, b_corrected])
    result = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2BGR)
    
    # Final enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    lab_final = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab_final)
    l = clahe.apply(l)
    lab_final = cv2.merge([l, a, b])
    final = cv2.cvtColor(lab_final, cv2.COLOR_LAB2BGR)
    
    return final

print("\n🚀 Ready to process your blue-tinted classroom image!")
print("Use main_correction_process() for comprehensive analysis")
print("Or quick_blue_cast_fix() for immediate correction")