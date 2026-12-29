import cv2
import numpy as np

# 01 Convert an image to grayscale
# Read the image
cat_image = cv2.imread('Images/images/cat-01.jpg')
# Convert the image to grayscale
gray_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2GRAY)
# Display the grayscale image
cv2.imshow('Grayscale Cat Image', gray_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 02 Convert an image to HSV color space
# Convert the image to HSV color space
hsv_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2HSV)
# Display the HSV image
cv2.imshow('HSV Cat Image', hsv_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 03 Convert an image to LAB color space
# Convert the image to LAB color space
lab_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2LAB)
# Display the LAB image
cv2.imshow('LAB Cat Image', lab_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 04 Convert an image to YUV color space
# Convert the image to YUV color space
yuv_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2YUV)
# Display the YUV image
cv2.imshow('YUV Cat Image', yuv_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 05 Convert an image to XYZ color space
# Convert the image to XYZ color space
xyz_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2XYZ)
# Display the XYZ image
cv2.imshow('XYZ Cat Image', xyz_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 06 Convert an image to HLS color space
# Convert the image to HLS color space
hls_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2HLS)
# Display the HLS image 
cv2.imshow('HLS Cat Image', hls_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 07 Convert an image to CMYK color space
# Note: OpenCV does not have a direct conversion to CMYK, so we will convert to RGB first and then to CMYK
# Convert the image to RGB color space
rgb_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2RGB)
# Convert the RGB image to CMYK color space
def rgb_to_cmyk(rgb):
    cmyk = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    cmyk[..., 0] = 255 - rgb[..., 0]  # Cyan
    cmyk[..., 1] = 255 - rgb[..., 1]  # Magenta
    cmyk[..., 2] = 255 - rgb[..., 2]  # Yellow
    cmyk[..., 3] = np.minimum(cmyk[..., 0], np.minimum(cmyk[..., 1], cmyk[..., 2]))  # Black
    return cmyk

cmyk_image = rgb_to_cmyk(rgb_image)
# Display the CMYK image
cv2.imshow('CMYK Cat Image', cmyk_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 08 Convert an image to Grayscale and apply histogram equalization
# Convert the image to grayscale
gray_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2GRAY)
# Apply histogram equalization
equalized_image = cv2.equalizeHist(gray_image)
# Display the equalized image
cv2.imshow('Equalized Grayscale Cat Image', equalized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 09 Convert an image to Grayscale and apply adaptive histogram equalization (CLAHE)
# Create a CLAHE object (Arguments are optional)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# Apply CLAHE to the grayscale image
clahe_image = clahe.apply(gray_image)
# Display the CLAHE image
cv2.imshow('CLAHE Grayscale Cat Image', clahe_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 10 Convert an image to Grayscale and apply Contrast Limited Adaptive Histogram Equalization (CLAHE) with different parameters
# Create a CLAHE object with different parameters
clahe_custom = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16, 16))
# Apply CLAHE to the grayscale image
clahe_custom_image = clahe_custom.apply(gray_image)     
# Display the custom CLAHE image
cv2.imshow('Custom CLAHE Grayscale Cat Image', clahe_custom_image)
cv2.waitKey(0)
cv2.destroyAllWindows()         

# 11 Convert an image to RGB and apply color normalization
# Convert the image to RGB color space
rgb_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2RGB)
# Normalize the RGB image to the range [0, 1]
normalized_rgb_image = rgb_image / 255.0
# Display the normalized RGB image (convert to uint8 for display)
cv2.imshow('Normalized RGB Cat Image', (normalized_rgb_image * 255).astype(np.uint8))
cv2.waitKey(0)
cv2.destroyAllWindows()

