import cv2
import numpy as np

# 01 Apply Binary Thresholding to an image
# Read the image
cat_image = cv2.imread('Images/images/cat-01.jpg', cv2.IMREAD_GRAYSCALE)
# Apply binary thresholding with a threshold value of 127
_, binary_threshold = cv2.threshold(cat_image, 127, 255, cv2.THRESH_BINARY)
# Display the binary thresholded image
cv2.imshow('Binary Thresholded Cat Image', binary_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 02 Apply Adaptive Thresholding to an image
# Apply adaptive thresholding using mean method
adaptive_threshold_mean = cv2.adaptiveThreshold(cat_image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
# Display the adaptive thresholded image (mean method)
cv2.imshow('Adaptive Thresholded Cat Image (Mean)', adaptive_threshold_mean)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 03 Apply adaptive thresholding using Gaussian method
adaptive_threshold_gaussian = cv2.adaptiveThreshold(cat_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
# Display the adaptive thresholded image (Gaussian method)
cv2.imshow('Adaptive Thresholded Cat Image (Gaussian)', adaptive_threshold_gaussian)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 04 Apply Otsu's Thresholding to an image
# Apply Otsu's thresholding
_, otsu_threshold = cv2.threshold(cat_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# Display the Otsu's thresholded image
cv2.imshow("Otsu's Thresholded Cat Image", otsu_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 05 Apply Inverse Binary Thresholding to an image
# Apply inverse binary thresholding with a threshold value of 127
_, inverse_binary_threshold = cv2.threshold(cat_image, 127, 255, cv2.THRESH_BINARY_INV)
# Display the inverse binary thresholded image
cv2.imshow('Inverse Binary Thresholded Cat Image', inverse_binary_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 06 Apply Truncated Thresholding to an image
# Apply truncated thresholding with a threshold value of 127
_, truncated_threshold = cv2.threshold(cat_image, 127, 255, cv2.THRESH_TRUNC)
# Display the truncated thresholded image
cv2.imshow('Truncated Thresholded Cat Image', truncated_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 07 Apply To Zero Thresholding to an image
# Apply to zero thresholding with a threshold value of 127
_, to_zero_threshold = cv2.threshold(cat_image, 127, 255, cv2.THRESH_TOZERO)
# Display the to zero thresholded image
cv2.imshow('To Zero Thresholded Cat Image', to_zero_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()


# 08 Apply To Zero Inverse Thresholding to an image
# Apply to zero inverse thresholding with a threshold value of 127
_, to_zero_inverse_threshold = cv2.threshold(cat_image, 127, 255, cv2.THRESH_TOZERO_INV)
# Display the to zero inverse thresholded image
cv2.imshow('To Zero Inverse Thresholded Cat Image', to_zero_inverse_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 09 Apply Multi-level Thresholding to an image
# Apply multi-level thresholding with thresholds at 85 and 170
_, multi_level_threshold = cv2.threshold(cat_image, 85, 255, cv2.THRESH_BINARY)
_, multi_level_threshold2 = cv2.threshold(cat_image, 170,   255, cv2.THRESH_BINARY)
# Combine the two thresholded images
multi_level_combined = cv2.bitwise_or(multi_level_threshold, multi_level_threshold2)
# Display the multi-level thresholded image
cv2.imshow('Multi-level Thresholded Cat Image', multi_level_combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 10 Apply Color Thresholding to an image
# Read the image in color
cat_image_color = cv2.imread('Images/images/cat-01.jpg')
# Convert the image to HSV color space
hsv_image = cv2.cvtColor(cat_image_color, cv2.COLOR_BGR2HSV)
# Define lower and upper bounds for color thresholding (e.g., for a specific color range)
lower_bound = np.array([0, 50, 50])
upper_bound = np.array([10, 255, 255])
# Apply color thresholding using inRange function
color_threshold = cv2.inRange(hsv_image, lower_bound, upper_bound)
# Display the color thresholded image
cv2.imshow('Color Thresholded Cat Image', color_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 11 Apply Inverse Color Thresholding to an image
# Apply inverse color thresholding using inRange function
inverse_color_threshold = cv2.bitwise_not(color_threshold)
# Display the inverse color thresholded image
cv2.imshow('Inverse Color Thresholded Cat Image', inverse_color_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()

