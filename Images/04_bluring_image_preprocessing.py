import cv2
import numpy as np

# 01 Apply Simple Blur to an image
# Read the image
cat_image = cv2.imread('Images/images/cat-01.jpg')
# Apply simple blur using a 5x5 kernel
simple_blur = cv2.blur(cat_image, (5, 5))
# Display the simple blurred image
cv2.imshow('Simple Blurred Cat Image', simple_blur)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 02 Apply Gaussian Blur to an image
# Apply Gaussian blur using a 5x5 kernel
gaussian_blur = cv2.GaussianBlur(cat_image, (5, 5   ), 0)
# Display the Gaussian blurred image
cv2.imshow('Gaussian Blurred Cat Image', gaussian_blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 03 Apply Median Blur to an image
# Apply median blur using a kernel size of 5
median_blur = cv2.medianBlur(cat_image, 5)
# Display the median blurred image
cv2.imshow('Median Blurred Cat Image', median_blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 04 Apply Bilateral Filter to an image
# Apply bilateral filter with diameter 9, sigmaColor 75, and sigmaSpace 75
bilateral_filter = cv2.bilateralFilter(cat_image, 9, 75, 75)
# Display the bilateral filtered image
cv2.imshow('Bilateral Filtered Cat Image', bilateral_filter)
cv2.waitKey(0)
cv2.destroyAllWindows() 