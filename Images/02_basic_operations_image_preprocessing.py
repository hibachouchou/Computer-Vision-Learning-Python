import cv2
import numpy as np

# 01 Resize an image
# Read an image using OpenCV
cat_image = cv2.imread('Images/images/cat-01.jpg')
# Resize the image to a specific width and height
resized_image = cv2.resize(cat_image, (200, 200))
# Display the resized image
cv2.imshow('Resized Cat Image', resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 02 Crop an image
# Crop the image to a specific region (y1:y2, x1:x2)
cropped_image = cat_image[50:250, 100:300]
# Display the cropped image
cv2.imshow('Cropped Cat Image', cropped_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 03 Rotate an image
# Get the image dimensions
(h, w) = cat_image.shape[:2]
# Calculate the center of the image
center = (w // 2, h // 2)
# Define the rotation matrix (rotate by 45 degrees)
rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
# Rotate the image
rotated_image = cv2.warpAffine(cat_image, rotation_matrix, (w, h))
# Display the rotated image
cv2.imshow('Rotated Cat Image', rotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()     

# 04 Flip an image
# Flip the image horizontally
flipped_image = cv2.flip(cat_image, 1)
# Display the flipped image
cv2.imshow('Flipped Cat Image', flipped_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 05 Image translation
# Define the translation matrix (shift right by 50 pixels and down by 30 pixels)
translation_matrix = np.float32([[1, 0, 50], [0, 1, 30]])
# Translate the image
translated_image = cv2.warpAffine(cat_image, translation_matrix, (w, h))
# Display the translated image
cv2.imshow('Translated Cat Image', translated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 06 Image shearing
# Define the shearing matrix (shear in x-direction)
shearing_matrix = np.float32([[1, 0.5, 0], [0, 1, 0]])
# Shear the image
sheared_image = cv2.warpAffine(cat_image, shearing_matrix, (w, h))
# Display the sheared image
cv2.imshow('Sheared Cat Image', sheared_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 07 Image Normalization
# Normalize the image to the range [0, 1]
normalized_image = cat_image / 255.0
# Display the normalized image (convert to uint8 for display)
cv2.imshow('Normalized Cat Image', (normalized_image * 255).astype(np.uint8))
cv2.waitKey(0)
cv2.destroyAllWindows()

# 08 Edge Detection of an image
# Convert the image to grayscale
gray_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2GRAY)
# Apply Canny edge detection
edges = cv2.Canny(gray_image, 100, 200)
# Display the edges
cv2.imshow('Edges of Cat Image', edges)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 08 Image Blurring
# Apply Gaussian blur to the image
blurred_image = cv2.GaussianBlur(cat_image, (15, 15), 0)
# Display the blurred image
cv2.imshow('Blurred Cat Image', blurred_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 09 Morphological Operations
# Convert the image to grayscale
gray_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2GRAY)
# Apply binary thresholding
_, binary_image = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)
# Define a kernel for morphological operations
kernel = np.ones((5, 5), np.uint8)
# Apply morphological opening (erosion followed by dilation)
opened_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
# Display the opened image
cv2.imshow('Opened Cat Image', opened_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

dilated_image = cv2.morphologyEx(binary_image, cv2.MORPH_DILATE, kernel)
# Display the dilated image
cv2.imshow('Dilated Cat Image', dilated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

eroded_image = cv2.morphologyEx(binary_image, cv2.MORPH_ERODE, kernel)
# Display the eroded image
cv2.imshow('Eroded Cat Image', eroded_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

