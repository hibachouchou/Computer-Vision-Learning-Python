import cv2
import numpy as np

# 01 Apply Gaussian Blur to an image
# Read the image
cat_image = cv2.imread('Images/images/cat-01.jpg')
# Apply Gaussian blur using a 5x5 kernel
gaussian_blur = cv2.GaussianBlur(cat_image, (5, 5), 0)
# Display the Gaussian blurred image
cv2.imshow('Gaussian Blurred Cat Image', gaussian_blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 02 Apply Canny Edge Detection to an image
# Apply Canny edge detection with thresholds 100 and 200
edges = cv2.Canny(gaussian_blur, 100, 200)
# Display the edges
cv2.imshow('Edges of Cat Image', edges)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 03 Apply Sobel Edge Detection to an image
# Convert the image to grayscale
gray_image = cv2.cvtColor(cat_image, cv2.COLOR_BGR2GRAY)
# Apply Sobel edge detection in the x direction
sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=5)
# Apply Sobel edge detection in the y direction
sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=5)
# Combine the Sobel x and y edges
sobel_edges = cv2.magnitude(sobel_x, sobel_y)
# Convert the edges to uint8
sobel_edges = np.uint8(sobel_edges)
# Display the Sobel edges
cv2.imshow('Sobel Edges of Cat Image', sobel_edges)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 04 Apply Laplacian Edge Detection to an image
# Apply Laplacian edge detection
laplacian_edges = cv2.Laplacian(gray_image, cv2.CV_64F)
# Convert the edges to uint8
laplacian_edges = np.uint8(np.absolute(laplacian_edges))
# Display the Laplacian edges
cv2.imshow('Laplacian Edges of Cat Image', laplacian_edges)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 05 Apply Prewitt Edge Detection to an image
# Define Prewitt kernels
prewitt_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
prewitt_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
# Apply Prewitt edge detection in the x direction
prewitt_edges_x = cv2.filter2D(gray_image, -1, prewitt_x)
# Apply Prewitt edge detection in the y direction
prewitt_edges_y = cv2.filter2D(gray_image, -1, prewitt_y)
# Combine the Prewitt x and y edges
prewitt_edges = cv2.magnitude(prewitt_edges_x.astype(np.float32), prewitt_edges_y.astype(np.float32))
# Convert the edges to uint8
prewitt_edges = np.uint8(prewitt_edges)
# Display the Prewitt edges
cv2.imshow('Prewitt Edges of Cat Image', prewitt_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 06 Apply Roberts Edge Detection to an image
# Define Roberts kernels
roberts_x = np.array([[1, 0], [0, -1]])
roberts_y = np.array([[0, 1], [-1, 0]])
# Apply Roberts edge detection in the x direction
roberts_edges_x = cv2.filter2D(gray_image, -1, roberts_x)
# Apply Roberts edge detection in the y direction
roberts_edges_y = cv2.filter2D(gray_image, -1, roberts_y)
# Combine the Roberts x and y edges
roberts_edges = cv2.magnitude(roberts_edges_x.astype(np.float32), roberts_edges_y.astype(np.float32))
# Convert the edges to uint8
roberts_edges = np.uint8(roberts_edges)
# Display the Roberts edges
cv2.imshow('Roberts Edges of Cat Image', roberts_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 07 Apply Scharr Edge Detection to an image
# Apply Scharr edge detection in the x direction
scharr_x = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
# Apply Scharr edge detection in the y direction
scharr_y = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
# Combine the Scharr x and y edges
scharr_edges = cv2.magnitude(scharr_x, scharr_y)
# Convert the edges to uint8
scharr_edges = np.uint8(scharr_edges)
# Display the Scharr edges
cv2.imshow('Scharr Edges of Cat Image', scharr_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 08 Apply Canny Edge Detection with different thresholds to an image
# Apply Canny edge detection with thresholds 50 and 150
edges_low_threshold = cv2.Canny(gaussian_blur, 50, 150)
# Display the edges with low thresholds
cv2.imshow('Edges of Cat Image (Low Thresholds)', edges_low_threshold)
cv2.waitKey(0)
cv2.destroyAllWindows() 
