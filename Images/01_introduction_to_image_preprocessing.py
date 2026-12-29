import cv2
# Read an image using OpenCV
cat_image = cv2.imread('Images/images/cat-01.jpg')
# Display image information
print(type(cat_image))  # Output: <class 'numpy.ndarray'>
print(cat_image.shape) # Output: (height, width, channels)
#Write the image to a new file
cv2.imwrite('Images/images/cat-01-copy.jpg', cat_image)
# Display the image using OpenCV
cv2.imshow('Cat Image', cat_image)
# Wait for a key press and close the image window
cv2.waitKey(0)
cv2.destroyAllWindows()