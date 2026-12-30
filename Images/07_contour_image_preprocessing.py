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

# 03 Find Contours in the edge-detected image
# Find contours in the edge-detected image
contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Draw the contours on the original image
contour_image = cat_image.copy()
cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
# Display the contour image
cv2.imshow('Contour Image', contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 04 Draw bounding boxes around the contours
# Draw bounding boxes around the contours on the original image
bounding_box_image = cat_image.copy()
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(bounding_box_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
# Display the bounding box image
cv2.imshow('Bounding Box Image', bounding_box_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 05 Draw minimum enclosing circles around the contours
# Draw minimum enclosing circles around the contours on the original image
min_enclosing_circle_image = cat_image.copy()
for contour in contours:
    (x, y), radius = cv2.minEnclosingCircle(contour)
    center = (int(x), int(y))
    radius = int(radius)
    cv2.circle(min_enclosing_circle_image, center, radius, (0, 0, 255), 2)
# Display the minimum enclosing circle image
cv2.imshow('Minimum Enclosing Circle Image', min_enclosing_circle_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 06 Draw convex hulls around the contours
# Draw convex hulls around the contours on the original image
convex_hull_image = cat_image.copy()
for contour in contours:
    hull = cv2.convexHull(contour)
    cv2.drawContours(convex_hull_image, [hull], 0, (255, 255, 0), 2)
# Display the convex hull image
cv2.imshow('Convex Hull Image', convex_hull_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 07 Draw approximated polygons around the contours
# Draw approximated polygons around the contours on the original image
approx_polygon_image = cat_image.copy()
for contour in contours:
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    cv2.drawContours(approx_polygon_image, [approx], 0, (0, 255, 255), 2)
# Display the approximated polygon image
cv2.imshow('Approximated Polygon Image', approx_polygon_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 08 Draw filled contours on the original image
# Draw filled contours on the original image
filled_contour_image = cat_image.copy()
cv2.drawContours(filled_contour_image, contours, -1, (0, 128, 255), thickness=cv2.FILLED)
# Display the filled contour image
cv2.imshow('Filled Contour Image', filled_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 09 Draw contours with different colors based on their area
# Draw contours with different colors based on their area on the original image
colored_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    if area < 100:
        color = (255, 0, 0)  # Blue for small contours
    elif area < 500:
        color = (0, 255, 0)  # Green for medium contours
    else:
        color = (0, 0, 255)  # Red for large contours
    cv2.drawContours(colored_contour_image, [contour], -1, color, 2)
# Display the colored contour image
cv2.imshow('Colored Contour Image', colored_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 10 Draw contours with different thickness based on their perimeter
# Draw contours with different thickness based on their perimeter on the original image
thickness_contour_image = cat_image.copy()
for contour in contours:    
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 50:
        thickness = 1  # Thin for small contours
    elif perimeter < 200:
        thickness = 3  # Medium for medium contours
    else:
        thickness = 5  # Thick for large contours
    cv2.drawContours(thickness_contour_image, [contour], -1, (255, 255, 0), thickness)
# Display the thickness contour image
cv2.imshow('Thickness Contour Image', thickness_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 11 Draw contours with different line types
# Draw contours with different line types on the original image
line_type_contour_image = cat_image.copy()
line_types = [cv2.LINE_4, cv2.LINE_8, cv2.LINE_AA]
for i, contour in enumerate(contours):
    line_type = line_types[i % len(line_types)]
    cv2.drawContours(line_type_contour_image, [contour], -1, (0, 255, 255), 2, lineType=line_type)
# Display the line type contour image
cv2.imshow('Line Type Contour Image', line_type_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 12 Draw contours with different contour retrieval modes
# Draw contours with different contour retrieval modes on the original image
retrieval_modes = [cv2.RETR_EXTERNAL, cv2.RETR_LIST, cv2.RETR_CCOMP, cv2.RETR_TREE]
for mode in retrieval_modes:        
    contours, hierarchy = cv2.findContours(edges, mode, cv2.CHAIN_APPROX_SIMPLE)
    retrieval_mode_contour_image = cat_image.copy()
    cv2.drawContours(retrieval_mode_contour_image, contours, -1, (255, 0, 255), 2)
    # Display the contour image for the current retrieval mode
    cv2.imshow(f'Contour Image (Mode: {mode})', retrieval_mode_contour_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows() 

# 13 Draw contours with different contour approximation methods
# Draw contours with different contour approximation methods on the original image
approximation_methods = [cv2.CHAIN_APPROX_NONE, cv2.CHAIN_APPROX_SIMPLE, cv2.CHAIN_APPROX_TC89_L1, cv2.CHAIN_APPROX_TC89_KCOS]
for method in approximation_methods:    
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, method)
    approximation_method_contour_image = cat_image.copy()
    cv2.drawContours(approximation_method_contour_image, contours, -1, (0, 255, 0), 2)
    # Display the contour image for the current approximation method
    cv2.imshow(f'Contour Image (Method: {method})', approximation_method_contour_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 14 Draw contours with different contour hierarchy levels
# Draw contours with different contour hierarchy levels on the original image
for level in range(3):  # Levels 0, 1, and 2
    hierarchy_level_contour_image = cat_image.copy()
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] == level:  # Check the hierarchy level
            cv2.drawContours(hierarchy_level_contour_image, [contour], -1, (255, 255, 0), 2)
    # Display the contour image for the current hierarchy level
    cv2.imshow(f'Contour Image (Hierarchy Level: {level})', hierarchy_level_contour_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows() 

# 15 Draw contours with different contour areas and perimeters
# Draw contours with different contour areas and perimeters on the original image
area_perimeter_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area < 100 and perimeter < 50:
        color = (255, 0, 0)  # Blue for small contours
    elif area < 500 and perimeter < 200:
        color = (0, 255, 0)  # Green for medium contours
    else:
        color = (0, 0, 255)  # Red for large contours
    cv2.drawContours(area_perimeter_contour_image, [contour], -1, color, 2)
# Display the contour image with different areas and perimeters
cv2.imshow('Contour Image (Area and Perimeter)', area_perimeter_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 16 Draw contours with different contour convexity
# Draw contours with different contour convexity on the original image
convexity_contour_image = cat_image.copy()
for contour in contours:    
    if cv2.isContourConvex(contour):
        color = (0, 255, 0)  # Green for convex contours
    else:
        color = (0, 0, 255)  # Red for non-convex contours
    cv2.drawContours(convexity_contour_image, [contour], -1, color, 2)
# Display the contour image with different convexity
cv2.imshow('Contour Image (Convexity)', convexity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 17 Draw contours with different contour solidity
# Draw contours with different contour solidity on the original image
solidity_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area > 0:
        solidity = float(area) / hull_area
    else:
        solidity = 0
    if solidity > 0.9:
        color = (0, 255, 0)  # Green for high solidity
    elif solidity > 0.5:
        color = (0, 255, 255)  # Yellow for medium solidity
    else:
        color = (0, 0, 255)  # Red for low solidity
    cv2.drawContours(solidity_contour_image, [contour], -1, color, 2)
# Display the contour image with different solidity
cv2.imshow('Contour Image (Solidity)', solidity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 18 Draw contours with different contour aspect ratios
# Draw contours with different contour aspect ratios on the original image
aspect_ratio_contour_image = cat_image.copy()
for contour in contours:    
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0
    if aspect_ratio < 0.5:
        color = (255, 0, 0)  # Blue for tall contours
    elif aspect_ratio < 1.5:
        color = (0, 255, 0)  # Green for square-like contours
    else:
        color = (0, 0, 255)  # Red for wide contours
    cv2.drawContours(aspect_ratio_contour_image, [contour], -1, color, 2)
# Display the contour image with different aspect ratios
cv2.imshow('Contour Image (Aspect Ratio)', aspect_ratio_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 19 Draw contours with different contour orientations
# Draw contours with different contour orientations on the original image
orientation_contour_image = cat_image.copy()
for contour in contours:    
    (x, y), (MA, ma), angle = cv2.fitEllipse(contour) if len(contour) >= 5 else ((0, 0), (0, 0), 0)
    if angle < 45:
        color = (255, 0, 0)  # Blue for low angles
    elif angle < 135:
        color = (0, 255, 0)  # Green for medium angles
    else:
        color = (0, 0, 255)  # Red for high angles
    cv2.drawContours(orientation_contour_image, [contour], -1, color, 2)
# Display the contour image with different orientations
cv2.imshow('Contour Image (Orientation)', orientation_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 20 Draw contours with different contour convexity defects
# Draw contours with different contour convexity defects on the original image
convexity_defect_contour_image = cat_image.copy()
for contour in contours:    
    hull = cv2.convexHull(contour, returnPoints=False)
    if len(hull) > 3:
        defects = cv2.convexityDefects(contour, hull)
        if defects is not None:
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])
                cv2.line(convexity_defect_contour_image, start, end, (0, 255, 0), 2)
                cv2.circle(convexity_defect_contour_image, far, 5, (0, 0, 255), -1)
# Display the contour image with different convexity defects
cv2.imshow('Contour Image (Convexity Defects)', convexity_defect_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 21 Draw contours with different contour moments
# Draw contours with different contour moments on the original image
moments_contour_image = cat_image.copy()
for contour in contours:    
    M = cv2.moments(contour)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        cv2.circle(moments_contour_image, (cx, cy), 5, (255, 0, 255), -1)
# Display the contour image with different moments
cv2.imshow('Contour Image (Moments)', moments_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 22 Draw contours with different contour Hu moments
# Draw contours with different contour Hu moments on the original image
hu_moments_contour_image = cat_image.copy()
for contour in contours:    
    M = cv2.moments(contour)
    huMoments = cv2.HuMoments(M).flatten()
    if huMoments[0] < 0.001:
        color = (255, 0, 0)  # Blue for small Hu moments
    elif huMoments[0] < 0.01:
        color = (0, 255, 0)  # Green for medium Hu moments
    else:
        color = (0, 0, 255)  # Red for large Hu moments
    cv2.drawContours(hu_moments_contour_image, [contour], -1, color, 2)
# Display the contour image with different Hu moments
cv2.imshow('Contour Image (Hu Moments)', hu_moments_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 23 Draw contours with different contour eccentricity
# Draw contours with different contour eccentricity on the original image
eccentricity_contour_image = cat_image.copy()
for contour in contours:    
    (x, y), (MA, ma), angle = cv2.fitEllipse(contour) if len(contour) >= 5 else ((0, 0), (0, 0), 0)
    if MA != 0:
        eccentricity = np.sqrt(1 - (ma / MA) ** 2)
    else:
        eccentricity = 0
    if eccentricity < 0.5:
        color = (255, 0, 0)  # Blue for low eccentricity
    elif eccentricity < 0.9:
        color = (0, 255, 0)  # Green for medium eccentricity
    else:
        color = (0, 0, 255)  # Red for high eccentricity
    cv2.drawContours(eccentricity_contour_image, [contour], -1, color, 2)
# Display the contour image with different eccentricity
cv2.imshow('Contour Image (Eccentricity)', eccentricity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 24 Draw contours with different contour circularity
# Draw contours with different contour circularity on the original image
circularity_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter != 0:
        circularity = (4 * np.pi * area) / (perimeter ** 2)
    else:
        circularity = 0
    if circularity > 0.8:
        color = (0, 255, 0)  # Green for high circularity
    elif circularity > 0.5:
        color = (0, 255, 255)  # Yellow for medium circularity
    else:
        color = (0, 0, 255)  # Red for low circularity
    cv2.drawContours(circularity_contour_image, [contour], -1, color, 2)
# Display the contour image with different circularity
cv2.imshow('Contour Image (Circularity)', circularity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows() 

# 25 Draw contours with different contour solidity and convexity
# Draw contours with different contour solidity and convexity on the original image
solidity_convexity_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area > 0:
        solidity = float(area) / hull_area
    else:
        solidity = 0
    is_convex = cv2.isContourConvex(contour)
    if solidity > 0.9 and is_convex:
        color = (0, 255, 0)  # Green for high solidity and convex
    elif solidity > 0.5 and is_convex:
        color = (0, 255, 255)  # Yellow for medium solidity and convex
    else:
        color = (0, 0, 255)  # Red for low solidity or non-convex
    cv2.drawContours(solidity_convexity_contour_image, [contour], -1, color, 2)
# Display the contour image with different solidity and convexity
cv2.imshow('Contour Image (Solidity and Convexity)', solidity_convexity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 26 Draw contours with different contour area, perimeter, and circularity
# Draw contours with different contour area, perimeter, and circularity on the original image
area_perimeter_circularity_contour_image = cat_image.copy()
for contour in contours:    
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter != 0:
        circularity = (4 * np.pi * area) / (perimeter ** 2)
    else:
        circularity = 0
    if area < 100 and perimeter < 50 and circularity > 0.8:
        color = (255, 0, 0)  # Blue for small, low perimeter, high circularity
    elif area < 500 and perimeter < 200 and circularity > 0.5:
        color = (0, 255, 0)  # Green for medium, medium perimeter, medium circularity
    else:
        color = (0, 0, 255)  # Red for large or low circularity
    cv2.drawContours(area_perimeter_circularity_contour_image, [contour], -1, color, 2)
# Display the contour image with different area, perimeter, and circularity
cv2.imshow('Contour Image (Area, Perimeter, Circularity)', area_perimeter_circularity_contour_image)
cv2.waitKey(0)
cv2.destroyAllWindows()         