import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tqdm.notebook import tqdm

from utils import read_image, show_image


# BEGIN YOUR IMPORTS

# END YOUR IMPORTS


# BEGIN YOUR FUNCTIONS

# END YOUR FUNCTIONS


def find_edges(image):
    """
    Args:
        image (np.array): (grayscale) image of shape [H, W]
    Returns:
        edges (np.array): binary mask of shape [H, W]
    """
    # BEGIN YOUR CODE

    # enhance local image constrast, create a clahe object (contrast limited adaptive histogram equalization)
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(16,16))
    cl1 = clahe.apply(image)
    edges = cv2.adaptiveThreshold(cl1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)

    return edges

    

    # END YOUR CODE
    


def highlight_edges(edges):
    """
    Args:
        edges (np.array): binary mask of shape [H, W]
    Returns:
        highlighted_edges (np.array): binary mask of shape [H, W]
    """
    # BEGIN YOUR CODE


    kernel = np.ones((3, 3), np.uint8)
    # perform closing (dilation followed by erosion ) closing small holes inside foreground objects
    highlighted_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel) 
    
    return highlighted_edges
    
    # END YOUR CODE


def find_contours(edges):
    """
    Args:
        edges (np.array): binary mask of shape [H, W]
    Returns:
        contours (np.array, np.array, ...): tuple of arrays of contours, where each contour is an array of points of shape [N, 1, 2]
    """
    # BEGIN YOUR CODE

    # retrive extreme outer contours, keep only end points of segments
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours
    
    # END YOUR CODE


def get_max_contour(contours):
    """
    Args:
        contours (np.array, np.array, ...): tuple of arrays of contours, where each contour is an array of points of shape [N, 1, 2]
    Returns:
        max_contour (np.array): an array of points (vertices) of the contour with the maximum area of shape [N, 1, 2]
    """
    # BEGIN YOUR CODE

    # find contour of the largest area
    max_contour = max(contours, key=cv2.contourArea)

    return max_contour

    # END YOUR CODE


def order_corners(corners):
    """
    Args:
        corners (np.array): an array of corner points (corners) of shape [4, 2]
    Returns:
        ordered_corners (np.array): an array of corner points in order [top left, top right, bottom right, bottom left]
    """
    # BEGIN YOUR CODE

    sum_corners = corners.sum(axis=1)
    diff_corners = np.diff(corners, axis=1)

    top_left = corners[np.argmin(sum_corners)]
    top_right = corners[np.argmin(diff_corners)]
    bottom_right = corners[np.argmax(sum_corners)]
    bottom_left = corners[np.argmax(diff_corners)]

    ordered_corners = np.array([top_left, top_right, bottom_right, bottom_left])
    
    return ordered_corners
    
    # END YOUR CODE

def find_corners(contour, epsilon=0.42):
    """
    Args:
        contour (np.array): an array of points (vertices) of the contour of shape [N, 1, 2]
        epsilon (float): how accurate the contour approximation should be
    Returns:
        ordered_corners (np.array): an array of corner points (corners) of quadrilateral approximation of contour of shape [4, 2]
                                    in order [top left, top right, bottom right, bottom left]
    """
    # BEGIN YOUR CODE

    for _ in range(20):
        perimeter = cv2.arcLength(contour, True)
        # calculate pixel based epsilon
        epsilon_auto = perimeter * epsilon

        # approximate the contour with another contour with less vertices so that the distance between them 
        # is less or equal to the specified precision. It uses the Douglas-Peucker algorithm 
        approx = cv2.approxPolyDP(contour, epsilon_auto, True)

        if len(approx) == 4:
            corners = approx.reshape(4, 2)
            ordered_corners = order_corners(corners)
            #print(f"Perimeter: {perimeter}, Epsilon_auto: {epsilon_auto}")
            return ordered_corners
        
        # dynamically adjust epsilon
        elif len(approx) > 4:
            epsilon += 0.005

        else:
            return None

    return None
        
    # END YOUR CODE

def rescale_image(image, scale=0.42):
    """
    Args:
        image (np.array): input image
        scale (float): scale factor
    Returns:
        rescaled_image (np.array): 8-bit (with range [0, 255]) rescaled image
    """
    # BEGIN YOUR CODE

    height, width = image.shape[:2]
    newWidth = int(width * scale)
    newHeight = int(height * scale)

    rescaledImg = cv2.resize(image, (newWidth, newHeight), interpolation=cv2.INTER_AREA)
    if rescaledImg.dtype != np.uint8:
        rescaledImg = cv2.normalize(rescaledImg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return rescaledImg
    
    # END YOUR CODE
    

def gaussian_blur(image, sigma):
    """
    Args:
        image (np.array): input image
        sigma (float): standard deviation for Gaussian kernel
    Returns:
        blurred_image (np.array): 8-bit (with range [0, 255]) blurred image
    """
    # BEGIN YOUR CODE

    # use gaussian blurring to remove gaussian noise
    # define kernel size and std. deviation
    blurred_img = cv2.GaussianBlur(image, (5, 5), sigma)

    if blurred_img.dtype != np.uint8:
        blurred_img = cv2.normalize(blurred_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return blurred_img

    # END YOUR CODE



def distance(point1, point2):
    """
    Args:
        point1 (np.array): n-dimensional vector
        point2 (np.array): n-dimensional vector
    Returns:
        distance (float): Euclidean distance between point1 and point2
    """
    # BEGIN YOUR CODE

    distance = np.sqrt(np.sum((point1 - point2) ** 2))
    
    return distance
    
    # END YOUR CODE


def frontalize_image(image, ordered_corners):
    """
    Args:
        image (np.array): input image
        ordered_corners (np.array): corners in order [top left, top right, bottom right, bottom left]
    Returns:
        warped_image (np.array): warped with a perspective transform image of shape [H, H]
    """
    # 4 source points
    top_left, top_right, bottom_right, bottom_left = ordered_corners

    # BEGIN YOUR CODE

    width_top = distance(top_left, top_right)
    height_right = distance(top_right, bottom_right)
    width_bottom = distance(bottom_left, bottom_right)
    height_left = distance(top_left, bottom_left)

    # the side length of the Sudoku grid based on distances between corners
    side = int(max(width_top, width_bottom, height_left, height_right))

    # what are the 4 target (destination) points?
    destination_points = np.array(
        [[0, 0],
        [side - 1, 0],
        [side - 1, side - 1],
        [0, side - 1]], dtype="float32")
    
    # perspective transformation matrix
    transform_matrix = cv2.getPerspectiveTransform(ordered_corners.astype("float32"), destination_points)

    # image warped using the found perspective transformation matrix
    warped_image = cv2.warpPerspective(image, transform_matrix, (side, side))

    assert warped_image.shape[0] == warped_image.shape[1], "height and width of the warped image must be equal"

    return warped_image

    # END YOUR CODE


def show_frontalized_images(image_paths, pipeline, figsize=(16, 12)):
    nrows = len(image_paths) // 4 + 1
    ncols = 4
    figure, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    if len(axes.shape) == 1:
        axes = axes[np.newaxis, ...]

    for j in range(len(image_paths), nrows * ncols):
        axis = axes[j // ncols][j % ncols]
        show_image(np.ones((1, 1, 3)), axis=axis)
    
    for i, image_path in enumerate(tqdm(image_paths)):
        axis = axes[i // ncols][i % ncols]
        axis.set_title(os.path.split(image_path)[1])
        
        sudoku_image = read_image(image_path=image_path)
        frontalized_image, _ = pipeline(sudoku_image)

        show_image(frontalized_image, axis=axis, as_gray=True)
