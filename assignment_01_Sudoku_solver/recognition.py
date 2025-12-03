import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


from tqdm.notebook import tqdm

from utils import read_image, show_image
from const import NUM_CELLS, CELL_SIZE, SUDOKU_SIZE
from utils import load_templates


# BEGIN YOUR IMPORTS
from skimage.feature import match_template
from skimage.feature import hog
from skimage.metrics import structural_similarity as ssim

# END YOUR IMPORTS


# BEGIN YOUR FUNCTIONS

def center_digit(digit_img):

    # Ensure binary
    if digit_img.dtype != np.uint8:
        digit_img = digit_img.astype(np.uint8)
    _, digit_img = cv2.threshold(digit_img, 128, 255, cv2.THRESH_BINARY)

    # Find bounding box of the digit
    coords = cv2.findNonZero(255 - digit_img)
    if coords is None:
        return np.full(CELL_SIZE, 255, dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)

    if w <= 0 or h <= 0:
        return np.full(CELL_SIZE, 255, dtype=np.uint8)

    digit = digit_img[y:y + h, x:x + w]

    # Resize digit to fit within target size
    scale = min((CELL_SIZE[0] - 4) / w, (CELL_SIZE[1] - 4) / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full(CELL_SIZE, 255, dtype=np.uint8)

    # Compute centering offsets
    x_offset = (CELL_SIZE[0] - new_w) // 2
    y_offset = (CELL_SIZE[1] - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = digit_resized
    return canvas

def remove_grid(img, distance_threshold_ratio=0.2):
    
    _, img_thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(img_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.full_like(img, 255)

    h, w = CELL_SIZE
    image_center = (w // 2, h // 2)
    
    diagonal_length = np.sqrt(w**2 + h**2)
    distance_threshold = diagonal_length * distance_threshold_ratio 

    centered_contours = []
    for contour in contours:
        M = cv2.moments(contour)
        
        if M["m00"] > 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            
            distance = np.sqrt((cX - image_center[0])**2 + (cY - image_center[1])**2)
            
            if distance < distance_threshold:
                centered_contours.append(contour)
        
    mask = np.zeros_like(img_thresh)
    cv2.drawContours(mask, centered_contours, -1, 255, -1)

    result = cv2.bitwise_and(img_thresh, mask)
    result = cv2.bitwise_not(result)

    return result


# END YOUR FUNCTIONS


def resize_image(image, size):
    """
    Args:
        image (np.array): input image of shape [H, W]
        size (int, int): desired image size
    Returns:
        resized_image (np.array): 8-bit (with range [0, 255]) resized image
    """
    # BEGIN YOUR CODE
    # INTER_AREA: resampling using pixel area relation, best for shrinking
    resized_image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    return resized_image
    
    # END YOUR CODE


def binarize(image, **binarization_kwargs):
    """
    Args:
        image (np.array): input image
        binarization_kwargs (dict): dict of parameter values
    Returns:
        binarized_image (np.array): binarized image

    You can find information about different thresholding algorithms here
    https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
    """
    # BEGIN YOUR CODE

    # size of the neighbourhood area
    blockSize = binarization_kwargs.get("blockSize", 15)
    # constant which is subtracted from the mean or weighted sum of the neighbourhood pixels
    C = binarization_kwargs.get("C", 5)
    # reduce unwanted noise, while keeping edges fairly sharp
    bilateral_filtered = cv2.bilateralFilter(image, 9, 75, 75)

    # due to different illuminations, get different thresholds for different small regions
    binarized_image = cv2.adaptiveThreshold(bilateral_filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize, C)

    return binarized_image
    
    # END YOUR CODE


def crop_image(image, crop_factor):
    size = image.shape[:2]
    
    cropped_size = (int(size[0]*crop_factor), int(size[1]*crop_factor))
    shift = ((size[0] - cropped_size[0]) // 2, (size[1] - cropped_size[1]) // 2)

    cropped_image = image[shift[0]:shift[0]+cropped_size[0],
                          shift[1]:shift[1]+cropped_size[1]]

    return cropped_image


def get_sudoku_cells(frontalized_image, crop_factor=0.42, binarization_kwargs={}):
    """
    Args:
        frontalized_image (np.array): frontalized sudoku image
        crop_factor (float): how much cell area we should preserve
        binarization_kwargs (dict): dict of parameter values for the binarization function
    Returns:
        sudoku_cells (np.array): array of num_cells x num_cells sudoku cells of shape [N, N, S, S]
    """
    # BEGIN YOUR CODE

    resized_frontalization = resize_image(frontalized_image, SUDOKU_SIZE)
    binarized_frontalization = binarize(resized_frontalization, **binarization_kwargs)

    sudoku_cells = np.zeros((NUM_CELLS, NUM_CELLS, *CELL_SIZE), dtype=np.uint8)
    for i in range(NUM_CELLS):
        for j in range(NUM_CELLS):
            sudoku_cell = binarized_frontalization[i*CELL_SIZE[0]:(i+1)*CELL_SIZE[0], j*CELL_SIZE[1]:(j+1)*CELL_SIZE[1]]
            croped_cell = crop_image(sudoku_cell, crop_factor=crop_factor)
            resized_cell = resize_image(croped_cell, CELL_SIZE)
            
            gridless_cell = remove_grid(resized_cell, 0.25)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            opened_cell = cv2.morphologyEx(gridless_cell, cv2.MORPH_OPEN,kernel,3)
            cleaned_cell = cv2.morphologyEx(opened_cell, cv2.MORPH_CLOSE, kernel,3)
            
            centered_cell = center_digit(cleaned_cell)

            sudoku_cells[i, j] = centered_cell

    return sudoku_cells

    # END YOUR CODE


def is_empty(sudoku_cell, **kwargs):
    """
    Args:
        sudoku_cell (np.array): image (np.array) of a Sudoku cell
        kwargs (dict): dict of parameter values for this function
    Returns:
        cell_is_empty (bool): True or False depends on whether the Sudoku cell is empty or not
    """
    # BEGIN YOUR CODE

    threshold_ratio = kwargs.get('threshold_ratio', 0.9)

    white_pixels = np.sum(sudoku_cell == 255)
    total_pixels = sudoku_cell.size
    ratio = white_pixels / total_pixels

    if ratio > threshold_ratio:
        cell_is_empty = True
    else:
        cell_is_empty = False
    
    return cell_is_empty

    # END YOUR CODE


def get_digit_correlations(sudoku_cell, templates_dict):
    """
    Args:
        sudoku_cell (np.array): image (np.array) of a Sudoku cell
        templates_dict (dict): dict with digits as keys and lists of template images (np.array) as values
    Returns:
        correlations (np.array): an array of correlation coefficients between Sudoku cell and digit templates
    """
    correlations = np.zeros(9)

    # BEGIN YOUR CODE

    if is_empty(sudoku_cell, threshold_ratio = 0.91):
        return None

    
    for digit, templates in templates_dict.items():
        max_corr = 0.0
        for template in templates:

            # calculate the correlation score between the sudoku_cell and a digit
            corr = cv2.matchTemplate(sudoku_cell, template, cv2.TM_CCOEFF_NORMED)

            # show pictures for debbuging
            if False:
                figure, axes = plt.subplots(nrows=2, ncols=2)
                show_image(sudoku_cell, axis=axes[1][0], as_gray=True)
                show_image(template, axis=axes[0][0], as_gray=True)
                show_image(template, axis=axes[1][1], as_gray=True)
                axes[0, 1].text(0.05, 0.95, f"corr: {np.max(corr):.4f}", color='red', fontsize=12, transform=axes[0, 1].transAxes)

            if corr > max_corr:
                max_corr = corr

        correlations[digit - 1] = max_corr

    return correlations
    
    # END YOUR CODE


def show_correlations(sudoku_cell, correlations):
    figure, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))
    
    show_image(sudoku_cell, axis=axes[0], as_gray=True)
    
    colors = ['blue' if value < np.max(correlations) else 'red' for value in correlations]
    axes[1].bar(np.arange(1, 10), correlations, tick_label=np.arange(1, 10), color=colors)
    axes[1].set_title("Correlations")


def recognize_digits(sudoku_cells, templates_dict, threshold=0.35):
    """
    Args:
        sudoku_cells (np.array): np.array of the Sudoku cells of shape [N, N, S, S]
        templates_dict (dict): dict with digits as keys and lists of template images (np.array) as values
        threshold (float): empty cell detection threshold
    Returns:
        sudoku_matrix (np.array): a matrix of shape [N, N] with recognized digits of the Sudoku grid
    """
    sudoku_matrix = np.zeros(sudoku_cells.shape[:2], dtype=np.uint8)
    
    # BEGIN YOUR CODE
    
    for i in range(sudoku_cells.shape[0]):
        for j in range(sudoku_cells.shape[1]):
            sudoku_cell = sudoku_cells[i,j]
            
            corr = get_digit_correlations(sudoku_cell, templates_dict)
            if corr is None or len(corr) == 0:
                sudoku_matrix[i,j] = 0
                continue

            max_corr = np.max(corr)

            if max_corr > threshold:
                recognized_digit = np.argmax(corr) + 1
                sudoku_matrix[i,j] = recognized_digit
            else:
                sudoku_matrix[i,j] = 0 

    return sudoku_matrix

    # END YOUR CODE

def show_recognized_digits(image_paths, pipeline, figsize=(16, 12), digit_fontsize=10):
    nrows = len(image_paths) // 4 + 1
    ncols = 4
    figure, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    if len(axes.shape) == 1:
        axes = axes[np.newaxis, ...]

    for j in range(len(image_paths), nrows * ncols):
        axis = axes[j // ncols][j % ncols]
        show_image(np.ones((1, 1, 3)), axis=axis)
    
    for index, image_path in enumerate(tqdm(image_paths)):
        axis = axes[index // ncols][index % ncols]
        axis.set_title(os.path.split(image_path)[1])
        
        sudoku_image = read_image(image_path=image_path)
        frontalized_image, sudoku_cells = pipeline(sudoku_image)

        templates_dict = load_templates()
        sudoku_matrix = recognize_digits(sudoku_cells, templates_dict)

        show_image(frontalized_image, axis=axis, as_gray=True)
        
        frontalized_cell_size = (frontalized_image.shape[0]//NUM_CELLS, frontalized_image.shape[1]//NUM_CELLS)
        for i in range(NUM_CELLS):
            for j in range(NUM_CELLS):
                axis.text((j + 1)*frontalized_cell_size[0] - int(0.3*frontalized_cell_size[0]),
                          i*frontalized_cell_size[1] + int(0.3*frontalized_cell_size[1]),
                          str(sudoku_matrix[i, j]), fontsize=digit_fontsize, c='r')


def show_solved_sudoku(frontalized_image, sudoku_matrix, sudoku_matrix_solved, digit_fontsize=20):
    show_image(frontalized_image, as_gray=True)

    frontalized_cell_size = (frontalized_image.shape[0]//NUM_CELLS, frontalized_image.shape[1]//NUM_CELLS)
    for i in range(NUM_CELLS):
        for j in range(NUM_CELLS):
            if sudoku_matrix[i, j] == 0:
                plt.text(j*frontalized_cell_size[0] + int(0.3*frontalized_cell_size[0]),
                         (i + 1)*frontalized_cell_size[1] - int(0.3*frontalized_cell_size[1]),
                         str(sudoku_matrix_solved[i, j]), fontsize=digit_fontsize, c='g')
