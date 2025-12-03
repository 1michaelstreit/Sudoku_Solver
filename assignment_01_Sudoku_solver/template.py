from pipeline import Pipeline

# BEGIN YOUR IMPORTS
from const import SUDOKU_SIZE
from frontalization import (gaussian_blur, find_edges, highlight_edges ,find_contours, find_corners,
                            frontalize_image,  get_max_contour
                            )
from recognition import  resize_image, get_sudoku_cells


# END YOUR IMPORTS

# BEGIN YOUR CODE

"""
create dict of cell coordinates like in this example

CELL_COORDINATES = {"image_0.jpg": {1: (0, 0),
                                    2: (1, 1)},
                    "image_2.jpg": {1: (2, 3),
                                    3: [(2, 1), (0, 4)],
                                    9: (5, 6)}}
"""

CELL_COORDINATES = {
    "image_0.jpg": {
        1: (7, 7),
        2: (2, 8),
        3: (2, 1),
        4: (3, 3),
        5: (6, 7),
        6: (7, 8),
        7: (3, 8),
        8: (8, 7),
        9: (6, 8) 
    },
    "image_5.jpg": {
        1: (5, 4),
        2: (5, 5),
        3: (4, 5),
        4: (4, 3),
        5: (6, 5),
        6: (3, 5),
        7: (7, 4),
        8: (4, 1),
        9: (3, 3)
    }
    }

# END YOUR CODE


# BEGIN YOUR FUNCTIONS

# END YOUR FUNCTIONS


def get_template_pipeline():
    # BEGIN YOUR CODE

    pipeline = Pipeline(functions=[gaussian_blur, find_edges, highlight_edges, find_contours, get_max_contour, find_corners, frontalize_image, 
                                   resize_image, get_sudoku_cells], 
                    parameters={"gaussian_blur": {"sigma": 0.42},
                                "find_corners": {"epsilon": 0.01},
                                "resize_image": {"size": SUDOKU_SIZE},
                                "get_sudoku_cells": {"crop_factor": 0.82, "binarization_kwargs": {"blockSize": 15, "C": 5}}
                                })
    
    return pipeline

    # END YOUR CODE

