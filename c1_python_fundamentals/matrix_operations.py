"""
Challenge 1.1: Advanced Python Warm-up
No NumPy functions used
"""

def matrix_multiply(A, B):
    """
    Multiply two matrices without using NumPy.
    Handle edge cases (incompatible dimensions).
    """

    # Edge case: empty matrix
    if not A or not B:
        raise ValueError("Matrix is empty")

    rows_A = len(A)
    cols_A = len(A[0])
    rows_B = len(B)
    cols_B = len(B[0])

    # Dimension check
    if cols_A != rows_B:
        raise ValueError("Incompatible dimensions for multiplication")

    # Initialize result matrix
    result = [[0 for _ in range(cols_B)] for _ in range(rows_A)]

    # Matrix multiplication logic
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                result[i][j] += A[i][k] * B[k][j]

    return result


def spiral_traverse(matrix):
    """
    Return elements of a 2D matrix in spiral order.
    """

    if not matrix:
        return []

    result = []

    top = 0
    bottom = len(matrix) - 1
    left = 0
    right = len(matrix[0]) - 1

    while top <= bottom and left <= right:

        # Top row
        for col in range(left, right + 1):
            result.append(matrix[top][col])
        top += 1

        # Right column
        for row in range(top, bottom + 1):
            result.append(matrix[row][right])
        right -= 1

        # Bottom row
        if top <= bottom:
            for col in range(right, left - 1, -1):
                result.append(matrix[bottom][col])
            bottom -= 1

        # Left column
        if left <= right:
            for row in range(bottom, top - 1, -1):
                result.append(matrix[row][left])
            left += 1

    return result


def rotate_image_90(image):
    """
    Rotate a 2D array 90 degrees clockwise in-place.
    """

    n = len(image)

    # Step 1: Transpose the matrix
    for i in range(n):
        for j in range(i, n):
            image[i][j], image[j][i] = image[j][i], image[i][j]

    # Step 2: Reverse each row
    for i in range(n):
        image[i].reverse()

    return image


# ---------- Optional Testing ----------
if __name__ == "__main__":

    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    print("Matrix Multiply:", matrix_multiply(A, B))

    matrix = [[1,2,3],[4,5,6],[7,8,9]]
    print("Spiral Traverse:", spiral_traverse(matrix))

    image = [
        [1,2,3],
        [4,5,6],
        [7,8,9]
    ]
    print("Rotate 90°:", rotate_image_90(image))

