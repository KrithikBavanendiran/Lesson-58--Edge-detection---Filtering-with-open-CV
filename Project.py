import cv2
import numpy as np
import matplotlib.pyplot as plt

def apply_filter(image, filter_name):
    if filter_name == "Sobel edge detection":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = cv2.magnitude(sobelx, sobely)
        sobel = np.uint8(np.clip(sobel, 0, 255))
        return sobel

    elif filter_name == "Canny edge detection":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return edges

    elif filter_name == "Laplacian edge detection":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.uint8(np.clip(np.absolute(laplacian), 0, 255))
        return laplacian

    elif filter_name == "Gaussian smoothing":
        # Gaussian blur with 5x5 kernel
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        return blurred

    elif filter_name == "Median filtering":
        # Median blur with kernel size 5
        median = cv2.medianBlur(image, 5)
        return median

    else:
        raise ValueError("Unknown filter name")

def main():
    images = {
        "Image1": "image1.jpg",
        "Image2": "image2.jpg",
        "Image3": "image3.jpg"}

    filters = [
        "Sobel edge detection",
        "Canny edge detection",
        "Laplacian edge detection",
        "Gaussian smoothing",
        "Median filtering"]

    print("Choose an image:")
    for i, key in enumerate(images.keys(), 1):
        print(f"{i}. {key}")
    img_choice = int(input("Enter the number of the image (1-3): "))
    if img_choice not in [1, 2, 3]:
        print("Invalid image choice.")
        return
    img_key = list(images.keys())[img_choice - 1]

    print("\nChoose a filter to apply:")
    for i, f in enumerate(filters, 1):
        print(f"{i}. {f}")
    filter_choice = int(input("Enter the number of the filter (1-5): "))
    if filter_choice not in range(1, 6):
        print("Invalid filter choice.")
        return
    filter_name = filters[filter_choice - 1]

    image = cv2.imread(images[img_key])
    if image is None:
        print(f"Error: Could not load {images[img_key]}. Please check the file path.")
        return

    result = apply_filter(image, filter_name)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"Original - {img_key}")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    if len(result.shape) == 2:
        plt.imshow(result, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f"Filtered - {filter_name}")
    plt.axis('off')
main()
apply_filter(image, filter_name)