# CIS*3090 Assignment 3 - Introduction to GPGPU with Nvidia Warp
# Author: Felix Mainville
#
# Usage:
#   python3 a3.py algType kernSize param inFileName outFileName
#
#   algType    -s (sharpen, unsharp masking) or -n (noise removal, Gaussian filter)
#   kernSize   positive, odd kernel size (3 for 3x3, 5 for 5x5, ...)
#   param      -s: scaling constant k (blur is Gaussian, sigma = (kernSize - 1) / 6)     -n: Gaussian sigma (> 0)
#   inFileName  input image  (PIL mode L, RGB or RGBA)
#   outFileName output image (same mode as the input)
#
# Border handling: reflected indexing (L16 - Option 3)

import sys
import numpy as np
import warp as wp
from PIL import Image
device = "cpu"


# ---------------------------------------------------------------------------
# Warp functions and kernels
# ---------------------------------------------------------------------------

@wp.func
def reflectIndex(index: int, size: int) -> int:
    reflected = index
    if reflected < 0:
        reflected = -reflected - 1
    if reflected >= size:
        reflected = 2 * size - reflected - 1

    # safety net for radii larger than the image
    return wp.clamp(reflected, 0, size - 1)

@wp.kernel
def convolveImage(inputImage: wp.array3d(dtype=wp.float32), weights: wp.array2d(dtype=wp.float32), radius: int, outputImage: wp.array3d(dtype=wp.float32)):
    # one thread per channel per pixel
    i, j, k = wp.tid()

    # alpha channel (RGBA only): copy through unchanged
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    height = inputImage.shape[0]
    width = inputImage.shape[1]

    # weighted sum over the (2*radius+1) x (2*radius+1) neighbourhood, reflected indexing at the borders (L16 Option 3)
    acc = float(0.0)

    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            row = reflectIndex(i + di, height)
            col = reflectIndex(j + dj, width)
            acc += weights[di + radius, dj + radius] * inputImage[row, col, k]


    outputImage[i, j, k] = acc # write to output buffer


@wp.kernel
def unsharpMask(inputImage: wp.array3d(dtype=wp.float32), blurredImage: wp.array3d(dtype=wp.float32), scale: float, outputImage: wp.array3d(dtype=wp.float32)):
    i, j, k = wp.tid()

    # alpha channel (RGBA only): copy through unchanged
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    # edge image g = f - S(f)   (L17)
    edgeIntensity = inputImage[i, j, k] - blurredImage[i, j, k]

    # f_UM = f + k * g   (L17)
    outputImage[i, j, k] = inputImage[i, j, k] + scale * edgeIntensity





# ---------------------------------------------------------------------------
# Host (CPU) helper functions
# ---------------------------------------------------------------------------

def printUsage():
    print("Usage: python3 a3.py algType kernSize param inFileName outFileName")
    print("  algType   -s (sharpen) or -n (noise removal)")
    print("  kernSize  positive odd integer (e.g. 3, 5, 7)")
    print("  param     k for sharpening, sigma for noise removal")

def checkArgs(argv):
    # Validates: 5 arguments, algType -s/-n, kernSize positive odd int, param float (sigma > 0 for -n)
    # On error: prints usage and exits with 1

    if len(argv) != 6:
        printUsage()
        sys.exit(1)

    algType = argv[1]

    if algType not in ["-s", "-n"]:
        printUsage()
        sys.exit(1)

    try:
        kernSize = int(argv[2])
        if kernSize <= 0 or kernSize % 2 == 0:
            raise ValueError

        param = float(argv[3])
        if algType == "-n" and param <= 0:
            raise ValueError
    
    except ValueError:
        printUsage()
        sys.exit(1)

    inFileName = argv[4]
    outFileName = argv[5]

    return algType, kernSize, param, inFileName, outFileName

def makeGaussianWeights(kernSize, sigma):
    # w(i, j) = exp(-(i^2 + j^2) / (2 * sigma^2)) for i, j in [-radius, radius]
    #       then normalize so the weights sum to 1   (L16 kernel normalization, L17)
    # Returns: NumPy float32 array of shape (kernSize, kernSize)

    w = np.zeros((kernSize, kernSize), dtype=np.float32)

    for i in range(kernSize):
        for j in range(kernSize):
            # We reference 0,0 as the origin in this assignment
            # Compute the offset from the current index to the center of the kernel... 0,0
            x = i - kernSize // 2
            y = j - kernSize // 2

            w[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))

    w = w / np.sum(w) # normalise

    return w

def sharpenImage(image: wp.array3d(dtype=wp.float32), kernSize, scale) -> wp.array3d(dtype=wp.float32):
    blurImage = wp.zeros_like(image) 
    outputImage = wp.zeros_like(image)

    # Get inputs for blur step: Gaussian S(f), kernel spans +-3 sigma so sigma = (kernSize - 1) / 6 (L17 s28)
    radius = kernSize // 2
    sigma = (kernSize - 1) / 6.0
    if kernSize == 1:
        # sigma = 0 would divide by zero; a 1x1 blur is the identity
        weightValues = np.ones((1, 1), dtype=np.float32)
    else:
        weightValues = makeGaussianWeights(kernSize, sigma)
    weights = wp.array(weightValues, dtype=wp.float32, device=device)

    wp.launch(convolveImage, dim=image.shape, inputs=[image, weights, radius], outputs=[blurImage], device=device)
    wp.launch(unsharpMask, dim=image.shape, inputs=[image, blurImage, scale], outputs=[outputImage], device=device)

    return outputImage

def denoiseImage(image: wp.array3d(dtype=wp.float32), kernSize, sigma) -> wp.array3d(dtype=wp.float32):
    radius = kernSize // 2
    weights = wp.array(makeGaussianWeights(kernSize, sigma), dtype=wp.float32, device=device)
    outputImage = wp.zeros_like(image)

    wp.launch(kernel=convolveImage, dim=image.shape, inputs=[image, weights, radius], outputs=[outputImage], device=device)

    return outputImage


# ---------------------------------------------------------------------------
# Main program (steps from L18 - "Using Warp for image processing")
# ---------------------------------------------------------------------------

def main():
    algType, kernSize, param, inFileName, outFileName = checkArgs(sys.argv)
    SUPPORTED_MODES = ["L", "RGB", "RGBA"]

    # Load the image
    try:
        image = Image.open(inFileName)
    except (FileNotFoundError, OSError):
        print(f"Error: Could not open image '{inFileName}'")
        sys.exit(1)

    if image.mode not in SUPPORTED_MODES:
        print(f"Error: Unsupported image mode '{image.mode}'")
        sys.exit(1)

    # Convert the PIL image into a NumPy array (add a channel axis for greyscale)
    # Everything is standardized to 3 dimensions so one kernel handles L, RGB and RGBA
    npInData = np.asarray(image, dtype=np.float32)
    if npInData.ndim == 2:
        npInData = npInData[:, :, np.newaxis]

    # Convert the NumPy array into a Warp array
    inWarpImage = wp.array(npInData, dtype=wp.float32, device=device)

    # Create the output array and launch the kernel(s)
    if algType == "-s":
        outWarpImage = sharpenImage(inWarpImage, kernSize, param)
    else:
        outWarpImage = denoiseImage(inWarpImage, kernSize, param)

    # Convert the output Warp array to NumPy (drop the dummy axis for greyscale)
    npOutData = outWarpImage.numpy()
    if image.mode == "L":
        npOutData = npOutData[:, :, 0]

    # Create a PIL image (clip - unsharp masking overshoots 0..255)
    imageOut = Image.fromarray(np.uint8(np.clip(np.rint(npOutData), 0, 255)), mode=image.mode)

    # Save the image to disk
    imageOut.save(outFileName)


if __name__ == "__main__":
    main()
