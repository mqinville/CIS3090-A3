# CIS*3090 Assignment 3 - Introduction to GPGPU with Nvidia Warp
# Author: Felix Mainville
#
# Usage:
#   python3 a3.py algType kernSize param inFileName outFileName
#
#   algType    -s (sharpen, unsharp masking) or -n (noise removal, Gaussian filter)
#   kernSize   positive, odd kernel size (3 for 3x3, 5 for 5x5, ...)
#   param      -s: scaling constant k     -n: Gaussian sigma (> 0)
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
    if index < 0:
        return -index - 1
    if index >= size:
        return 2 * size - index - 1
    
    return wp.clamp(index, 0, size - 1)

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

    # TODO: weighted sum over the (2*radius+1) x (2*radius+1) neighbourhood
    #   for di in range(-radius, radius + 1):
    #       for dj in range(-radius, radius + 1):
    #           row = reflectIndex(i + di, height)
    #           col = reflectIndex(j + dj, width)
    #           acc += weights[di + radius, dj + radius] * inputImage[row, col, k]

    acc = inputImage[i, j, k]

    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            row = reflectIndex(i + di, height)
            col = reflectIndex(j + dj, width)
            acc += weights[di + radius, dj + radius] * inputImage[row, col, k] #3 Apply the filter to the image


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
    # TODO: validate the command-line arguments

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
    except ValueError:
        printUsage()
        sys.exit(1)

    try:
        param = float(argv[3])
        if algType == "-n" and param <= 0:
            raise ValueError
    except ValueError:
        printUsage()
        sys.exit(1)

    inFileName = argv[4]
    outFileName = argv[5]

    return algType, kernSize, param, inFileName, outFileName

    

    #   - exactly 5 arguments after the program name
    #   - algType is "-s" or "-n"
    #   - kernSize is an int, positive and odd
    #   - param is a float (sigma must be > 0 for -n)
    # On error: printUsage() and sys.exit(1)
    # Returns: algType, kernSize, param, inFileName, outFileName

def makeMeanWeights(kernSize):
    # Returns: NumPy float32 array of shape (kernSize, kernSize)
    mean = 1.0 / (kernSize * kernSize)
    dimension = (kernSize, kernSize)

    return np.full(dimension, mean, dtype=np.float32)

def makeGaussianWeights(kernSize, sigma):
    # TODO: w(i, j) = exp(-(i^2 + j^2) / (2 * sigma^2)) for i, j in [-radius, radius]
    #       then normalize so the weights sum to 1   (L16 kernel normalization, L17)
    # Returns: NumPy float32 array of shape (kernSize, kernSize)

    w = np.zeros((kernSize, kernSize), dtype=np.float32)
    dimension = (kernSize, kernSize)

    for i in range(kernSize):
        for j in range(kernSize):
            # We reference 0,0 as the origin in this assignment
            # Comute the offset from the current indice to the center of the kernel... 0,0
            x = i - kernSize // 2
            y = j - kernSize // 2
            
            w[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))

    w = w / np.sum(w) # normalise

    return w

def sharpenImage(image: wp.array3d(dtype=wp.float32), kernSize, scale) -> wp.array3d(dtype=wp.float32):
    blurImage = wp.zeros_like(image) 
    outputImage = wp.zeros_like(image)
    
    # Get inputs for blur step
    radius = kernSize // 2
    weights = wp.array2d(makeMeanWeights(radius), dtype = wp.float32, device = device)

    wp.launch(convolveImage, inputs=[image, weights, radius], outputs=blurImage, device=device)
    wp.launch(unsharpMask, inputs=[image, blurImage, scale], outputs=outputImage, device=device)

    return outputImage

def denoiseImage(image: wp.array3d(dtype=wp.float32), kernSize, sigma) -> wp.array3d(dtype=wp.float32):

    radius = kernSize // 2
    weights = wp.array2d(makeGaussianWeights(kernSize, sigma), dtype = wp.float32)
    outputImage = wp.zeros_like(image)

    wp.launch(kernel=convolveImage, inputs=[image, weights, radius], outputs=outputImage, device=device)

    return outputImage





# ---------------------------------------------------------------------------
# Main program (steps from L18 - "Using Warp for image processing")
# ---------------------------------------------------------------------------

def main():
    algType, kernSize, param, inFileName, outFileName = checkArgs(sys.argv)
    SUPPORTED_MODES = ["L", "RGB", "RGBA"]

    # Load the image
    image = Image.open(inFileName)   
        
    # TODO: handle a file that can't be opened)

    if image.mode not in SUPPORTED_MODES:
        print(f"Error: Unsupported image mode '{image.mode}'")
        sys.exit(1)

    # TODO: check image.mode
    if image.mode == "L":
        npOutData = npOutData[:, :, 0] # give it 3 chnanels so we jst have to work with one kernel
    


    # 3. Convert the PIL image into a NumPy array (add a channel axis for greyscale) - Standardiz everything to 3 channels and just use a 3 channel kernel
    npInData = np.asarray(image, dtype=np.float32)
    if npInData.ndim == 2:
        npInData = npInData[:, :, np.newaxis]

    # Convert th numpy array to a valid warp array for gpu




    # 4. Convert the NumPy array into a Warp array
    # TODO: inWarpImage = wp.array(npInData, dtype=wp.float32, device=device)

    # 5-6. Create the output array and launch the kernel(s)
    # TODO: if algType == "-s": outWarpImage = sharpenImage(inWarpImage, kernSize, param)
    #       else:               outWarpImage = denoiseImage(inWarpImage, kernSize, param)

    # 7. Convert the output Warp array to NumPy (drop the dummy axis for greyscale)
    # TODO: npOutData = outWarpImage.numpy()
    #       if image.mode == "L": npOutData = npOutData[:, :, 0]

    # 8. Create a PIL image (clip - unsharp masking overshoots 0..255)
    # TODO: imageOut = Image.fromarray(np.uint8(np.clip(np.rint(npOutData), 0, 255)))
    #       make sure imageOut.mode matches image.mode

    # 9. Save the image to disk
    # TODO: imageOut.save(outFileName)


if __name__ == "__main__":
    main()
