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
    # TODO: mirror an out-of-range row/column index back into [0, size - 1]
    #   index < 0      -> reflect off the top/left edge
    #   index >= size  -> reflect off the bottom/right edge
    #   then clamp, in case the kernel radius is larger than the image
    return index


@wp.kernel
def convolveImage(inputImage: wp.array3d(dtype=wp.float32),
                  weights: wp.array2d(dtype=wp.float32),
                  outputImage: wp.array3d(dtype=wp.float32),
                  radius: int):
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

    outputImage[i, j, k] = acc


@wp.kernel
def unsharpMask(inputImage: wp.array3d(dtype=wp.float32),
                blurredImage: wp.array3d(dtype=wp.float32),
                outputImage: wp.array3d(dtype=wp.float32),
                scale: float):
    i, j, k = wp.tid()

    # alpha channel (RGBA only): copy through unchanged
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    # TODO: edge image g = f - S(f), then f_UM = f + k * g   (L17)
    outputImage[i, j, k] = inputImage[i, j, k]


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
    #   - exactly 5 arguments after the program name
    #   - algType is "-s" or "-n"
    #   - kernSize is an int, positive and odd
    #   - param is a float (sigma must be > 0 for -n)
    # On error: printUsage() and sys.exit(1)
    # Returns: algType, kernSize, param, inFileName, outFileName
    pass


def makeMeanWeights(kernSize):
    # TODO: kernSize x kernSize box (mean) kernel, every weight = 1 / kernSize^2
    # Returns: NumPy float32 array of shape (kernSize, kernSize)
    pass


def makeGaussianWeights(kernSize, sigma):
    # TODO: w(i, j) = exp(-(i^2 + j^2) / (2 * sigma^2)) for i, j in [-radius, radius]
    #       then normalize so the weights sum to 1   (L16 kernel normalization, L17)
    # Returns: NumPy float32 array of shape (kernSize, kernSize)
    pass


def sharpenImage(inWarpImage, kernSize, scale):
    # TODO: unsharp masking (two kernels, run in sequence)
    #   1. blur the image with convolveImage + makeMeanWeights  -> S(f)
    #   2. combine with unsharpMask                             -> f + k * (f - S(f))
    # Returns: output Warp array (same shape as inWarpImage)
    pass


def denoiseImage(inWarpImage, kernSize, sigma):
    # TODO: Gaussian filtering
    #   1. build weights with makeGaussianWeights, convert to a Warp array
    #   2. launch convolveImage once
    # Returns: output Warp array (same shape as inWarpImage)
    pass


# ---------------------------------------------------------------------------
# Main program (steps from L18 - "Using Warp for image processing")
# ---------------------------------------------------------------------------

def main():
    algType, kernSize, param, inFileName, outFileName = checkArgs(sys.argv)

    # 1. Load the image
    # TODO: image = Image.open(inFileName)   (handle a file that can't be opened)

    # 2. Get the image mode - only L, RGB and RGBA are supported
    # TODO: check image.mode

    # 3. Convert the PIL image into a NumPy array (add a channel axis for greyscale)
    # TODO: npInData = np.asarray(image, dtype=np.float32)
    #       if npInData.ndim == 2: npInData = npInData[:, :, np.newaxis]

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
