# AGENTS.md: CIS*3090 Assignment 3 (GPGPU image processing with Warp)

> **a3.py is the source of truth.** This file is a map and a summary. Read the relevant
> code alongside it. If this file and the code ever disagree, the code wins: say so and
> flag this file as stale. Functions are referred to by name, not line number.

Slide references use the form `L16 s24` = Lecture 16, slide 24 (decks are in the course
folder, `../../16_*.pdf`, `17_*.pdf`, `18_*.pdf`).

## 1. Purpose and how to run

`a3.py` sharpens (unsharp masking) or denoises (Gaussian filter) an image with Warp kernels.

```
python3 a3.py algType kernSize param inFileName outFileName
```

| Arg | Meaning | Validation (`checkArgs`) |
|---|---|---|
| `algType` | `-s` sharpen (unsharp masking), `-n` noise removal (Gaussian) | must be `-s` or `-n` |
| `kernSize` | kernel width/height (3 = 3x3) | `int`, positive and odd (1 is allowed) |
| `param` | `-s`: scaling constant k. `-n`: sigma | `float`; for `-n` must be > 0. No range check on k |
| `inFileName` | input image | PIL modes `L`, `RGB`, `RGBA` only |
| `outFileName` | output image | same mode and size as the input |

- Wrong arg count, bad algType, non-integer/even/non-positive kernSize, non-numeric param or
  sigma <= 0: `printUsage()` then `sys.exit(1)`.
- Unopenable input file (`FileNotFoundError`/`OSError`): prints `Error: Could not open image ...`, exit 1.
- Unsupported mode (e.g. `P`, `CMYK`): prints `Error: Unsupported image mode ...`, exit 1.
- Environment: `device = "cpu"` (spec requires it), course Docker image, Python 3 + `warp` +
  Pillow + NumPy. Warp is not installed outside Docker.
- Known quirks: the Warp init banner and CUDA warnings print on every run (harmless). The
  output folder must already exist; `imageOut.save` raises otherwise (not caught). Large image
  plus large kernel is slow, since the CPU device runs on a single thread.

## 2. Pipeline in `main()` (L18 s3 steps)

| L18 s3 step | What the code does |
|---|---|
| 1. Load the image | `checkArgs(sys.argv)`, then `Image.open(inFileName)` |
| 2. Get the mode | reject anything not in `SUPPORTED_MODES = ["L", "RGB", "RGBA"]` |
| 3. PIL -> NumPy | `np.asarray(image, dtype=np.float32)`; if 2-D (mode L) add a dummy channel axis so every array is (H, W, C), C = 1, 3 or 4 (L18 s18) |
| 4. NumPy -> Warp | `wp.array(npInData, dtype=wp.float32, device=device)` |
| 5. Output array, zeroed | inside `sharpenImage` / `denoiseImage`: `wp.zeros_like(image)` |
| 6. Launch kernel(s) | `sharpenImage` (2 launches) or `denoiseImage` (1 launch) |
| 7. Warp -> NumPy | `outWarpImage.numpy()`; for mode L drop the dummy axis (`[:, :, 0]`) |
| 8. NumPy -> PIL | `Image.fromarray(np.uint8(np.clip(np.rint(npOutData), 0, 255)), mode=image.mode)` (L18 s16) |
| 9. Save | `imageOut.save(outFileName)` |

Rounding with `np.rint` then clipping to 0..255 matters because `np.uint8` does not clamp and
unsharp masking overshoots (L18 s16).

## 3. Warp kernels and funcs

**Thread mapping.** Both kernels are launched with `dim=image.shape` = (H, W, C): one thread
per pixel per channel, `i, j, k = wp.tid()` (row, column, channel) (L18 s18).

**Alpha pass-through.** Both kernels start with `if k == 3: outputImage[i, j, k] = inputImage[i, j, k]; return`.
Only RGBA has a channel 3, so L and RGB are unaffected (L18 s19).

### `convolveImage(inputImage, weights, radius, outputImage)`
- For colour channels, `acc = float(0.0)`, then a double loop `di, dj in range(-radius, radius + 1)`
  adds `weights[di + radius, dj + radius] * inputImage[reflectIndex(i + di, height), reflectIndex(j + dj, width), k]`.
- Writes `outputImage[i, j, k] = acc`.
- Why `float(0.0)`: it declares a mutable float32 local that `+=` can update in a loop. A
  bare literal may be treated as a constant by Warp's code generator. This is an
  implementation detail, **not from the slides** (L18 s21 starts with `acc = 0.2 * ...`).
- Same kernel for both algorithms; only the weights differ.

### `unsharpMask(inputImage, blurredImage, scale, outputImage)`
- `edgeIntensity = f - S(f)` (L17 s10), then `out = f + scale * edgeIntensity` (L17 s11).
- Purely per-cell: no neighbourhood reads.

### Host wrappers
- `sharpenImage(image, kernSize, scale)`: launch 1 `convolveImage` with Gaussian weights
  (sigma = (kernSize - 1) / 6, see section 4) into
  `blurImage`; launch 2 `unsharpMask`. Two launches because every thread's unsharp step needs
  the blurred value at its own pixel, and that blur reads neighbours; splitting the launches
  guarantees the whole blurred image is finished before any thread uses it (launch boundary
  acts as the synchronization point).
- `denoiseImage(image, kernSize, sigma)`: one `convolveImage` launch with Gaussian weights.
- Constants (`weights` as a `wp.array2d(float32)`, `radius` as `int`, `scale` as `float`)
  are passed as typed kernel arguments (L18 s13). `radius = kernSize // 2`.

**Race-freedom.** Each thread writes exactly one output cell and only reads input arrays
(`inputImage`, `weights`, `blurredImage`), so no synchronization is needed (L18 s21).

## 4. Host weight helpers

| Function | Formula | Notes |
|---|---|---|
| (sharpenImage sigma) | sigma = (kernSize - 1) / 6 | Inverts the 2[3 sigma] + 1 sizing rule (L17 s28), so `param` stays k. kernSize 1 gives sigma 0, so `sharpenImage` uses the 1x1 identity weight [[1.0]] instead of calling `makeGaussianWeights` |
| `makeGaussianWeights(kernSize, sigma)` | w(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)), x, y = offset from centre (`i - kernSize // 2`) | then divided by `np.sum(w)` so weights sum to 1 (L16 s12, L17 s28-29) |

- The course ties size to sigma: i, j = -[3 sigma] .. [3 sigma] (L17 s28), so size = 2[3 sigma] + 1
  (sigma = 1 gives 7x7, the L17 s29 example).
- The program does **not** enforce that link: any odd kernSize is accepted. A kernel smaller
  than 2[3 sigma] + 1 truncates the Gaussian tails, and the renormalisation keeps the sum at 1.
  A larger one just adds near-zero weights.
- Both return NumPy float32 (kernSize, kernSize), copied to Warp in the wrapper.

## 5. Border handling: `reflectIndex(index, size)`

Option 3, reflected indexing (L16 s24-25), applied separately to row (`size = height`) and
column (`size = width`):

1. if `index < 0`: `index = -index - 1`
2. if `index >= size`: `index = 2*size - index - 1`
3. return `wp.clamp(index, 0, size - 1)`

This is half-sample (symmetric) reflection: the mirror sits between the edge pixel and the
outside, so the edge pixel is repeated. Example, size = 5 (valid 0..4):

| index | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| result | 2 | 1 | 0 | 0 | 1 | 2 | 3 | 4 | 4 | 3 | 2 |

**Clamp (safety net).** One reflection is only valid while `-size <= index < 2*size`, i.e.
while `radius <= size`. Beyond that the reflected value would still be out of range, and the
clamp pins it to the nearest edge (e.g. size 5, index -11 -> 10 -> -1 -> clamped to 0). This
stops out-of-bounds reads but is edge replication, not a true repeated mirror.
The 301x301 test (radius 150) on b17_g (284 rows x 220 cols) does **not** reach the clamp:
150 < 220, so every index stays in range after one reflection (checked in Python). It only
shows that a kernel wider than the image runs and produces valid output.

Course context:
- L16 s19-21: convolution is undefined at the border; L16 s22: Options 1-2 (copy / truncate
  image); L16 s23: kernel truncation; L16 s24-25: reflected and circular indexing, with
  reflected called "the most useful option" (s25).
- L18 s21 and the spec: leaving border pixels unprocessed is not allowed in A3.
- Design choice, not prescribed: the slides give no formula and do not say whether the edge
  pixel is repeated.
- L16 s24 tests `(x-i)` and L16 s15 writes `f(x+i, y+j)`; the code uses `i + di`. Both kernels
  are symmetric (w(-di,-dj) = w(di,dj)), so the result is identical.

## 6. Algorithm notes (L17)

- Unsharp masking: g = f - S(f) (s10), f_UM = f + k g (s11). The slides do not fix S(f); the
  code uses a Gaussian filter (s28-29) of size kernSize with sigma = (kernSize - 1) / 6. Note
  kernSize 3 gives sigma 1/3: centre weight about 0.96, so 3x3 sharpening is almost a no-op.
- Reasonable k is 0.2 to 0.7 (s11); k > 1 is a "high-boost" filter (s9). The program accepts
  any float k (including 0 or negative).
- Overshoot at edges (s17-18) is why the output is clipped (L18 s16).
- `kernSize = 1` makes S(f) = f, so g = 0 and sharpening returns the input unchanged
  (output/b17_g_k1.png has the same pixels as images/b17_g.png; the file bytes differ only
  because of PNG re-encoding).
- Noise removal: Gaussian chosen; median (s35-38) was the allowed alternative.
- Colour: each channel is filtered independently (L16 s3, L18 s18); alpha is skipped (L18 s19).

## 7. Testing: `runTests.sh`

Run inside Docker from the A3 folder: `bash runTests.sh`. It creates `output/` (`mkdir -p`),
runs each case with stdout/stderr to `output/last.log`, then deletes `last.log` and `x.png`,
prints `Passed: N   Failed: M`, and exits non-zero if any case failed.

`checkOutput in out` (valid cases): exit code 0, same mode and size, and for RGBA the alpha
channel byte-identical. It does **not** check pixel values.
Invalid cases: must exit non-zero and `last.log` must not contain `Traceback`.

| Group | Cases (algType kernSize param) | Output |
|---|---|---|
| b17_g (L), b17_b (L) | `-n 3 1.0`, `-n 5 1.5`, `-n 9 3.0`, `-s 3 1.0`, `-s 7 2.0` (10 runs) | `output/<img>_n3/_n5/_n9/_s3/_s7.png` |
| b17 (RGBA) | `-n 5 1.5`, `-s 5 1.5` | `b17_n5.png`, `b17_s5.png` |
| Edge | `-s 1 1.0` on b17_g; `-n 301 50` on b17_g | `b17_g_k1.png`, `b17_g_huge.png` |
| Large RGB | `-s 3 1.0` blurry.jpeg; `-n 3 1.0` citrus1.jpg | `blurry_s3.png`, `citrus1_n3.png` |
| Invalid (7) | even kernel 4, kernel -3, sigma 0, algType `-x`, param `abc`, missing file, too few args | none |

Total 23. Last recorded result: **23/23 passed** (Python 3.13, Warp 1.17.0, CPU), as reported
by the student; not re-run while writing this file.
`output/test.png` (L, 220x284) is not produced by runTests.sh (leftover manual run). The
`output/` PNGs are tracked in git.

## 8. Test images and known gaps

Sizes are PIL width x height (NumPy shape is height, width, C).

| Image | Mode | Size | Notes |
|---|---|---|---|
| b17.png | RGBA | 220x284 | alpha = 255 everywhere, so it cannot catch alpha bugs (L18 s19 warns about this) |
| b17_g.png | L | 220x284 | normal greyscale |
| b17_b.png | L | 220x284 | only values 0 and 255; sharpening only pushes them further out, so after clipping the output equals the input (`b17_b_s3.png`, `b17_b_s7.png` are byte-identical to it) |
| blurry.jpeg | RGB | 1500x1000 | blurry photo, good sharpening subject |
| citrus1.jpg | RGB | 3008x2000 | large photo |

- None of the images is noisy. Existing tests check format and robustness, not visual
  correctness.
- Report evidence still needed: a noisy input for the denoise demo; an RGBA image with varying
  alpha; a sharpening demo at k about 0.5 on blurry.jpeg; a border close-up; an extreme case
  (large k overshoot, or the huge kernel).

## 9. Report context (for agents helping with the write-up)

- Report is a Google Doc with 4 sections: 1 run info, 2 algorithms, 3 test cases, 4 Warp kernel
  implementation + border handling (recommended sub-headings 4.1 kernel, 4.2 borders).
- Rubric (report, 30): algorithm descriptions 6, test cases and examples 8, Warp kernel
  explanation 10, border handling 6. Missing report parts: up to -30. No timings or
  performance analysis required.
- Submission: zip with `a3.py` and the report PDF only. No test images; AGENTS.md need not be
  included.
- Student's preferences: cite lecture deck and slide number for course claims; tight answers,
  results in tables; plain-language inline explanations; changes to the Google Doc go in as
  **suggestions**, never direct edits.
