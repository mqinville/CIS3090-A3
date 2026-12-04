#!/bin/bash
# Batch tests for a3.py. Run inside the Docker container from the A3 folder:
#   bash runTests.sh
# Outputs go to ./output/ (not part of the submission)

IMG_DIR="images"
OUT_DIR="output"
mkdir -p "$OUT_DIR"

PASS=0
FAIL=0

# Checks that the output exists and has the same mode / size as the input.
# For RGBA also checks that the alpha channel is unchanged.
checkOutput() {
    python3 - "$1" "$2" <<'EOF'
import sys
import numpy as np
from PIL import Image
a = Image.open(sys.argv[1])
b = Image.open(sys.argv[2])
if a.mode != b.mode or a.size != b.size:
    print(f"    mode/size mismatch: {a.mode}{a.size} -> {b.mode}{b.size}")
    sys.exit(1)
if a.mode == "RGBA" and not np.array_equal(np.asarray(a)[:, :, 3], np.asarray(b)[:, :, 3]):
    print("    alpha channel changed")
    sys.exit(1)
EOF
}

# runCase name expectedExit args...   (args = algType kernSize param in out)
runCase() {
    local name="$1"; local expected="$2"; shift 2
    echo "[$name] python3 a3.py $*"
    python3 a3.py "$@" > "$OUT_DIR/last.log" 2>&1
    local code=$?

    local ok=1
    if [ "$expected" = "ok" ]; then
        [ $code -eq 0 ] || ok=0
        [ $ok -eq 1 ] && ! checkOutput "$4" "$5" && ok=0
    else
        [ $code -ne 0 ] || ok=0     # expected a clean failure
        grep -q "Traceback" "$OUT_DIR/last.log" && ok=0   # but no crash
    fi

    if [ $ok -eq 1 ]; then
        echo "    PASS"; PASS=$((PASS + 1))
    else
        echo "    FAIL (exit $code)"; tail -n 5 "$OUT_DIR/last.log" | sed 's/^/    /'
        FAIL=$((FAIL + 1))
    fi
}

# --- Small images: greyscale (L) and RGBA ---------------------------------
for f in b17_g b17_b; do
    runCase "$f denoise 3"   ok -n 3 1.0 "$IMG_DIR/$f.png" "$OUT_DIR/${f}_n3.png"
    runCase "$f denoise 5"   ok -n 5 1.5 "$IMG_DIR/$f.png" "$OUT_DIR/${f}_n5.png"
    runCase "$f denoise 9"   ok -n 9 3.0 "$IMG_DIR/$f.png" "$OUT_DIR/${f}_n9.png"
    runCase "$f sharpen 3"   ok -s 3 1.0 "$IMG_DIR/$f.png" "$OUT_DIR/${f}_s3.png"
    runCase "$f sharpen 7"   ok -s 7 2.0 "$IMG_DIR/$f.png" "$OUT_DIR/${f}_s7.png"
done

runCase "b17 RGBA denoise 5" ok -n 5 1.5 "$IMG_DIR/b17.png" "$OUT_DIR/b17_n5.png"
runCase "b17 RGBA sharpen 5" ok -s 5 1.5 "$IMG_DIR/b17.png" "$OUT_DIR/b17_s5.png"

# --- Edge cases ------------------------------------------------------------
runCase "kernel size 1"      ok -s 1 1.0 "$IMG_DIR/b17_g.png" "$OUT_DIR/b17_g_k1.png"
runCase "kernel > image"     ok -n 301 50 "$IMG_DIR/b17_g.png" "$OUT_DIR/b17_g_huge.png"

# --- Large RGB images (slow on a single CPU thread: small kernels only) ----
runCase "blurry RGB sharpen 3" ok -s 3 1.0 "$IMG_DIR/blurry.jpeg" "$OUT_DIR/blurry_s3.png"
runCase "citrus RGB denoise 3" ok -n 3 1.0 "$IMG_DIR/citrus1.jpg" "$OUT_DIR/citrus1_n3.png"

# --- Invalid input (must fail cleanly, without a traceback) ----------------
runCase "even kernel"        fail -s 4 1.0 "$IMG_DIR/b17_g.png" "$OUT_DIR/x.png"
runCase "negative kernel"    fail -s -3 1.0 "$IMG_DIR/b17_g.png" "$OUT_DIR/x.png"
runCase "sigma 0"            fail -n 3 0 "$IMG_DIR/b17_g.png" "$OUT_DIR/x.png"
runCase "bad algType"        fail -x 3 1.0 "$IMG_DIR/b17_g.png" "$OUT_DIR/x.png"
runCase "non-numeric param"  fail -s 3 abc "$IMG_DIR/b17_g.png" "$OUT_DIR/x.png"
runCase "missing file"       fail -s 3 1.0 "$IMG_DIR/nope.png" "$OUT_DIR/x.png"
runCase "too few args"       fail -s 3 1.0

rm -f "$OUT_DIR/last.log" "$OUT_DIR/x.png"
echo
echo "Passed: $PASS   Failed: $FAIL"
[ $FAIL -eq 0 ]
