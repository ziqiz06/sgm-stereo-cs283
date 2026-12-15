#!/bin/sh
# Download the evaluation data into data/ (about 50 MB).
#   data/MiddEval3/trainingQ/   Middlebury MiddEval3 training pairs, quarter resolution, with GT
#   data/middlebury2003/{teddy,cones}/   the legacy 2003 pairs evaluated in the SGM paper
set -e
cd "$(dirname "$0")"
mkdir -p data && cd data
M=https://vision.middlebury.edu/stereo
curl -fLO $M/submit3/zip/MiddEval3-data-Q.zip
curl -fLO $M/submit3/zip/MiddEval3-GT0-Q.zip
unzip -oq MiddEval3-data-Q.zip && unzip -oq MiddEval3-GT0-Q.zip
rm MiddEval3-data-Q.zip MiddEval3-GT0-Q.zip
for s in teddy cones; do
  mkdir -p middlebury2003/$s
  for f in im2 im6 disp2 disp6; do
    curl -fL -o middlebury2003/$s/$f.png $M/data/scenes2003/newdata/$s/$f.png
  done
  curl -fL -o middlebury2003/$s/occl.png $M/data/scenes2003/newdata/test/occlusionMaps/$s/occl.png
done
echo "data ready in $(pwd)"
