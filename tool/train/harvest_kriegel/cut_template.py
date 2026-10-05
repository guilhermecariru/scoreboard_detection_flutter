"""Saves a board template cut from a still:

    python tool/train/harvest_kriegel/cut_template.py <still> <x0,y0,x1,y1> <out.png>

The box is in the still's pixels. A still smaller than 720p (the 360p
survey stills) is scaled to 720p first, so every template is at 720p, as
find_board.py expects (it matches at half that, i.e. at the survey
stills' own size).
"""
import sys

import cv2

im = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
x0, y0, x1, y1 = map(int, sys.argv[2].split(","))
s = 720 / im.shape[0]
crop = im[y0:y1, x0:x1]
cv2.imwrite(sys.argv[3], cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)),
                                    interpolation=cv2.INTER_CUBIC))
