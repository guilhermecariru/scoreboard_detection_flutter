# Screening brief: the phone pipeline on the ABM match

A neural network reads a table-tennis flip-card scoreboard from a livestream
(the ABM match). Each image is ONE second of the video, chosen from seconds
where the phone's pipeline read the board. These seconds were left out of the
held-out test set because the board tracker's match score there was only
0.5-0.7, so nobody has looked at them yet. Most images have at least one
wrong or unread counter; a few (marked by every counter being OK) are
controls where everything was right.

The board is tiny in the video (about 44 x 27 pixels). It has two points
counters: left and right. Each points counter can have two cards (a dim
or pink tens card and the units card), so "07" means 7.

## Panel layout

1. Title: the second, and the board tracker's match score.
2. Left: the whole video frame. The yellow box is where the board tracker
   put the board. Right: a zoom around that box.
3. Bottom: the two crops the phone's network actually saw (left points,
   right points), each with the label (true score from the stream's overlay,
   believed correct here), the network's answer and confidence, and OK or
   WRONG.

## For every image, decide

- `board_in_frame`: yes / no. Is the scoreboard anywhere in the whole frame?
- `box_on_board`: yes / partly / no. Is the yellow box on the board?
- `occluded`: no / partly / fully. Does a person or object cover the board?
- `crops_show_counter`: yes / partly / no, for left and right, as `L/R`
  (for example `yes/partly`).
- `crop_shows`: what you can read in each crop, as `L/R` (`?` unknown, `-`
  nothing).
- `model_ok`: yes / no / unsure, as `L/R`. Would a careful human reading only
  that crop give the network's answer? "unreadable" is fair for a hidden or
  unreadable counter.
- `cause`: ONE primary cause for the wrong or unread counter(s): `OK`
  (control, nothing wrong), `CAMERA_MOVED` (the board is elsewhere in the
  frame or out of frame, the box missed it), `OCCLUDED`, `GLARE`,
  `BLUR_LOWRES`, `MID_FLIP`, `CROP_OFFCENTRE` (the box is on the board but the
  counter is cut off in the crop), `TENS_DIGIT` (10 read as 0, 11 as 1, or
  the reverse), `CLEAR_MISREAD` (the counter is clearly readable in the crop
  and the network is wrong), `OTHER`.
- `notes`: at most 20 words.

Be literal; say `unsure` or `?` when you cannot tell.

## Output

Open each image with the Read tool, one at a time, in the order listed.
Write a TSV (tab separated) with this header, one line per image:

```
image	board_in_frame	box_on_board	occluded	crops_show_counter	crop_shows	model_ok	cause	notes
```

`image` is the file name only. When finished, reply with: the number of
images done, counts per `cause`, and 3-5 one-line observations. Do not modify
any other file.
