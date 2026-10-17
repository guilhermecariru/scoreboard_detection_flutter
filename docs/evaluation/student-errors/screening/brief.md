# Screening brief: why did the scoreboard counter reader get these wrong?

A small neural network reads table-tennis flip-card scoreboards. For each
"counter" (one number on the board: a player's points, or a player's sets
won) it gets a small crop and answers a number 0-39 or "unreadable". Each
image you will look at is ONE error episode: a few consecutive frames where
the network's answer disagreed with the label for at least one counter.

## Panel layout (top to bottom)

1. Title: dataset, episode number, frame range, frame shown, and the
   disagreements as `label->model xN`.
2. Footage: the real video frame around the board at the frame shown. The
   yellow box is where the board tracker thinks the board is, with its match
   quality (below about 0.6 the tracker has usually lost the board). For the
   Butterfly dataset this is instead a screen recording of a phone app with a
   small picture of the board in it (it can be useless; ignore it if so).
3. Three straightened greyscale pictures of the board: 3 s before, during,
   3 s after the episode, each with the labels for that frame in green
   ("labels: 7 3" means counter 1 = 7, counter 2 = 3, in the order of the
   crops below; "none" = no label that frame).
4. The crops the network actually saw at the frame shown, one per counter,
   each captioned: counter number and role (points or sets), the label, the
   network's answer with its confidence, OK or WRONG, and its next guesses.

## Dataset notes

- abm: a livestream of a French match. The board is tiny in the video
  (about 44 x 27 pixels), so crops are blurry. Labels come from the stream's
  score overlay, which is known to be wrong sometimes: it resets to 0-0 before
  the umpire flips the board after a game, and it can skip a game's last
  point. Points counters only (no sets counters on this board).
- yt_*: YouTube matches, 2 frames per second. Labels were inferred from the
  surrounding frames' score, so a counter can carry a label even in a frame
  where the board is hidden or the tracker lost it.
- butterfly_grey: a Butterfly board filmed from the stands, greyscale. Labels
  come from an older reader's score timeline, so they can lag a card flip by
  a second or two, or be wrong. Four counters: two points, then two sets.

## For every panel, decide (look only at counters marked WRONG)

- `board_visible`: yes / partly / no. Is the counter actually visible in its
  crop?
- `crop_shows`: the number(s) you can read in the WRONG crop(s), comma
  separated in counter order, `?` where you cannot tell, `-` for nothing.
- `label_ok`: yes / no / unsure. Does the label match what the board shows?
  Use the crop, the "during" board and the before/after boards.
- `model_ok`: yes / no / unsure. Would a careful human reading only that crop
  give the network's answer? ("unreadable" is a fair answer for a hidden or
  unreadable counter.)
- `cause`: ONE primary cause from this list:
  - `LABEL_WRONG`: the counter is readable and the label is not what it shows.
  - `BOARD_LOST`: the crop shows something other than the board (the tracker
    lost it or the camera moved).
  - `OCCLUDED`: a person, hand, towel or object covers the counter.
  - `MID_FLIP`: a card is being flipped (two numbers overlapping, card bent
    or moving).
  - `CROP_OFFCENTRE`: the counter is cut off at the crop's edge, or a
    neighbouring counter fills the crop.
  - `GLARE`: reflection or washed-out white card.
  - `BLUR_LOWRES`: too small, blurry or compressed to read reliably.
  - `DARK`: too dark or low contrast.
  - `TENS_DIGIT`: a two-digit number where the network dropped or added the
    tens digit (for example 11 read as 1, or 1 read as 11).
  - `CLEAR_MISREAD`: the counter is clearly visible and readable and the
    network is simply wrong.
  - `OTHER`: describe in notes.
- `secondary`: a second cause from the same list, or `-`.
- `notes`: at most 20 words: what you see.

Be literal and honest. If you cannot tell, say `unsure` or `?`; do not guess.

## Output

Open each image with the Read tool, one at a time, in the order listed.
Append one line per panel to your output TSV file (tab separated, no header
needed; create the file with the header below first):

```
image	dataset	episode	board_visible	crop_shows	label_ok	model_ok	cause	secondary	notes
```

`image` is the file name only (for example `ep003_00165.png`). Write the
file with the Write tool once at the end, or in chunks with Bash
(`printf ... >> file`). When finished, reply with: the number of panels
done, counts per `cause`, and 3-5 one-line observations about recurring
patterns. Do not modify any other file.
