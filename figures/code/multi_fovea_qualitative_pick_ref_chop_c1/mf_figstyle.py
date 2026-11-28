"""Colours of the multi-fovea qualitative figure."""

# Every token box is coloured by its side, the level of foveation: a light ramp from warm at the fovea to cool at the
# coarsest ring, each colour light enough to show on a dimmed photograph. (--style ref reverses the ramp and changes the
# 16 px colour; see multi_fovea_qualitative.py.)
LEVEL_COLOUR = {16: "#ffe66d", 32: "#ffb86b", 64: "#ff8fa3", 96: "#c7a6ff", 128: "#8ecbff"}  # box side in px -> colour
# One teal for both models' masks, a hue the box ramp does not use. (--style ref draws both masks in #f97777.)
STT_MASK = OURS_MASK = "#2a9d8f"
