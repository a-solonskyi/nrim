"""Explanations of the Neon Player plugin's settings and buttons (Markdown).

One source for the "?" buttons, the Help window and ``docs/plugin_help.md`` (regenerate it with
``python -m neon_rim.help_texts > docs/plugin_help.md``; a test checks that it is up to date).
Measured numbers are copied from ``docs/method.md`` (sections 3 and 3b).
"""

from __future__ import annotations

# key = plugin property name (or "buttons"); value = (title, Markdown text)
HELP: dict[str, tuple[str, str]] = {
    "reference_image": ("Reference image", """\
The picture to look for in the scene video: a photo or scan of the target (poster, page, screen,
package, a textured object). Its pixels define the coordinate system of all exported gaze positions.

* Use a sharp, well-lit, straight-on (frontal) image of the whole target, cropped to the target.
* Works best with flat or flat-like targets; less reliably with deep 3D scenes (shelves with
  products at different depths, whole displays), very low-texture or repetitive images, and photos
  taken at an angle."""),
    "reference_check": ("Image check", """\
When you select a reference image, it is checked in the background (a few seconds). A warning
appears here only if the image is **risky** or **unlikely** to be found; the status line under the
buttons shows the result for every image (also **good**).

What is checked: resolution; amount and spread of image detail (plain areas cannot be detected);
sharpness; repeated detail (e.g. a row of identical products); empty or transparent borders; and a
**simulation**: the image is placed into artificial Neon scene frames at several sizes (5-50 % of
the frame width) and viewing angles (up to 70 deg), and the mapper must find it there.

* **good**: found down to 12 % of the frame width and up to 45 deg, no other problem.
* **risky**: found only when large or seen frontally, or another problem (see the advice).
* **unlikely**: not found below 30 % of the frame width, too little detail, or mostly repeated detail.

The simulation is optimistic (flat, evenly lit, no reflections or motion blur), so a *good* image
can still fail in a real store, and 3D objects are not detected reliably. A photo of a whole shelf,
display or fridge is judged as if it were a flat poster, so it can be rated *good* and still not be
found (real study: 40 such photos all rated *good*, 9 found). The check does not
change any results. For a whole folder use `neon-rim check-references FOLDER` (HTML report)."""),
    "analyse": ("Analyse", """\
Which part of the recording the *start* button analyses.

* **Export window** (default): between the trim marks of Neon Player's timeline. *Export* always
  uses the export window.
* **Between two events**: from the first *Start event* to the next *End event* after it.
* **Whole recording**: every frame (slow for long recordings: ~0.1 s per frame at level 5 on 4 cores).

Frames already analysed (same image and resolution) are reused, so the range can be extended later."""),
    "start_event": ("Start event", """\
Name of the event that starts the analysed span (as shown in the Events plugin, or recorded on the
phone, e.g. `recording.begin`). The first occurrence is used. Shown only for *Analyse = Between two
events*."""),
    "end_event": ("End event", """\
Name of the event that ends the analysed span: the first occurrence **after** the start event.
Shown only for *Analyse = Between two events*."""),
    "sync": ("Sync", """\
How 200 Hz gaze samples are matched to the ~30 Hz scene frames.

| option | rule | timing error |
|---|---|---|
| **Interpolate** (default) | blends the two frames around the sample; both must be localized, within 50 ms | small |
| **Nearest frame** | closest frame within 50 ms | up to ~17 ms |
| **Previous frame** | latest frame at or before the sample (Neon Player's convention) | up to ~33 ms |

Measured on a synthetic recording with head movement: median / 95th-percentile error 0.23 / 1.17 px
(Interpolate) vs. 2.65 / 7.3 px (Nearest frame). Samples that cannot be matched stay unmapped."""),
    "fill_gaps": ("Fill gaps", """\
Off by default. During fast head movement single frames are often not localized (motion blur). With
**Fill gaps** on, *Export* tries to fill short gaps - at most 10 frames between two frames where the
image was found - by following points of the image from both sides with optical flow. A frame is filled
only if every check passes: enough points, forward-backward check, the two directions agree with each
other and with the frame found on the other side (within 2 px of the reference image), image
similarity. Otherwise it stays *not localized* and its status says why (`tracking_...`).

* Filled frames have status **tracked**, never *localized*. Gaze mapped through them is marked
  (`mapped via tracked frame` in `gaze_mapped.csv`, `tracked gaze samples` in `fixations_mapped.csv`),
  so an analysis can leave it out. `report.html` and `validation.mp4` show tracked frames in amber.
* Measured (`docs/testing.md` 1l): gaps in *sharp* frames were filled as accurately as found frames
  (median 0.2-0.5 px); every gap in motion blur, behind a hand and in the real test recording was
  rejected (the frames around it did not agree). Expect few or no filled frames.
* Only *Export* fills gaps; the outline on the video and the timeline show each frame's own result."""),
    "speed_vs_accuracy": ("Speed vs accuracy", """\
Trades accuracy for speed (measured on synthetic recordings, 4 CPU cores):

| level | frames | resolution | relative speed | median / p95 error, fast head motion [px] | found, distant target |
|---|---|---|---|---|---|
| 5 (default) | all | 100 % | 1x | 0.6 / 1.6 | 99 % |
| 4 | all | 75 % | ~1.6x | 0.7 / 1.6 | 97 % |
| 3 | every 2nd | 75 % | ~3x | 1.8 / 4.3 | 97 % |
| 2 | every 3rd | 75 % | ~4.5x | 3.3 / 9.2 | 99 % |
| 1 | every 6th | 50 % | ~14x | 13.8 / 36.2 | 18 % |

Skipping frames costs accuracy during head movement; lower resolution loses small or distant
targets. Use 5 for final data; 1 only to find where the image appears."""),
    "cpu_cores": ("CPU cores", """\
CPU cores used by the *start* and *export* buttons. More cores = faster; fewer keep the computer responsive.
Default: all but one. Results do not depend on this setting."""),
    "show_outline": ("Show outline", """\
Draws the outline of the localized reference image on the scene video (green), or the reason why a
frame was not localized (red text). Display only; does not change results."""),
    "show_status_on_video": ("Status on video", """\
Shows job progress and the last result in a box on the scene video. The box hides ~15 s after a
job ends. The same text appears in the status line under the buttons."""),
    "export_validation_video": ("Validation video", """\
*Export* also writes `validation.mp4`: scene frame with the projected outline and gaze next to the
reference image with the mapped gaze, every 2nd frame. Slower and larger; use it to check the
mapping by eye. `validation_frames.png` (8 frames) is always written."""),
    "heatmap_palette": ("Heatmap colours", """\
Colours of the exported heatmaps; the numbers (density files) are identical for every choice.

* **Blue** (default), **Orange**, **Green**, **Purple**, **Grey**: one hue, light = little,
  dark = much. Grey is hard to see on the grey background; use *Background = Colour*.
* **Viridis**, **Magma**, **Inferno**, **Cividis**: perceptually uniform multi-hue maps
  (dark = little, bright = much). Cividis is optimised for red-green colour blindness.

All of them are **colour-blind safe**: lightness rises steadily from little to much, also under
simulated red-, green- and blue-blindness (tested). Rainbow/"jet" maps are deliberately not offered:
their lightness goes up and down, which creates boundaries that are not in the data and hides real
differences."""),
    "heatmap_smoothing": ("Smoothing (heatmap)", """\
Width of the Gaussian blur in % of the reference image's long side (sigma; default 2.5 %, i.e.
30 px on a 1200 px image). Larger = smoother, fewer details; smaller = more detail, more noise.
A sigma about the size of the gaze error at your viewing distance (Neon's accuracy, in px on
the reference) is a common choice; report it. The exact sigma in px is in each heatmap's title and in `summary.json`."""),
    "heatmap_opacity": ("Opacity (heatmap)", """\
How strongly the heatmap covers the reference image at its maximum (default 90 %). Lower values
show more of the image. Areas below 12 % of the maximum fade out. Display only."""),
    "heatmap_background": ("Background (heatmap)", """\
How the reference image is shown under the heatmap: **Grey** (default) = light, low-contrast
greyscale so the colours stand out; **Colour** = light, faded colour image. Display only."""),
    "aois": ("AOIs (areas of interest)", """\
Drawn in the *AOI* window and saved at once next to the reference image as
`<image name>.aois.json`; every *Export* (and `neon-rim map`) uses them.

* **Pointer** (arrow icon, key **V**): click an AOI to select it, drag it to move it, drag a corner to reshape
  it. **Delete** (bin icon, or the delete key) removes the selected AOI.
* **Rectangle**: drag on the image. **Polygon**: click the corners; double-click, Enter or a click
  on the first corner closes it, Esc cancels.
* Table: click the colour square to change the colour, double-click a name to rename it, or
  right-click a row for *Rename*, *Colour...*, *Delete*. **Grid** adds rows x columns of equal
  cells; **Import** adds the AOIs of another AOI file (for an image of the same size).
* A fixation is in an AOI if its mapped position lies inside or on the outline; overlapping AOIs
  all count it. Only mapped data are counted: unmapped time is unknown, not "not looking".
* Table numbers (last *Export*, export window): fixations, time to the first fixation, total fixation
  time, gaze dwell, and dwell as % of *exposure* (time with mapped gaze). All metrics:
  `aoi_metrics.csv`; per fixation: `aoi_fixations.csv` (see `docs/output_format.md`)."""),
    "review": ("Review fixations", """\
| key | what it does |
|---|---|
| **click** the picture | place the fixation there (or move it) |
| **✓** in the list, or **A** | accept: the ring is where the person looked |
| **✗** in the list, or **Shift+R** | reject the detection in all frames of the item |
| **R** | reject the detection in the current frame only |
| **C** | can't place: the fixation stays unmapped |
| **N** / **Shift+N** | next / previous item |
| **,** / **.** | one frame back / forward |
| **Cmd+Z** | undo |
| **F**, **-** / **+**, pinch | whole picture, zoom |

Press the export button once first. The list is grouped by what to do: *Place by hand*, *Check the
outline* (weak detection), *Check the position* (occluded or spread out), *Check the frames* (no
fixation: judge the orange ring); finished items go to *Done*. Rings: blue = automatic, dashed violet =
placed by hand, orange = gaze of the frame shown; gaze off the picture is drawn around it or as an arrow
at the edge. Timeline row *Review*: a marker per item (filled = done).

Saved at once in `<image name>.corrections/` next to the image, with your name (*File > Global
settings*), time and reason. *Export* applies them (column `corrected`, `corrections.csv`) and keeps
the automatic values; a fixation placed by hand counts for fixation numbers, not gaze dwell.
Right-click the list: the fixation at the playhead, revert all."""),
    "buttons": ("Buttons", """\
* **start** (triangle): finds the reference image in the part chosen under *Analyse* (background job).
  Progress shows on the scene video; a message reports the result. Results are saved every 20 s.
* **stop** (square): stops the running job. Work done so far is kept; *start* continues from there.
* **export** (arrow out of a tray; or Neon Player's *Export all*): writes mapped gaze and fixation CSVs,
  heatmaps, scanpath, validation images and AOI statistics for the **export window** to
  `<folder>/reference_image_mapper`. Frames not yet localized are localized first. The gaze offset of
  the Gaze Data plugin is applied.
* **AOI**: opens a window with the reference image and the mapped gaze of the current frame (follows
  playback). AOIs are drawn there; its table shows the AOI statistics of the last *export*.
* **Review fixations**: check and correct the mapping of the export window by hand, in a panel next to the video.
* **Help** (plugin header): all of these explanations in one window."""),
}

DOCS = {
    "method.md": "how it works, measured accuracy and limitations",
    "output_format.md": "every exported file and column",
    "validation_guide.md": "how to validate with your own recordings",
}


def help_markdown(docs_links: dict[str, str] | None = None) -> str:
    """All explanations as one Markdown document; ``docs_links`` maps doc names to URLs."""
    parts = ["# Reference Image Mapper 2D - help\n"]
    parts += [f"## {title}\n\n{text}\n" for title, text in HELP.values()]
    parts.append("## Documentation\n")
    links = docs_links or {}
    parts += [f"* [{name}]({links[name]}): {what}" if name in links else f"* `docs/{name}`: {what}" for name, what in DOCS.items()]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    print(help_markdown(), end="")
