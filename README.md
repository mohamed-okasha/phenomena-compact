# Phenomena Compact

**Natural phenomena modelling for reverse video frame construction.**

Phenomena Compact reads a video and, instead of keeping its frames, finds the **equations** that describe what happens in it: how each object moves, which physical law it follows, where it bounces or collides, how the camera moves, and how light and shadow change. It then rebuilds the frames from those equations alone, at any time, even between two frames or after the clip ends.

![The desktop app on a billiards clip: the original, what the model understood, the frame rebuilt from the equations, and the difference](docs/images/billiards.png)

## Purpose

This is an **educational proof of concept**. It shows the idea working end to end on generated clips (where the true values are known) and on real footage, and it is honest about where it wins and where existing techniques are better.

It is deliberately general: one pipeline for any clip. Its real potential is in **use-case-specific (vertical) applications**. When the system is built around one use case, such as one kind of camera, scene and motion, every part of it can be tuned to that case: how objects are found, which equations are allowed, which laws are expected, and how the result is checked. Those tunings fit only that use case, which is why they can raise accuracy and speed well beyond what this general version reaches.

## Possible applications

Each of these was tried on at least one clip in the app. The figures were measured here; "generated" means a synthetic clip whose true values are known.

### 1. Storage for surveillance and DVR cameras

Cameras in front of houses, in shops and in factories record thousands of hours in which almost nothing happens, and archives of that footage run into thousands of gigabytes. When a scene is described by a background and a few equations, a quiet frame needs almost no data: only the statement that nothing changed.

- Measured on a real night-time house camera: in quiet time the model writes **1.3 bytes per frame**, H.264 writes **405** (about 300 times more).
- When something moves, the model loses: the whole clip with the intruder takes 95 KB here, and H.264 reaches the same quality with about 44 KB.

So the gain is in the quiet hours. A vertical product for one camera type would keep equations for the quiet time and hand the moments of movement to an ordinary encoder; across a site's archive, that is where the savings in gigabytes would come from.

### 2. Forecasting moving machine parts in factories

Machines are full of parts that follow known laws: rotation, oscillation, back-and-forth strokes, falling parts. Once such a motion is an equation, its future is a calculation on a plain processor, with no costly AI model and no graphics card. A part that departs from its own equation is an early sign that something is wrong.

- Generated pendulum: after seeing 105 frames, the forecast of the next 45 reaches **39.2 dB** against 27.2 dB for holding the last frame. The period was found as 60.0 frames (truth: 60).
- Generated falling and bouncing ball: after 80 frames it forecast the next 70, including **two bounces it never saw**, at frames 94.0 and 138.7 (the true ones): 39.5 dB, against 31.4 dB without the bounce law.
- Filmed pendulum (the Real pendulum example): one periodic equation for the whole clip, a period of 35.5 frames, that is 1.42 s; the film itself says a swing takes a little more than 1.4 s.
- Not yet tried on factory footage. On real billiards the bounce law gave no gain (24.0 dB against 24.1 dB), because a bounce is forecast only off a surface something was seen to bounce off.

### 3. Measuring from video

The equations are measurements: speed, acceleration, braking, the moment of a bounce or an impact.

- **Speed**, real NHTSA crash test: 56.8 km/h before impact; the test's set speed is 56.3 km/h (+0.9%). Braking from 51 to 11 km/h in 67 ms, that is 17 g.
- **Forecasting an impact**, same clip: after seeing 26 ms it placed the moment of impact 3.4 ms early (1.2 frames).
- **Scale from gravity**, generated: an acceleration of 0.347 px/frame² is 9.81 m/s², so one pixel is 31.4 mm, with no length given from outside the picture.

### Other uses shown in the app

| Application | Clip | Result |
|---|---|---|
| Spotting an intruder | Real house camera at night | Alarm at 3.3 s when a bear walked in; no alarm in 45 of 45 quiet frames before it |
| Editing one object | Real billiards | One ball at half or double its speed, the other keeps its timing, by changing one number |
| Removing a shadow | Generated ball and shadow | Rebuilt without the lighting equation |
| Steadying the camera | Generated pan and zoom; real billiards | The measured camera movement is taken out of every frame |
| Slow motion | Real billiards | Works, but cheap optical flow is better (43.2 dB against 34.9 dB) |

## How it compares with existing techniques

```bash
.venv/bin/python compare.py samples/billiards.mp4
```

Measured on the billiards clip (640×366, 150 frames) on an Apple M5 processor with no graphics card.

| Task | This model | Existing technique, measured here | Verdict |
|---|---|---|---|
| Measuring motion | Matches the ball's directly measured centre within 0.40 px over 133 frames | Optical flow gives a field of vectors, not equations | Works, on a plain processor |
| In-between frames | 34.9 dB | Optical flow 43.2 dB, ffmpeg minterpolate 43.0 dB | Loses |
| Forecast after the clip | 21.5 to 26.1 dB | Holding the last frame: 20.6 to 24.5 dB | Slightly ahead |
| Storing general video | 206 KB at 35.3 dB | H.264: about 30 KB at the same quality | Loses clearly |

The real competitor is not AI models but cheap classical techniques, and they win whenever the job is rebuilding pixels. The value of the idea is in the equations themselves: readable measurements, forecasts and edits, worked out automatically on an ordinary computer.

## The help page

The app's **Help** button explains how the system works, every motion it models with its equation, how colour change (brightness, light and shadow) is modelled, the applications and the use each one suits, and the similar ideas that already exist, from block motion compensation in H.264 to object coding in MPEG-4 Part 2. The same text is in [docs/HELP.md](docs/HELP.md).

## Running it

Python 3.9 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python desktop.py
```

`compare.py` also needs `ffmpeg` on the path.

- **Examples** opens a ready clip; **Choose a video…** opens one of yours (or drag it onto the window).
- **Applications for this clip** shows the buttons that fit the open example; each result appears in the Application tab.
- The **Frames** tab shows the original, what the model understood, the frame rebuilt from the equations, and the difference.
- The **Against existing methods** tab measures optical flow, ffmpeg motion interpolation and H.264 on the same clip.
- The window speaks Arabic or English; `desktop.py --english` starts it in English.

The app analyses the first 150 frames of a clip. Analysis takes seconds; the comparison about half a minute after it.

![See a part, forecast the rest: the model saw 80 frames of a bouncing ball and forecast the rest, bounces included](docs/images/forecast.png)

### From the command line

```bash
.venv/bin/python run.py                     # the generated ball-and-shadow clip
.venv/bin/python run.py path/to/clip.mp4    # a clip of yours
.venv/bin/python make_cases.py bounce       # write a generated clip: pendulum, bounce, spin, collide, camera
```

The results go to `out/<clip name>/`:

| File | What it is |
|---|---|
| `model.json`, `background.png`, `sprite_*.png` | The model: one background, one cut-out per object, and the equations |
| `rebuilt.mp4` | The clip rebuilt from the model alone |
| `compare.mp4`, `sheet.png` | The original, what the model understood, the rebuilt frame, the difference ×4 |
| `report.txt` | The equations found and how close the rebuilt frames are |

## Examples

| Example | Buttons | File | Source |
|---|---|---|---|
| Ball and shadow | Remove the shadow, slow motion, go on after the end | generated | `make_video.py` |
| Pendulum | See a part and forecast the rest, slow motion, go on after the end | generated | `make_cases.py pendulum` |
| Real pendulum | See a part and forecast the rest, slow motion, go on after the end | `samples/pendulum_real.mp4` | Wikimedia Commons, "Schwingung (Definition)", Mathe-AC Lernwerkstatt Aachen, CC BY 4.0 (10 s, cropped to the band the bob swings in) |
| Ball falling and bouncing | Forecast the rest, scale from gravity, go on after the end, slow motion | generated | `make_cases.py bounce` |
| Square that turns and grows | Slow motion, go on after the end | generated | `make_cases.py spin` |
| Ball hitting a ball | Slow motion | generated | `make_cases.py collide` |
| Camera that pans and zooms | Steady the camera, remove the shadow, slow motion | generated | `make_cases.py camera` |
| Billiards | Slow, double or remove the chosen ball, steady the camera, slow motion | `samples/billiards.mp4` | Wikimedia Commons, "Carom billiards", billclub, CC BY 3.0 (5 s, cropped to the table) |
| Truck crash test | Measure the speed, forecast the impact | `samples/crash_test.mp4` | Wikimedia Commons, "NHTSA Crash Test of the 2006 Honda Ridgeline", NHTSA, public domain (side camera 07, 75 frames) |
| Camera in front of a house | Spot the intruder, storage for a watching camera | `samples/driveway.mp4` | Wikimedia Commons, "Surveillance camera captures bear in Franklin County", WBNS 10TV, public domain (first 5.7 s) |
| Rolling racers | Slow motion | `samples/rolling_racers.ogv` | Wikimedia Commons, "Rolling Racers - Moment of inertia", Lucas V. Barbosa, public domain |
| Pedestrians | Slow motion | `samples/pedestrians.avi` | OpenCV samples (`vtest.avi`) |

## What is modelled

| Phenomenon | Equation | Code | Found against truth (generated clips) |
|---|---|---|---|
| Steady speed, constant force (free fall, friction), exponential change | `x0 + v·τ`, `x0 + v·τ + ½a·τ²`, `c + A·exp(k·τ)` | `phenomena/fit.py` | Speed 4.400 (truth 4.4); fall 0.347 px/frame² (truth 0.35) |
| Periodic motion | `c + Σ A_k·sin(k·ω·τ + φ_k)`, up to 3 multiples, one cycle for x and y | `fit.fit_periodic` | Period 60.0 frames (truth 60); one equation instead of 19 |
| Turning and change of size, with the pivot | `turn(t)`, `size(t)` | `motion._follow_turning`, `motion._pivot` | 2.499°/frame (truth 2.5); 0.40%/frame (truth 0.40%) |
| The law of each equation | steady speed, free fall, friction, constant force, periodic | `phenomena/laws.py` | |
| Bounce off a surface | `v⊥ after = −e·v⊥ before` | `laws.find_events` | e = 0.78 (truth 0.78); moments 36.8, 94.0, 138.7 (truth 36.7, 94.0, 138.7) |
| Two objects colliding | `m1·Δv1 = −m2·Δv2` | `laws.find_events` | Moment 31.3 (truth 31.6); e = 0.90 (truth 0.90); mass ratio 1.00 |
| Camera movement | `dx(t)`, `dy(t)`, `zoom(t)` | `phenomena/camera.py` | 0.100 and −0.040 px/frame, zoom 0.030%: the true values |
| Brightness of the whole picture | a gain and an offset per colour per frame | `phenomena/exposure.py` | |
| A spreading shadow or light | a closed curve with `width(t)`, `height(t)`, `cx(t)`, `cy(t)`, and a colour gradient across its edge | `phenomena/light.py` | Width grows 2.41 px/frame (truth 2.40) |

On real footage the rebuilt frames reach 35.3 dB on billiards (23.4 dB holding the first frame), 20.8 dB on the crash test and 24.9 dB on the pedestrians.

## Project layout

| Path | What it holds |
|---|---|
| `desktop.py` | The desktop app (PySide6) |
| `guide.py` | The help page, in Arabic and English; `python guide.py` writes it as Markdown |
| `run.py` | The analysis from the command line |
| `apps.py` | The applications behind the app's buttons |
| `compare.py` | The comparison with optical flow, ffmpeg and H.264 |
| `make_video.py`, `make_cases.py` | Generated clips with known true values |
| `phenomena/` | The model: motion, fitting, laws and events, camera, exposure, light, rendering |
| `samples/` | The real clips |

## Present limits

- An object needs a visible texture; one of a single flat colour cannot be matched.
- Rigid objects only: whatever changes shape (people walking, cloth, water) breaks into many pieces.
- Turning in the picture's plane only.
- The camera's movement must be small and slow (up to about 16 px from the first frame).
- One lighting phenomenon, spreading with the same shape, absent from the first frame.
- A bounce is forecast only off a surface something was seen to bounce off; a hit between two objects is measured after it happens, not forecast.
- Small, fast objects (a ball thrown and filmed at 25 frames a second) move further between frames than the tracker searches.

## Next steps

1. Find each object's exact shape in every frame with a segmentation model (such as SAM 2) instead of a growing rectangle. This is the weakest link today, and it would handle people and touching objects.
2. Forecast a collision between two objects before it happens, and find the scene's edges without waiting for a bounce.
3. Turn the brightness of the whole picture from a series of numbers into an equation when it follows a law (a slow fade, for example).

## License

The code is under the [MIT License](LICENSE). The clips in `samples/` keep their own licences, listed in the Examples table above.
