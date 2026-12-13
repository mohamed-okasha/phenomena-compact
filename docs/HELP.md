# Phenomena Compact: help

This is the text of the Help button in the app (`guide.py` holds it in Arabic and English).

The idea: instead of storing every frame, take from the video equations that describe what happens in it (motion, light and shadow), then rebuild the frames from those equations.

What is kept of a clip: one background picture, one cut-out per object, and a small file of equations (`model.json`).

## 1. How the system works

| Step | What happens |
|---|---|
| **1. The camera's movement** | Patches of the first frame are looked for in every frame. The shift and zoom most of them agree on are the camera's movement; it is taken out of the frames before anything else. |
| **2. Looking for an area that moves** | A small area (16×16 px) is looked for in the next frame by template matching. Found somewhere else, it is moving. |
| **3. Growing the area** | The area is widened on every side while the added strip moves with it by the same shift. A side stops when the difference rises or it reaches the frame's edge. |
| **4. Following it through time** | The area is followed frame by frame, forward and backward. If it is lost inside the picture, it is followed again allowing it to turn and to change size. |
| **5. From places to equations** | The area's places over time become an equation of time. A straight line is kept unless a curve explains the measurements clearly better. If one equation is not enough, a periodic one is tried; failing that, the path is cut in time at its sharpest turn. |
| **6. Laws and events** | Each equation is given the name of its law (steady speed, free fall, friction, periodic motion). Every sudden change of velocity between two equations is explained as an event: a bounce off a surface, or a hit between two objects. |
| **7. Background and cut-outs** | The background is the first frame with the objects removed (what they hide is taken from a later frame where it shows). Each object gets one cut-out with its outline. |
| **8. Brightness of the whole picture** | Each frame is compared with what motion alone predicts; one gain and one offset per colour explain the difference over the whole picture. |
| **9. Local light and shadow** | What is still unexplained and did not move is a change of colour: it is outlined with a closed multi-point curve, its spreading is followed, and the colour gradient across its edge is measured. |
| **10. Rebuilding** | Any frame, at any time t, fractional or past the end of the clip, is built in this order: the background, then each object where its equation puts it, then the local light, then the picture's brightness, then the camera's movement. |

## 2. The motions modelled and their equations

Time t is in frames and places are in pixels. Each object has a chain of stretches of time, and each stretch has two equations, x(t) and y(t), of one of the kinds below. The last column: the value found against the true one in a generated clip.

| Phenomenon | Equation | What it means | Measured |
|---|---|---|---|
| **Steady speed** | `x(t) = x0 + v·(t − t0)` | An object no force acts on: a ball on a table before it slows. | Ball and shadow: 4.400 px/frame, truth 4.4 |
| **Constant force: free fall or friction** | `x(t) = x0 + v·(t − t0)`<br>`+ ½·a·(t − t0)²` | A constant acceleration a. Pointing down and shared by several stretches, it is gravity. Pointing against the motion, it is friction. | Falling ball: 0.347 px/frame², truth 0.35 |
| **Exponential change: drag in proportion to speed** | `x(t) = c + A·exp(k·(t − t0))` | A motion dying away towards rest (k negative), or a spreading that slows. | Shows in stretches of the billiards clip |
| **Periodic motion** | `x(t) = c + Σ A_k·sin(k·ω·(t − t0) + φ_k)`<br>`k = 1, 2, 3` | A swing or a vibration. The cycle is T = 2π/ω, one for both x and y. The multiples (k = 2, 3) describe the shape of a swing that is not a pure sine. It is accepted when the clip covers at least a cycle and a half. | Pendulum: cycle of 60.0 frames, truth 60 |
| **Turning** | `turn(t) = θ0 + ω·(t − t0)` | The object's angle in degrees since the frame it was found in. With it comes the pivot: the point whose own path does not wobble with each turn. | Turning square: 2.499°/frame, truth 2.5 |
| **Change of size** | `size(t) = 1 + g·(t − t0)` | An object coming towards the camera or going away from it. 1 = its size in the frame it was found in. | Growing square: 0.40% a frame, truth 0.40% |
| **Bounce off a surface** | `v⊥ after = −e·v⊥ before` | An event between two equations. e is the share of the speed into the surface that is kept. The surface's direction comes from the direction of the change of velocity, and the moment is where the two equations meet, between two frames. | Bouncing ball: e = 0.78, truth 0.78. Moments 36.8, 94.0, 138.7; truth 36.7, 94.0, 138.7 |
| **Two objects colliding** | `m1·Δv1 = −m2·Δv2`<br>`e = parting speed / closing speed` | Two objects whose velocities change at the same moment while touching, the two changes pointing opposite ways. It gives the ratio of the masses and the share of the closing speed that is kept. | Ball hitting a ball: e = 0.90, truth 0.90; mass ratio 1.00, truth 1 |
| **The camera's movement** | `dx(t), dy(t), zoom(t)`<br>`p′ = zoom·(p − c) + c + (dx, dy)` | A pan and a zoom about the middle of the picture c. A movement that follows equations is kept as equations; a sway is kept as one shift per frame. | Generated camera: 0.100 and −0.040 px/frame and a zoom of 0.030%, the true values |
| **Rest, entering, leaving** | `t_first ≤ t ≤ t_last` | Each object has bounds in time: when it appears and when it goes, and whether it stands still before or after moving. Rest is not forced into an equation. |  |
| **An object's own clock (for editing)** | `t′ = t0 + rate·(t − t0)` | One number makes one object faster or slower along its own path, the rest untouched. | Billiards: the white ball at half its speed |

## 3. Change of colour: brightness, light and shadow

Colour changes at two levels: the whole picture (the camera's exposure), and a region with a shape (a shadow or a patch of light). Both are a multiplier per colour, not a new colour, so the texture of the surface underneath stays.

| Part | Equation | Explanation |
|---|---|---|
| **Brightness of the whole picture** | `frame_c(t) = gain_c(t)·scene_c + offset_c(t)`<br>`c ∈ {R, G, B}` | The camera's exposure and the room's light drift a little. Each frame and each colour gets a gain and an offset, worked out from the pixels that follow the rest only, so a local shadow or a moved object does not pull them. This is a series of numbers per frame, not yet an equation. |
| **The shape of the shadow or light** | `outline(t) = centre(t)`<br>`+ shape·(width(t)/2, height(t)/2)` | A closed multi-point curve is kept once in relative form; four equations of time then move and spread it: width, height, and its centre cx and cy. |
| **The colour gradient across the edge** | `pixel′_c = pixel_c · gain_c(d)` | d is the pixel's distance from the edge (positive inside). Each colour has its own gain curve, so the shadow comes out with a soft edge and a tint: in the ball-and-shadow clip the gains inside are red 0.50, green 0.56, blue 0.62, a shadow leaning blue. |
| **Telling a shadow from an object** |  | A change of light keeps the texture of the surface underneath and only changes its brightness. An object replaces the texture. So finding it needs a textured surface and a change above 8%. |

## 4. The applications, and the use each one suits

Each application was tried on at least one clip, and its button shows in the app when the right example is open.

| Application | The use it suits | Measured result | Verdict and limits |
|---|---|---|---|
| **Measuring speed and braking**<br>Button: Measure the speed | Video of a rigid object with one known length and a known frame rate: crash tests, accident analysis, sport, physics experiments. | NHTSA truck: 56.8 km/h, the test's set speed is 56.3 (+0.9%). Braking from 51 to 11 km/h in 67 ms, that is 17 g. | Works. One length and the frame time come from outside the picture. |
| **Scale from gravity**<br>Button: Scale from gravity | Any scene with a free fall in a plane square to the camera's view, where no length is known. | Generated ball: 0.347 px/frame² equals 9.81 m/s², so one pixel is 31.4 mm. | A principle shown on a generated clip only. |
| **Forecasting an impact**<br>Button: Forecast the impact | An object heading for an obstacle whose place is known: driver assistance, guarding a gate or a loading dock. | The truck: it saw 26 ms and missed the moment of impact by 3.4 ms (1.2 frames). | Works. The obstacle's place was given by hand. |
| **See a part, forecast the rest**<br>Button: See a part, forecast the rest | Motion with a law that repeats: a bouncing ball, a pendulum, a turning machine. Useful when the camera is blocked or the feed drops. | Bouncing ball: it saw 80 frames and forecast 70, with two bounces it never saw (forecast at frames 94.0 and 138.7, the true ones): 39.5 dB; without the bounce law 31.4; holding the last frame 26.9. Pendulum: 39.2 against 27.2. Real billiards: 24.0 against 24.1 without the law, so no gain there. | Works on generated clips. On real footage it knows a bounce only off a surface it saw something bounce off. |
| **Slow motion and in-between frames**<br>Button: Slow motion ×4 | When smoothness with no warping is wanted for a known rigid object. For general video the existing methods are better. | Billiards, hiding every other frame: 34.9 dB; optical flow 43.2 dB. | Loses to cheap optical flow. |
| **Editing one object**<br>Button: Slow / double / remove the chosen object | Editing and explaining: change one object's timing, or remove it, with the rest untouched. | Billiards: the white ball from 177 to 89 px/s, the yellow one keeps its timing. | Works and is seen, not measured. The edited object knows nothing of a new collision that could follow. |
| **Removing the shadow**<br>Button: Remove the shadow | Evening out the light of a shot, or preparing it for an analysis that cannot bear a change of light. | Ball and shadow: rebuilt without the lighting equation. | Works on one spreading phenomenon. |
| **Steadying the camera**<br>Button: Steady the camera | A hand-held camera or one on a shaking stand, before any measuring. | Generated panning and zooming camera: rebuilding went from 26.6 to 38.5 dB once it was modelled. Billiards: a 6 px sway is taken out. | Small, slow movement only. The background is what the first frame saw. |
| **Spotting an intruder**<br>Button: Spot the intruder | A still camera on a quiet scene: a house, a store room, a yard at night. | A bear in front of a house: alarm at 3.3 s, and no alarm in 45 of 45 quiet frames before it. | Works. The camera switching its colour mode raises a false alarm. |
| **Storage for a watching camera**<br>Button: Storage for a watching camera | Archiving long hours in which nothing happens. | Quiet time: 1.3 bytes a frame; H.264 writes 405. The whole clip with the intruder: 95 KB; H.264 reaches the same quality with about 44. | Ahead in quiet time only; loses once something moves. |
| **Storing general video**<br>Button: The comparison tab | Not suited. | Billiards: 206 KB at 35.3 dB; H.264 about 30 KB. | Loses clearly. |

In short: the value of the idea is in the equations themselves (measuring, forecasting, editing, explaining), not in rebuilding pixels, where the existing techniques are better.

## 5. Similar ideas that already exist

Parts of the idea have worked for decades inside video encoders and tracking systems. The last column says what is shared and what is different here.

| The idea | Where it exists | What it does | Shared and different here |
|---|---|---|---|
| **Block motion compensation** | `H.261 (1988) → MPEG-2`<br>`→ H.264/AVC (2003)`<br>`→ HEVC (2013)`<br>`→ VVC (2020), AV1 (2018)` | The frame is cut into blocks (in H.264: from 16×16 down to 4×4), and each block gets a motion vector, to a quarter of a pixel, pointing at where it is in an earlier or later frame. I frames are kept whole; P and B frames are built from others. The remainder (the residual) is then kept through a DCT-like transform, quantising and entropy coding. | The same idea: do not store what motion predicts. The difference: a vector is a number per block per frame, not an equation of time. The encoder does not know what the object is or what law it follows, but it keeps the residual, so the picture is right to the quality asked for. No residual is kept here, which is why the model loses on storage. |
| **Weighted prediction** | `H.264/AVC, HEVC` | A multiplier and an offset per reference frame, so the encoder follows fades and changing light without keeping the picture again. | This is exactly “brightness of the whole picture” here: a gain and an offset per frame. It has no counterpart for a local shadow with a shape and a spreading equation. |
| **Object-based coding, one background, global camera motion** | `MPEG-4 Part 2 (1999):`<br>`VOP, sprite coding, GMC` | The nearest relative of the idea. The scene is video objects of free shape (VOPs). The background is sent once as a large picture (a sprite), then a few warping parameters per frame describe the camera's movement. Global motion compensation (GMC) made it into the DivX and Xvid encoders. | It is the same “one background + a cut-out per object + camera movement”. Object-based coding saw little use in practice, one reason being how hard it is to separate objects automatically, which is the weakest link here too. The remaining difference: its parameters are sent per frame, not as a law of time. |
| **Motion of blocks beyond shifting** | `VVC/H.266: affine motion`<br>`AV1: global and warped motion` | Recent encoders let a block turn, grow and shear, not only shift. | The counterpart of “turning and change of size” here. Again: parameters per frame there, the equations turn(t) and size(t) here. |
| **A long-term reference frame for the background** | `H.264/HEVC long-term`<br>`reference pictures`<br>`surveillance “smart codecs”` | Surveillance cameras keep a picture of the background as a long reference and stretch the gap between whole frames while nothing moves. | This is the “storage for a watching camera” application. What exists is mature and works on every scene. What the model adds is saying why a frame needs no data. |
| **Video as layers** | `Wang & Adelson, 1994` | Research that splits a video into layers, each with a picture, a transparency map and an affine motion. | Nearly the same structure. An equation of time, a law and events are added on top of the layers here. |
| **Optical flow** | `Horn–Schunck, Lucas–Kanade (1981)`<br>`Farnebäck (2003)` | A motion vector for every pixel between two frames. The basis of slow motion and of stabilising. | More exact in pixels and cheaper, which is why it wins on in-between frames. But it is a field of numbers between two frames; it does not say “this is a ball at this speed and it will bounce”. |
| **Background subtraction** | `MOG2 (Zivkovic, 2004)` | A statistical model of each background pixel; whatever departs from it is motion. Common in surveillance systems. | The basis of “spotting an intruder”. Explaining a change of brightness before raising the alarm, and an equation for the intruder's path, are added here. |
| **Tracking with a motion model** | `Kalman filter (1960)`<br>`time-to-collision in cars`<br>`Hawk-Eye` | A model is assumed for the object (steady speed or steady acceleration) and updated with every measurement. It gives time-to-collision in cars, and the ball's path in tennis and cricket from several cameras. | This is “forecasting an impact” and “forecasting the rest” in a mature form. The difference: there the model is chosen beforehand; here its form is taken from the video. |
| **Measuring physics from video** | `Tracker (Open Source Physics)`<br>`Kinovea` | Teaching and sports tools: the object is marked in the frames (by hand or automatically), then an equation is fitted to its place. | This is “measuring from video”. The difference here is that finding the object, cutting the path and choosing the law are automatic. |
| **Video as a function of time, by a neural network** | `NeRV (2021)`<br>`learned video codecs`<br>`RIFE, SAM 2` | NeRV represents a video as a network that takes the frame number and gives the picture. RIFE makes in-between frames and SAM 2 separates and follows objects; all need a graphics card. | The same idea (a frame = a function of t), but the function is weights no one can read. Here the function is equations that can be read and edited by hand, on a plain processor, with less exact pixels. SAM 2 is the natural cure for the weakest link here: separating the objects. |

MPEG-4 names a family: its Part 2 (1999) has object-based coding, and its Part 10 is H.264 itself (2003), the one most cameras and phones write today.

## 6. Present limits

- An object needs a visible texture. One of a single flat colour cannot be matched.
- Rigid objects only. Whatever changes shape (people walking, cloth, water) breaks into many pieces.
- Turning in the picture's plane only. The spin of a ball rolling towards the camera is not modelled.
- The camera's movement must be small and slow (up to about 16 px from the first frame).
- One lighting phenomenon, spreading with the same shape, and absent from the first frame.
- A bounce is forecast only off a surface something was seen to bounce off. A hit between two objects is measured after it happens, not forecast.
