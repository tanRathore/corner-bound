# corner-bound

How much can a $50 LiDAR know about what is around the corner?

A cheap time-of-flight sensor can track a person it cannot see, using light that bounces off a wall. This project asks three things: what the best possible precision is, how close the published tracker comes to it, and whether a different score inside that tracker gets closer.

## Why I care

I work on 3D scene graphs for navigation. A scene graph only holds what the camera has seen, so it ends at every corner.

The Camera Culture group at the MIT Media Lab showed that the corner is not a hard limit. Their Nature 2026 paper tracks people and objects around a corner with an ST VL53L8CH, a sensor their project page prices at about $50: 4 x 4 zones, each returning a histogram of photon arrival times in 250 ps bins, 30 times a second. Their tracker is a particle filter. It scores each guess with a normalized dot product between a rendered measurement and the real one.

In the discussion they say what that score leaves out: the reflectance of real surfaces, the camera's angle to the wall, and sensor effects such as the width of the pulse. They write that this makes a robust score hard to derive by hand, and they name learning the score as future work.

They also released the tracker and a capture. So I could measure the things on that list in their own data, compute how well any method could do, and try three other scores inside their filter.

## What it does

| File | What it does |
|---|---|
| `model.py` | the forward model and the Cramér-Rao bound |
| `calibrate.py` | fits the model to their released frames |
| `estimate.py` | a maximum likelihood fit of one frame |
| `measure.py` | the bound, the fit and the levers under Results |
| `learn.py` | trains a small network to score a guessed position against a frame, on the calibrated simulator or on a loosened one |
| `track.py` | runs their particle filter, from their code, with four scores |
| `app.py`, `static/index.html` | the demo |

The model: each zone is a point on the wall. A hidden object at distance `r` from that point returns a pulse centred on bin `r / 3.75 cm`, with a Gaussian shape and an area of `amp * gain / r^falloff`, where `gain` is the brightness of that zone. The noise in a bin has variance `floor^2 + shot * signal`. Like the paper, this assumes the light comes back to the wall point it left from, which is the retroreflective case.

The bound: from the model I compute the Fisher information for the object's position with its brightness unknown, and invert it. The result is the smallest error an unbiased estimator can have from one frame. I count the information in the mean of each bin, (change of the mean)^2 / variance, which is exact for photon counts.

## Run it

```bash
sh run.sh
```

Then open http://localhost:8000. The demo needs NumPy, SciPy and Matplotlib, no GPU.

The top half is the room in 3D, replaying their 475 frames: the wall with the sensor's 16 zones, the partition, the light paths, and the particle clouds of the trackers. Drag to turn it, scroll to zoom. "Simulated frames, truth known" switches to frames drawn from the model along the same path, where the true position is the white dot. The red ellipsoid is the bound for the current frame.

The bottom half is the hidden space from above. Drag the dot to move the object. The ellipse is the bound (95%) and the small dots are fits to 30 fresh simulated frames. The sliders change the signal, the width of the return, the size of the wall patch and the number of frames averaged.

To redo everything from their repository:

```bash
git clone --depth 1 https://github.com/sidsoma/consumer-nlos data/consumer-nlos
.venv/bin/python calibrate.py
.venv/bin/python measure.py
.venv/bin/pip install torch tqdm
.venv/bin/python learn.py
.venv/bin/python learn.py --loose 0.2 --out weights/loose.pt
.venv/bin/python learn.py --steps 0 --loose 0.2
.venv/bin/python track.py
```

On 2 CPU cores under Linux: calibration takes 12 seconds, `measure.py` a minute and a half, each training run of `learn.py` 18 to 19 minutes, the comparison with `--steps 0` a minute and `track.py` 12 minutes. `track.py` needs about 3 GB of memory, because their filter builds a lookup table of 400 x 400 x 3,840 values.

## Results

### 1. What their frames say about the sensor

`calibrate.py` fits the model to the 475 frames of a person moving behind the wall, using their tracker's saved output as the position.

| | |
|---|---|
| noise floor | 85 counts per bin, measured in bins ahead of the return |
| noise on top of the floor | variance grows by 29.5 counts for every count of signal |
| return area | 1,597 counts per zone at 1 m |
| falloff | r^-2.66 |
| width of the return | 10.0 bins (2.5 ns, 38 cm of range) |
| delay | 2.6 bins after the arrival their tracker's position predicts |
| brightness of the zones | 0.50 to 1.46 of the average, and 2 of the 16 are dead |

![calibration](results/calibration.png)

Three of these are on the paper's list of things the score does not model.

- The return is 10 bins wide. In their code the rendered return is a box one bin wide on a squared-time axis, which is about 9 cm of range at 1 m.
- The zones are not equally bright. The column at the far end of the wall patch gets half of what the middle columns get (bottom left panel).
- The noise is not flat. Its variance grows in a straight line with the signal, the way photon noise does, and in the brightest bins it is 2.8 times the floor (bottom right panel). The line fits within 5% up to 400 counts. Above that, in 1.7% of the bins, the variance grows more slowly than the line.

The falloff sits between the r^-2 of an ideal retroreflector and the r^-4 of a diffuse surface, closer to the first, which fits the capture's config (`isDiffuse: False`).

### 2. The bound

For one frame (1/30 s), straight out from the centre of their wall patch, which is 0.76 m wide and 0.74 m tall:

| Distance from the wall | Along the wall | Height | Depth |
|---|---|---|---|
| 0.6 m | 1.9 cm | 1.8 cm | 0.8 cm |
| 0.8 m | 3.7 cm | 3.5 cm | 1.1 cm |
| 1.0 m | 7.3 cm | 6.9 cm | 1.7 cm |
| 1.2 m | 13.5 cm | 12.5 cm | 2.5 cm |
| 1.4 m | 23.7 cm | 21.6 cm | 3.8 cm |
| 1.6 m | 47.8 cm | 38.5 cm | 6.9 cm |

Depth is known 2 to 7 times better than sideways position, and every 0.4 m further from the wall costs a factor of 3 to 4 sideways. In the map the white line is where their tracker put the person, the red ellipses are the bound at three depths (95%), and the ticks at the bottom are the zones.

![map](results/map.png)

The two effects from result 1 matter. With equal zones and a flat noise floor the bound at 1 m would be 5.6 cm along the wall. With the measured zone gains and shot noise it is 7.3 cm.

### 3. A maximum likelihood fit reaches the bound, up to a point

`estimate.py` fits position and brightness to one frame, starting from a coarse grid search. On simulated frames it is within 10% of the bound on all three axes out to 1.1 m (300 frames per distance). Past that it falls behind, first in depth: 28% at 1.2 m, and at 1.6 m its depth error is 41 cm against a bound of 7.

### 4. The real frames scatter 1.2 times more than the model predicts

The capture has no ground truth, so I measure scatter: how far each frame's estimate lands from a quadratic through the three frames before and after it.

| Distance from the wall | Bound | Simulated, one gain and flat noise | Simulated, full model | Their frames |
|---|---|---|---|---|
| 0.5 to 0.7 m | 2.4 cm | 2.3 cm | 3.3 cm | 3.4 cm |
| 0.7 to 0.9 m | 4.7 cm | 5.0 cm | 5.8 cm | 6.5 cm |
| 0.9 to 1.1 m | 9.1 cm | 12.3 cm | 12.3 cm | 16.8 cm |
| 1.1 to 1.3 m | 16.4 cm | 20.2 cm | 23.1 cm | 27.9 cm |

(Along the wall. The other axes are in `results/results.json`.) The scatter statistic reads 1.25 to 1.4 times the bound even on simulated frames, because the neighbours it compares to are noisy too.

My first model had one brightness for all zones and a flat noise floor. Over the four bands and three axes, their frames scatter 1.3 to 2.0 times more than frames simulated that way (median 1.7). With zone gains and shot noise the ratio is 0.9 to 1.6 (median 1.2). So those two effects explain most of the gap, and something worth about 1.2 is still missing.

![estimator](results/estimator.png)

The median gap between my single-frame estimate and their tracker's output is 6.9 cm along the wall, 4.8 cm in height and 3.9 cm in depth.

### 5. Their tracker with four scores

`track.py` imports their `particle_filter.py` and changes one thing, the score:

- their dot product, as released (1,000 particles, a 7 cm step per frame, scores raised to the power 3),
- the likelihood of my model, with the brightness of each frame treated as unknown,
- a learned score: a network of 25,000 parameters that looks at a window of each zone's histogram around the arrival time a guess predicts. `learn.py` trains it on simulated frames only, to pick the true position out of 48 candidates. It is not given the noise model, the zone gains or the pulse shape.
- the same network trained on a loosened simulator (`--loose 0.2`). For every training frame the sensor is redrawn: the gain of each zone, the width of the return and the shot noise move by about 20%, the floor of each zone by 10%, the delay by 0.8 bins and the falloff exponent by 0.2, and neighbouring bins get a correlation between 0 and 0.44.

With a sharp score the particle cloud collapses when nothing is in view and then cannot find the person, so for the new scores 50 of the 1,000 particles are redrawn from the starting box every frame.

**Their code reproduces their track.** Run on their frames, the mean of the particles lands 1.2 cm, 1.2 cm and 0.8 cm (median, per axis) from the particles they saved. Two runs of mine with different seeds differ by 1.5, 1.1 and 0.9 cm.

**The network learns the likelihood.** On 960 fresh simulated frames its cross-entropy is 2.54 nats against 2.51 for the likelihood (chance is 3.87).

**A loosened simulator makes a sturdier score.** Cross-entropy in nats on another 960 simulated frames, the same frames for every row:

| Score | Calibrated sensor | Loosened sensors |
|---|---|---|
| model likelihood | 2.52 | 3.74 |
| learned on the calibrated simulator | 2.56 | 3.47 |
| learned on the loosened simulator | 2.67 | 2.86 |

An error of 20% in the sensor's constants takes the likelihood almost back to chance. The network trained on the loosened simulator gives up 0.15 nats on the calibrated sensor and keeps most of its skill when the sensor is off.

**On simulated frames along their path, where the truth is known:**

| Score | Step per frame | Error along the wall | Height | Depth | Total |
|---|---|---|---|---|---|
| their dot product | 7 cm | 7.4 cm | 5.5 cm | 4.1 cm | 10.1 cm |
| model likelihood | 7 cm | 5.5 cm | 5.6 cm | 3.9 cm | 8.7 cm |
| learned score | 7 cm | 5.7 cm | 6.2 cm | 4.2 cm | 9.4 cm |
| model likelihood | 3.5 cm | 4.6 cm | 4.4 cm | 3.3 cm | 7.2 cm |
| learned score | 3.5 cm | 4.8 cm | 4.9 cm | 3.5 cm | 7.7 cm |
| learned, loose simulator | 7 cm | 5.5 cm | 5.4 cm | 4.5 cm | 9.0 cm |
| learned, loose simulator | 3.5 cm | 5.2 cm | 4.5 cm | 4.2 cm | 8.0 cm |

(RMS over 445 frames and 3 runs. The bound for one frame alone, averaged the same way, is 15.7 cm in total, so every tracker gains from using motion.) With nothing else changed the likelihood takes 13% off their error and the learned score 7%. Their particle cloud has a spread of 17 cm along the wall. The likelihood's has 6 cm, so a 7 cm step wastes most particles. With half the step the gains are 29% and 24%. The score from the loosened simulator takes off 11% and 20%: on a sensor that matches the simulator it pays for its caution. Three runs are few: the totals of single runs differ by up to 1.6 cm, but in each of the three every new score beats theirs.

![tracking](results/tracking.png)

**On their real frames there is no truth, so I split the sensor.** I run each tracker twice, once on 7 of the live zones and once on the other 7, in a checkerboard. The noise in the two halves is independent, so two good trackers should agree. I also ask how well the position from one half explains the zones of the other half, using their own normalized dot product as the measure.

| Score | Step | Halves apart, simulated | Halves apart, their frames | Their measure on unseen zones | Gain over their score |
|---|---|---|---|---|---|
| their dot product | 7 cm | 8.4 cm | 10.0 cm | 0.395 | |
| model likelihood | 7 cm | 9.4 cm | 12.4 cm | 0.400 | 0.005 [0.001, 0.009] |
| learned score | 7 cm | 9.0 cm | 13.8 cm | 0.399 | 0.004 [-0.001, 0.009] |
| model likelihood | 3.5 cm | 6.7 cm | 9.7 cm | 0.402 | 0.007 [0.002, 0.012] |
| learned score | 3.5 cm | 6.4 cm | 10.8 cm | 0.400 | 0.005 [0.001, 0.010] |
| learned, loose simulator | 7 cm | 7.3 cm | 11.5 cm | 0.393 | -0.002 [-0.007, 0.004] |
| learned, loose simulator | 3.5 cm | 5.2 cm | 8.6 cm | 0.395 | 0.000 [-0.005, 0.006] |

(Halves apart is the median distance between the two tracks. Brackets are 95% intervals from resampling blocks of 15 frames.)

1. The gain does not carry over. In simulation the likelihood with the smaller step brings the halves 21% closer than their score does. On their frames it is level with their score (9.7 cm against 10.0 cm).
2. The two sharp scores explain unseen zones slightly better by their own measure. The gain is small and for the learned score at their step the interval includes zero. The score from the loosened simulator shows no gain.
3. Every score built on my model loses more between simulation and their frames than their dot product does. The halves are 1.2 times further apart on their frames than in simulation for their dot product, 1.3 to 1.5 times for the likelihood and 1.5 to 1.7 times for both learned scores. Loosening the simulator does not bring that down.
4. The loosened score has the closest halves on their frames, 8.6 cm at the smaller step against 10.0 cm for their score. I do not count that as a win. Its halves are also the closest in simulation, I have no interval for the difference, and its measure on unseen zones is level with theirs.
5. The split test favours smooth trackers. In simulation at the 7 cm step the likelihood is 13% more accurate than their score and its halves are still further apart. So I read the table as how well each score survives real data, not as a ranking of accuracy.

So their handcrafted score holds up. A score that trusts a model more is better exactly as far as the model is right, and result 4 says mine is off by a factor of about 1.2. Loosening the simulator buys robustness to wrong constants, and in simulation that is worth a lot. On their frames it buys nothing I can measure, so what separates my simulator from their sensor is not a wrong constant. It is more likely the form of the model: a point for a body and a Gaussian for a return.

### 6. What would help

Object 1 m from a square 0.75 m patch with equal zones, same fitted levels. The bound there is 6.8 cm sideways and 1.5 cm in depth.

![levers](results/levers.png)

- The width of the return matters most. At the same counts, a return 3 bins wide instead of 10 brings the sideways bound from 6.8 cm to 1.55 cm.
- More light helps less than it would with a flat noise floor. Twice the signal gives 3.7 cm, not 3.4. Sixteen times gives 0.84 cm, where a flat floor would promise 0.37.
- The 250 ps bins are not the bottleneck for a person. Bins eight times wider (2 ns) would cost 9% (6.77 cm to 7.35 cm). For a return 3 bins wide they would cost 48%.
- A wider wall patch helps sideways, but only up to about 1.5 m wide (17.2 cm at 0.25 m, 6.8 cm at 0.75 m, 5.2 cm at 1.5 m, 5.4 cm at 2 m), and depth gets steadily worse (1.4 cm to 2.5 cm). This holds the counts at a given distance fixed.
- More zones barely help. 8 x 8 zones on the same patch with the same total light improve the bound by 1% (6.77 cm to 6.71 cm).
- Moving the sensor helps along the direction it moves. 8 frames from a fixed pose give 2.39 cm. 8 frames swept across 0.75 m of wall give 1.93 cm along the sweep and 2.55 cm in height.

## Limitations

- It is a bound for a model: a point target, a Gaussian return, and noise whose variance is a floor plus a term in proportion to the signal. A person is not a point, and result 4 says the model is still optimistic by about 1.2 times.
- The model is calibrated against their tracker's output, not against ground truth. On average my estimates agree with theirs by construction, and the zone gains could have absorbed errors of their tracker. Scatter and agreement between halves are tested, accuracy is not.
- Every simulated frame comes from my model, so the likelihood is the right answer there by construction and the learned score was trained on the same simulator. Only the real-frame half of result 5 tests either of them.
- The split-sensor test cannot see an error that both halves share, and it rewards smoothing.
- The straight line for the noise is what photon counting would give, but I have not checked the units against the sensor's documentation, and the raw counts show no steps of 29.5. I use the line as a measured fact and nothing more.
- One capture, one person, 0.53 to 1.25 m from the wall. Outside that range the map is an extrapolation.
- Each zone is treated as a point on the wall, and all zones share one noise floor. A real zone covers a patch about 19 cm wide, and per zone the floor ranges from 70 to 94 counts.
- Their preprocessing clips negative values to zero. The fit and the likelihood model that. The bound ignores it.
- The trackers start in the box their saved first frame spans, which leaves out most of the hidden side. Redrawing 50 particles a frame is my addition and I did not tune it. I tried two step sizes and report both.
- One training run of each learned score, one seed. The amount of loosening is one choice and I did not tune it.

## What I'd do next

- Train the score on real frames with known positions. Their supplement describes a retroreflective patch on a translation stage. Captures like that are the training set `learn.py` needs, and they would show whether a learned score can pick up what my simulator lacks.
- Find the missing factor of 1.2. The loosened simulator has correlated bins in it (0.3 in the quiet bins of their frames) and that did not close the gap, so the next candidates are the size of the body and a return that is not symmetric. Both mean simulating a target that is not a point.
- Use a constant-velocity motion model with the sharp scores. The 7 cm random step is tuned for a broad score.
- Extend the bound to two objects: when can the sensor tell there are two?

## Where it went

I took the same question to real captures of many objects, with the noise measured from repeated captures in place of a model: [denali-ceiling](https://github.com/tanRathore/denali-ceiling).

## Data and references

- Somasundaram, Young, Dave, Pediredla, Raskar, "Imaging hidden objects with consumer LiDAR via motion induced sampling", Nature, 2026: https://www.nature.com/articles/s41586-026-10502-x, preprint https://arxiv.org/abs/2605.17865, project page https://cornar.media.mit.edu
- Their code and captures, MIT license: https://github.com/sidsoma/consumer-nlos. `capture/person_tracking.npz` is cut from `paper/captured_data/st_spad_person_tracking` at commit 15314de: bins 15 to 52 rounded to whole counts, the 16 wall points, and the mean of their saved particles for each frame. Their license is in `capture/LICENSE`. `track.py` runs their `particle_filter.py` and `config.py` unchanged. The partition and the sensor in the 3D view are placed where their plotting code draws them.
- O'Toole, Lindell, Wetzstein, "Confocal non-line-of-sight imaging based on the light-cone transform", Nature, 2018 (the confocal measurement model)
