# scipion-em-hermes

Lightweight quality control protocols for [Scipion](https://scipion.cnb.csic.es/).

hermes is **pure python**, including its programs: there is nothing to compile
and nothing to download. What other plugins call a binary is a python script
under [hermes/bin](hermes/bin), launched with the Scipion interpreter through
`runJob()`.

That is a design constraint, not a shortcut. A protocol step of hermes never
does image processing: it reads metadata, decides what has to be measured and
wires the output sets. The pixels are read in another process, which keeps the
protocol responsive in streaming, makes Continue cheap and lets the IO be done
by a library that is good at it.

## Installation

```bash
scipion3 installp -p /path/to/scipion-em-hermes --devel
```

vitrio is a dependency of the plugin and is installed with it. hermes reads a
whole batch of frames in one asynchronous call through it; that is where the
speed of the dose analysis comes from, so it is not offered as a choice.

[vitrio](https://github.com/gigabit-clowns/vitrio) ships compiled wheels and
needs Python >= 3.10, which is also why the plugin requires it. The Scipion
image handler remains reachable with `--reader imagehandler` on the program
directly, as a reference when comparing the two back-ends — not as a supported
setting of the protocol. It is the one part of hermes that does need the
framework, so it only works when the programs run inside Scipion (see below).

### The environment of the programs

The scripts of `hermes/bin`, which are the ones that read pixels, run with an
interpreter of their own rather than with the one of Scipion:

```bash
python -m hermes.envsetup             # jax for the GPUs this machine has
python -m hermes.envsetup --cpu       # jax, the cpu build
python -m hermes.envsetup --no-jax    # numpy only
python -m hermes.envsetup --report    # ask what is used, install nothing
```

The reason is jax. It is the library that makes the gain estimation fast on a
GPU, and the builds that drive a CUDA version want a numpy that Scipion is not
pinned to. Installing it into Scipion therefore replaces the numpy Scipion was
built with, and a matplotlib compiled against the previous one stops importing:
the whole installation goes down, to gain a quality control protocol. So jax
lives in an environment of its own, under `software/em/hermes/venv`, and the
programs are launched with its interpreter.

None of this is required. Without the environment the programs run with the
interpreter of Scipion and the gain is estimated with numpy on the cpu, which is
the ordinary way to run where there is no GPU; the two back-ends agree down to
the rounding of a float32. `HERMES_VENV` and `HERMES_PYTHON` say where the
environment is and which interpreter to use, in that order.

The environment reaches the plugin through a single `.pth` file pointing at the
source the protocols run from, so the two halves of a protocol always execute
the same code. A `.pth` and not `PYTHONPATH` because a `.pth` is searched after
the packages of the environment itself: the numpy of the environment wins, which
is the point, whereas `PYTHONPATH` is searched first and would let the numpy of
Scipion shadow the one jax was installed against.

## Protocols

### Movie dose analysis

*Movies > hermes - movie dose analysis*

Estimates the mean dose per A² of every movie from a few of its frames,
compares it with a global reference dose, and separates the movies whose dose
is inconsistent with the rest of the dataset into `outputMoviesDiscarded`.
`outputMovies` keeps the dose-consistent ones and carries the measurements as
metadata (`_MEAN_DOSE_PER_ANGSTROM2`, `_STD_DOSE_PER_ANGSTROM2`,
`_DIFF_TO_DOSE_PER_ANGSTROM2`, ...), so they can go straight into CTF
estimation. It is a quality control step: it neither aligns nor corrects.

The reference dose is the one of the acquisition metadata when it agrees with
what was measured, and the experimental median otherwise. Two plots show the
dose along the acquisition and the difference of every movie against the
reference; a warning is written when a whole window of movies is faulty, which
points at the beam or at the metadata rather than at a movie.

**Movies per batch** is the parameter that matters for speed. The program is
called once per batch, and a batch is read by vitrio in a single asynchronous
call: the cost of opening a movie is paid once per batch instead of once per
frame. Grow it until the memory of the frames in flight (**Memory per batch**)
fills, or until the analysis of a batch takes longer than you want to wait in
streaming.

### Movie gain estimation

*Movies > hermes - movie gain*

Re-derives the gain of the detector from the movies themselves, and gives it
back to the movies. The assumption is that a detector multiplies each pixel by a
factor that does not change from frame to frame, so the distribution of the
values of a column — or of a row — through all the frames is a smoothed version
of the distribution of the pixel factors; the smoothing that makes the result
smoothest, measured as total variation, is the gain. Nothing is calibrated
against a reference image, and no prior gain is needed.

`estimatedGains` holds one image per estimated movie, `residualGains` the
deviation of every movie from the gain of the run, and `outputMovies` carries the
final gain in its metadata so downstream protocols apply it. **Movies per gain**
(**movieStep**) estimates only every n-th movie, as the Xmipp protocol does: the
gain of a detector does not drift within a session, and reading frames is the
cost.

With an external gain supplied, **estimate orientation** searches the eight
rotations and mirrors of that gain against the estimated one and takes the one
that correlates — a gain mounted in a different orientation than the metadata
says is common, and correlating negatively means it is inverted. **Normalise**
scales the result to mean 1, which is what Scipion expects of a gain.

The numerical core is `hermes/lib/gaincore.py`, a transcription of the Xmipp
`movie_estimate_gain` that is tested against a loop-by-loop reading of the C++.
It runs on jax — on the GPU when the protocol has one, see **Use GPU** and **GPU
devices** — and on numpy when jax is not in the environment of the programs.
Which of the two was used, and on which device, is recorded per movie in the json
of the result and shown in the summary.

## How a run directory is laid out

```
extra/
├── dose/                       one json per measured movie
│   ├── movie_000001.json
│   └── movie_000002.json
├── dose_analysis_plot.png
├── dose_analysis_diff_plot.png
├── gains/                      one gain and one json per estimated movie
│   ├── movie_000001_gain.mrc
│   └── movie_000001_gain.json
├── residualGains/              deviation of each movie from the gain of the run
├── setup/                      the gain of the run: one estimate, the oriented
│   └── gainSetup.json          gain, the final gain and how they were obtained
├── gain_analysis_plot.png
└── WARNING.TXT                 persistent dose anomalies, one line per window
```

The json per movie is the contract between the two halves of the protocol. A
movie that already has its file is not measured again, which is what makes
Continue restart the analysis exactly where it stopped; the files are written
atomically so an interrupted batch cannot leave a half-trusted result. The gain
is written before its json, so a json is only ever found next to a complete
image — a result without its image is discarded and estimated again.

## Design notes

* **Streaming.** The protocol is a `ProtStreamingBase`: one step runs a
  generator that watches the input set and inserts a step per batch as movies
  arrive, and the outputs stay open until the input closes. It needs at least
  3 threads (generator, executor, batches).
* **No race on the outputs.** Batches finish out of order, so no batch step
  writes an output set. `_stepsCheck()`, which the executor calls on a timer
  in a single thread, collects the results of whatever finished and publishes
  the decisions. The reference dose and the sliding window are therefore
  updated in one place, in movie order.
* **Two interpreters, one code.** The protocols run inside Scipion and the
  programs run in the environment of `envsetup`, because the numpy jax needs and
  the numpy Scipion is pinned to do not fit in one site-packages. What passes
  between them is a manifest in and a json out, and the plugin is arranged so
  that neither side can notice: the numerical modules import numpy and nothing
  else, and the framework import of the package is optional.
* **The GPU is an opportunity, never a requirement.** The protocol asks the
  executor for a device with `%(GPU)s` and the program sets
  `CUDA_VISIBLE_DEVICES` from it before importing jax — pyworkflow never does
  that for a plugin. Without a device, without jax or without a machine that has
  either, the same code runs on numpy and the result is the same to the rounding
  of a float32; only the time changes.
* **vitrio, used the way it is meant to be used.** One loader per process with
  a reader cache the size of the batch (opening a stack costs more than reading
  a frame from it), the frames of the whole batch in a single
  `read_batch_async` into preallocated arrays, a few chunks in flight at a
  time, and the mean taken as each chunk lands. EER movies go through the
  detector event provider, which counts the events into the number of frames
  the user asks for.

## Layout

```
hermes/
├── bin/                          the programs, launched with runJob
│   ├── hermes_dose_analysis.py   a batch of movies in, one json per movie out
│   ├── hermes_movie_gain.py      a batch of movies in, one gain per movie out
│   └── hermes_extract_particles.py  a block of micrographs in, a stack per micrograph out
├── lib/                          the modules the programs and protocols share
│   ├── gaincore.py               the arithmetic of the gain, no IO, unit tested
│   ├── dosestats.py              the arithmetic of the dose, no IO, unit tested
│   ├── extractcore.py            the arithmetic of the extraction, no IO, unit tested
│   ├── readers.py                vitrio and image handler back-ends, one interface
│   ├── imageio.py                mrc in and out, written atomically
│   ├── extractio.py              stacks and micrographs through vitrio
│   ├── constants.py              the shared constants of the plugin
│   ├── attributes.py             shared attribute helpers
│   ├── streaming_base.py         the streaming machinery the protocols share
│   ├── plots.py                  diagnostic plots
│   └── bibtex.py                 the citation
├── envsetup.py                   creates the environment the programs run in
├── protocols/                    the protocols
├── viewers/                      the viewers
└── tests/
```
