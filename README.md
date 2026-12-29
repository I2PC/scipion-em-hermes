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
setting of the protocol.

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

## How a run directory is laid out

```
extra/
├── dose/                       one json per measured movie
│   ├── movie_000001.json
│   └── movie_000002.json
├── dose_analysis_plot.png
├── dose_analysis_diff_plot.png
└── WARNING.TXT                 persistent dose anomalies, one line per window
```

The json per movie is the contract between the two halves of the protocol. A
movie that already has its file is not measured again, which is what makes
Continue restart the analysis exactly where it stopped; the files are written
atomically so an interrupted batch cannot leave a half-trusted result.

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
├── bin/hermes_dose_analysis.py   the program: a batch of movies in, one json per movie out
├── readers.py                    vitrio and image handler back-ends, one interface
├── dosestats.py                  the arithmetic, no IO, unit tested
├── plots.py                      diagnostic plots
├── protocols/                    the protocols
├── viewers/                      the viewers
└── tests/
```
