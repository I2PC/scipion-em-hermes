# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * GNU General Public License v3 (GPLv3)
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# ******************************************************************************
""" Constants shared by the hermes protocols and by the binaries in hermes/bin.

hermes is a pure Python plugin: its "binaries" are python scripts that live
next to this file. They are launched with the interpreter of the hermes
environment, not with the one of Scipion - see hermes/envsetup.py for why the
two are kept apart.
"""
import os

# ---------------------------------------------------------------------------
# Plugin configuration variables
# ---------------------------------------------------------------------------
#: python environment holding the numerical dependencies (jax, vitrio, ...),
#: created with "python -m hermes.envsetup"
HERMES_VENV = 'HERMES_VENV'
#: interpreter used to launch the scripts of hermes/bin
HERMES_PYTHON = 'HERMES_PYTHON'

# ---------------------------------------------------------------------------
# IO back-ends available to the binaries
# ---------------------------------------------------------------------------
READER_VITRIO = 'vitrio'
READER_IMAGE_HANDLER = 'imagehandler'
READERS = [READER_VITRIO, READER_IMAGE_HANDLER]

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_BATCH_SIZE = 10          # movies handed to the binary in one call
DEFAULT_FRAMES_PER_MOVIE = 3     # frames sampled per movie (first, ..., last)
DEFAULT_EER_FRAMES = 40          # subframes of an EER grouped into one fraction
DEFAULT_WORKERS = 8              # IO threads inside one binary invocation
DEFAULT_MEMORY_BUDGET_MB = 256   # pixels kept in flight by the batched reader
DEFAULT_PERCENTAGE_THRESHOLD = 5.0
DEFAULT_N_SAMPLES = 20
DEFAULT_WINDOW = 50
DEFAULT_PERCENTAGE_WINDOW = 30.0

# ---------------------------------------------------------------------------
# Defaults of the gain estimation
# ---------------------------------------------------------------------------
DEFAULT_FRAME_STEP = 5           # frames of the movie that take part
DEFAULT_MOVIE_STEP = 250         # movies of the set that take part
DEFAULT_GAIN_BATCH_SIZE = 4      # movies per call of the gain program
DEFAULT_MAX_SIGMA = 3.0          # widest histogram smoothing tried
DEFAULT_SIGMA_STEP = 0.5         # step between the sigmas of the search
DEFAULT_GAIN_ITERATIONS = 1      # correction, apply, correct again

# ---------------------------------------------------------------------------
# Defaults of the particle extraction
# ---------------------------------------------------------------------------
#: micrographs handed to the extraction program in one call, and therefore
#: extracted by one step of the protocol.
DEFAULT_MICROGRAPHS_PER_BLOCK = 4
#: threads the extraction program uses for the micrographs of its block; the
#: steps themselves are parallelised by the protocol.
DEFAULT_THREADS_PER_BLOCK = 1
#: how far a pixel must be from the median of its micrograph, in robust
#: standard deviations (median absolute deviations scaled to them), to be taken
#: for dust. Five is a spike on any micrograph; two starts eating the ice.
DEFAULT_DUST_THRESHOLD = 5.0
#: pixels the extraction program lets itself hold at a time, per micrograph.
DEFAULT_MEMORY_CHUNK_MB = 128

# ---------------------------------------------------------------------------
# Data types the particle stacks may be written as
# ---------------------------------------------------------------------------
DT_FLOAT32 = 'float32'
DT_FLOAT16 = 'float16'
#: the order is the order of the choice offered to the user, and the first is
#: the default: a normalized particle is a number of the order of one, and the
#: half of a float carries the four significant digits a micrograph is worth
#: while halving the disk the particles take.
OUTPUT_DTYPES = [DT_FLOAT16, DT_FLOAT32]
DEFAULT_OUTPUT_DTYPE = DT_FLOAT16

# ---------------------------------------------------------------------------
# Results of the extraction binary (relative to the protocol extra dir)
# ---------------------------------------------------------------------------
EXTRACT_DIR = 'extraction'
#: the stacks live apart from the results, so that the disk of a run can be
#: cleaned without losing what was measured.
STACK_DIR = 'stacks'
#: one json per micrograph, the contract between the binary and the protocol:
#: a micrograph that has its json is not extracted again, which is what makes
#: Continue cheap here as it is in the dose analysis.
EXTRACT_FILE_PATTERN = 'micrograph_%06d.json'
STACK_FILE_PATTERN = 'micrograph_%06d.mrcs'

# ---------------------------------------------------------------------------
# Results of the dose analysis binary (relative to the protocol extra dir)
# ---------------------------------------------------------------------------
DOSE_DIR = 'dose'
#: one json per movie, written by the binary and consumed by the protocol.
#: Keeping one file per movie is what makes Continue cheap: a movie that
#: already has its file is not measured again.
DOSE_FILE_PATTERN = 'movie_%06d.json'
WARNING_FILE = 'WARNING.TXT'

# ---------------------------------------------------------------------------
# Results of the CTF estimation binary (relative to the protocol extra dir)
# ---------------------------------------------------------------------------
CTF_DIR = 'ctf'
#: one json per micrograph, the contract between the program and the protocol:
#: the files are the authority on what was measured, which is what lets a
#: Continue, a restart and a crash land on the same output. Named by id and not
#: by the micrograph file name, so that two micrographs of a set sharing a name
#: cannot answer for each other.
CTF_FILE_PATTERN = 'micrograph_%06d.json'
#: the diagnostic spectrum, named as the cisTEM plugin names its own so that a
#: viewer written for one finds the other's.
CTF_PSD_FILE_PATTERN = 'micrograph_%06d_ctf.mrc'
#: the 1D curves, named as ctffind names its own.
CTF_AVROT_FILE_PATTERN = 'micrograph_%06d_ctf_avrot.txt'
#: micrographs per call of the program. One estimation takes about a second, so
#: the Scipion bookkeeping of a step costs about as much as the work; the limit
#: is how long a user waits for the first results in streaming.
DEFAULT_CTF_BATCH_SIZE = 25
#: what a micrograph whose CTF could not be estimated gets, in the defocus pair,
#: the astigmatism angle, the fit quality and the resolution. It is the marker
#: xmipp uses too, so a CTF set of hermes and one of xmipp mean the same thing to
#: everything downstream.
CTF_WRONG_DEFOCUS = -999.0
#: the second defocus of a failed one, which is what keeps U >= V true of the
#: pair even when neither is a measurement.
CTF_WRONG_DEFOCUS_V = -1.0

# ---------------------------------------------------------------------------
# Metadata added to the output movies (same labels as the xmipp protocol, so
# existing viewers, reports and star conversions keep working)
# ---------------------------------------------------------------------------
ATTR_MEAN_DOSE = '_MEAN_DOSE_PER_ANGSTROM2'
ATTR_STD_DOSE = '_STD_DOSE_PER_ANGSTROM2'
ATTR_MIN_DOSE = '_MIN_DOSE_PER_FRAME'
ATTR_MAX_DOSE = '_MAX_DOSE_PER_FRAME'
ATTR_DIFF_DOSE = '_DIFF_TO_DOSE_PER_ANGSTROM2'
ATTR_GLOBAL_DOSE = '_GLOBAL_DOSE_PER_ANGSTROM2'
ATTR_USING_EXPERIMENTAL = '_USING_EXPERIMENTAL_DOSE'

# ---------------------------------------------------------------------------
# Metadata added to the output micrographs of the motion correction: the two
# numbers that say whether a movie was worth aligning. They are attributes, so
# they reach the set's table as columns the way the dose numbers do (a label or
# a comment is not a column).
# ---------------------------------------------------------------------------
ATTR_MC_DRIFT = '_drift_px'
ATTR_MC_UNMODELLED = '_unmodelled_px'

DOSE_PLOT = 'dose_analysis_plot.png'
DOSE_DIFF_PLOT = 'dose_analysis_diff_plot.png'

# ---------------------------------------------------------------------------
# Results of the movie gain binary (relative to the protocol extra dir)
# ---------------------------------------------------------------------------
GAIN_DIR = 'gains'
#: the residual is the same measurement done with a gain already applied, so it
#: lives in a directory of its own and keeps the file names of the estimation.
RESIDUAL_DIR = 'residualGains'
GAIN_FILE_PATTERN = 'movie_%06d_gain.mrc'
GAIN_STATS_PATTERN = 'movie_%06d_gain.json'
#: the external gain after the orientation search, and the gain that ends up
#: associated with the output movies (one of the two above, maybe normalized).
ORIENTED_GAIN_FILE = 'orientedGain.mrc'
FINAL_GAIN_FILE = 'finalGain.mrc'
#: what the program decided about the external gain, written by the prepare step
#: and read by the protocol: source, correlation, rotations, mirror, inversion.
GAIN_SETUP_FILE = 'gainSetup.json'
GAIN_PLOT = 'gain_analysis_plot.png'

# ---------------------------------------------------------------------------
# Metadata added to the output gains (same labels as the xmipp protocol, so
# existing viewers, reports and star conversions keep working)
# ---------------------------------------------------------------------------
ATTR_GAIN_MEAN = '_GAIN_MEAN'
ATTR_GAIN_STD = '_GAIN_STD'
ATTR_GAIN_MIN = '_GAIN_MIN'
ATTR_GAIN_MAX = '_GAIN_MAX'
ATTR_GAIN_BACKEND = '_GAIN_BACKEND'

# ---------------------------------------------------------------------------
# Metadata added to the extracted particles (the same name xmipp gives to the
# average intensity of the box, so the star conversions carry it to relion)
# ---------------------------------------------------------------------------
ATTR_LOCAL_AVERAGE = '_LOCAL_AVERAGE'

#: how many coordinates a micrograph must have to be worth a bar of its own in
#: the plot of the extraction
EXTRACT_PLOT = 'extraction_plot.png'

# ---------------------------------------------------------------------------
# Motion correction (a batch of movies, aligned and summed to micrographs)
# ---------------------------------------------------------------------------
#: extra subdirectory of the run that holds the per-movie results
MC_DIR = 'motion'
#: one json per movie, the contract between the protocol and the binary
MC_FILE_PATTERN = 'movie_%06d.json'
#: the aligned micrograph the binary writes for one movie
MC_MIC_SUFFIX = '_aligned_mic.mrc'
#: the sums of the odd and the even frames, when the split is asked for: the
#: frames are aligned once, all together, and only the summing splits
MC_MIC_SUFFIX_ODD = '_aligned_mic_ODD.mrc'
MC_MIC_SUFFIX_EVN = '_aligned_mic_EVN.mrc'
#: the plot of the global shift trajectory the binary writes for one movie
MC_PLOT_SUFFIX = '_global_shifts.png'
#: movies handed to the binary in one call: they share one process, one JAX
#: context and one gain reference, and are aligned one at a time (the GPU
#: memory is the per-movie limit, not the batch size). Sixteen, not a handful:
#: every block is a fresh process paying ~8-10 s of python/jax startup plus up
#: to ~20 s of poll latency before the next one, and that is ~4 s per movie at
#: a batch of four but ~1 s at sixteen; the memory of a block is flat per movie
#: (the reader keeps two open readers, not one per movie), so a long block costs
#: nothing. Measured on 30 movies: blocks of four ran 21 s/movie of wall time,
#: of which ~4 was startup, while the steady per-movie work is ~12.
DEFAULT_MC_BATCH_SIZE = 16
#: the convergence tolerance, in unbinned px, a parity target for the
#: MotionCor3 it is measured against
DEFAULT_MC_TOLERANCE = 0.2
#: frames per group of the global stage (1: every frame against the rest)
DEFAULT_MC_GROUP = 1
#: frames per group of the patch stage
DEFAULT_MC_GROUP_LOCAL = 4
#: the patch grid; (0, 0) means full-frame alignment only
DEFAULT_MC_PATCHES = (5, 5)
#: alignment iterations of the global stage
DEFAULT_MC_ITERATIONS = 15


# ---------------------------------------------------------------- picking ----
#: extra subdirectory of the run that holds the per-micrograph picking results
PICK_DIR = 'picking'
#: one json per micrograph, the contract between the protocol and the binary
PICK_FILE_PATTERN = 'micrograph_%06d.json'
#: the model a block teaches and the rest of the stream applies
PICK_MODEL_FILE = 'picking_model.npz'
#: how many micrographs teach the model, and how many go to the binary at once.
#: Twenty-four, in the 20-30 band the method asks for: the model is the recurrence
#: of a size and a shape ACROSS micrographs, so below ~15 it starts calling one
#: ice patch characteristic, and above ~30 the first coordinates of a stream are
#: held back too long to be worth streaming for.
DEFAULT_PICK_BLOCK_SIZE = 24


def doseResultPath(*paths):
    """ Path of the per-movie json result. The protocol passes its extra dir,
    the binary passes --output-dir.
    """
    return os.path.join(*paths)
