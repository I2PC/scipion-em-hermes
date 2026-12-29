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
next to this file and are launched with the Scipion interpreter.
"""
import os

# ---------------------------------------------------------------------------
# Plugin configuration variables
# ---------------------------------------------------------------------------
HERMES_HOME = 'HERMES_HOME'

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
DEFAULT_MEMORY_BUDGET_MB = 512   # pixels kept in flight by the batched reader
DEFAULT_PERCENTAGE_THRESHOLD = 5.0
DEFAULT_N_SAMPLES = 20
DEFAULT_WINDOW = 50
DEFAULT_PERCENTAGE_WINDOW = 30.0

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

DOSE_PLOT = 'dose_analysis_plot.png'
DOSE_DIFF_PLOT = 'dose_analysis_diff_plot.png'


def doseResultPath(*paths):
    """ Path of the per-movie json result. The protocol passes its extra dir,
    the binary passes --output-dir.
    """
    return os.path.join(*paths)
