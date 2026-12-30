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
""" Viewer of the gain analysis: the gain images with their statistics, the
oriented reference, and the dispersion of the whole thing along the acquisition.
"""
import os

from pyworkflow.viewer import DESKTOP_TKINTER, WEB_DJANGO
from pyworkflow.protocol.params import LabelParam
from pwem.viewers import EmProtocolViewer, ObjectView, showj

from ..lib.constants import (ATTR_GAIN_BACKEND, ATTR_GAIN_MAX, ATTR_GAIN_MEAN,
                         ATTR_GAIN_MIN, ATTR_GAIN_STD)
from ..protocols.protocol_movie_gain import (OUTPUT_ESTIMATED_GAINS,
                                             OUTPUT_MOVIES,
                                             OUTPUT_ORIENTED_GAINS,
                                             OUTPUT_RESIDUAL_GAINS,
                                             HermesProtMovieGain)

GAIN_COLUMNS = ('id _filename _samplingRate %s %s %s %s %s'
                % (ATTR_GAIN_MEAN, ATTR_GAIN_STD, ATTR_GAIN_MIN, ATTR_GAIN_MAX,
                   ATTR_GAIN_BACKEND))


class HermesMovieGainViewer(EmProtocolViewer):
    """ Visualize what the hermes movie gain found: the gain estimated from the
    movies, the external reference once it is oriented, what a correction with it
    leaves behind, and how all of that behaved along the acquisition.
    """
    _label = 'viewer movie gain'
    _environments = [DESKTOP_TKINTER, WEB_DJANGO]
    _targets = [HermesProtMovieGain]

    def _defineParams(self, form):
        form.addSection(label='Visualization')

        for paramName, label, helpText in (
                ('visualizeEstimatedGains', 'Visualize the estimated gains',
                 'One gain image per estimated movie, with the statistics the '
                 'program reported.'),
                ('visualizeOrientedGain', 'Visualize the oriented reference',
                 'The gain reference of the acquisition after the orientation '
                 'search, which is the image the movies are corrected with.'),
                ('visualizeResidualGains', 'Visualize the residual gains',
                 'What the correction left in the movies: it should be flat.'),
                ('visualizeMovies', 'Visualize the output movies',
                 'The movies of the run, associated with the gain of the run.'),
                ('visualizeGainPlot', 'Visualize the gain dispersion',
                 'Standard deviation of every gain image against the movie, '
                 'with the residual on top.')):
            form.addParam(paramName, LabelParam, label=label, help=helpText)

    def _getVisualizeDict(self):
        # Every handler may be called with the name of the action (the web API
        # does, the desktop passes the event or nothing): accept it.
        return {
            'visualizeEstimatedGains':
                lambda e=None: self._visualizeSet(OUTPUT_ESTIMATED_GAINS),
            'visualizeOrientedGain':
                lambda e=None: self._visualizeSet(OUTPUT_ORIENTED_GAINS),
            'visualizeResidualGains':
                lambda e=None: self._visualizeSet(OUTPUT_RESIDUAL_GAINS),
            'visualizeMovies': lambda e=None: self._visualizeSet(OUTPUT_MOVIES),
            'visualizeGainPlot': lambda e=None: self._showPlot(
                self.protocol.getGainPlot()),
        }

    # ------------------------------ views ------------------------------------
    def _visualizeSet(self, outputName):
        """ A table of one output set, with the statistics of the gains. """
        if not self.protocol.hasAttribute(outputName):
            self.infoMessage('The protocol has no %s yet.' % outputName,
                             title='Info message').show()

            return []

        outputSet = getattr(self.protocol, outputName)
        columns = GAIN_COLUMNS if 'Gains' in outputName or \
            outputName == OUTPUT_ORIENTED_GAINS else ''

        viewParams = {showj.MODE: showj.MODE_MD}

        if columns:
            viewParams.update({showj.ORDER: columns, showj.VISIBLE: columns})

        return [ObjectView(self._project, outputSet.getObjId(),
                           outputSet.getFileName(), viewParams=viewParams)]

    def _showPlot(self, filename):
        """ Show a plot the protocol already rendered. """
        if not os.path.exists(filename):
            self.infoMessage('There is no plot yet (%s).'
                             % os.path.basename(filename),
                             title='Info message').show()

            return []

        import matplotlib.pyplot as plt

        dpi = 120
        image = plt.imread(filename)
        height, width = image.shape[0], image.shape[1]
        figure = plt.figure(figsize=(width / float(dpi), height / float(dpi)))
        ax = figure.add_axes([0, 0, 1, 1])
        ax.imshow(image)
        ax.axis('off')
        plt.show()

        # Plots are static images, there is no Scipion object to browse.
        return []
