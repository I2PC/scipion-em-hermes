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
""" Viewer of the dose analysis: the accepted and discarded movies with their
 dose scores, and the two diagnostic plots.
"""
import os

from pyworkflow.viewer import DESKTOP_TKINTER, WEB_DJANGO
from pyworkflow.protocol.params import LabelParam
from pwem.viewers import EmProtocolViewer, ObjectView, showj

from ..lib.constants import ATTR_DIFF_DOSE, ATTR_MEAN_DOSE, ATTR_STD_DOSE
from ..protocols.protocol_movie_dose_analysis import (OUTPUT_MOVIES,
                                                      OUTPUT_MOVIES_DISCARDED,
                                                      HermesProtMovieDoseAnalysis)

MOVIE_COLUMNS = ('id _filename _samplingRate _acquisition._dosePerFrame '
                 '_acquisition._doseInitial %s %s %s'
                 % (ATTR_MEAN_DOSE, ATTR_STD_DOSE, ATTR_DIFF_DOSE))


class HermesMovieDoseAnalysisViewer(EmProtocolViewer):
    """ Visualize the selection done by the hermes movie dose analysis: which
    movies were kept, which were discarded, and how the dose behaved along the
    acquisition.
    """
    _label = 'viewer dose analysis'
    _environments = [DESKTOP_TKINTER, WEB_DJANGO]
    _targets = [HermesProtMovieDoseAnalysis]

    def _defineParams(self, form):
        form.addSection(label='Visualization')
        form.addParam('visualizeMovies', LabelParam,
                      label='Visualize accepted movies',
                      help='Accepted movies with their dose scores.')
        form.addParam('visualizeDiscardedMovies', LabelParam,
                      label='Visualize discarded movies',
                      help='Discarded movies with their dose scores.')
        form.addParam('visualizeDoseVsTime', LabelParam,
                      label='Visualize dose vs time',
                      help='Measured dose of every movie against the reference '
                           'and the accepted interval.')
        form.addParam('visualizeDoseDiffVsTime', LabelParam,
                      label='Visualize dose difference vs time',
                      help='Percentage difference of every movie against the '
                           'reference dose.')

    def _getVisualizeDict(self):
        # Every handler may be called with the name of the action (the web
        # API does, the desktop passes the event or nothing): accept it.
        return {'visualizeMovies': lambda e=None: self._visualizeMovies(OUTPUT_MOVIES),
                'visualizeDiscardedMovies':
                    lambda e=None: self._visualizeMovies(OUTPUT_MOVIES_DISCARDED),
                'visualizeDoseVsTime': self._visualizeDoseTime,
                'visualizeDoseDiffVsTime': self._visualizeDoseDiffTime}

    # ------------------------------ views ------------------------------------
    def _visualizeMovies(self, outputName):
        """ A table of the movies of one output set, ordered by dose. """
        if not self.protocol.hasAttribute(outputName):
            self.infoMessage('The protocol has no %s yet.' % outputName,
                             title='Info message').show()

            return []

        movies = getattr(self.protocol, outputName)

        return [ObjectView(self._project, movies.getObjId(),
                           movies.getFileName(),
                           viewParams={showj.MODE: showj.MODE_MD,
                                       showj.ORDER: MOVIE_COLUMNS,
                                       showj.VISIBLE: MOVIE_COLUMNS})]

    def _visualizeDoseTime(self, e=None):
        return self._showPlot(self.protocol.getDosePlot())

    def _visualizeDoseDiffTime(self, e=None):
        return self._showPlot(self.protocol.getDoseDiffPlot())

    def _showPlot(self, filename):
        """ Show a plot already rendered by the protocol. """
        if not os.path.exists(filename):
            self.infoMessage('There is no plot yet (%s).' % os.path.basename(filename),
                             title='Info message').show()

            return []

        import matplotlib.pyplot as plt

        dpi = 120
        image = plt.imread(filename)
        height, width = image.shape[0], image.shape[1]
        figure = plt.figure(figsize=(width / dpi, height / dpi))
        ax = figure.add_axes([0, 0, 1, 1])
        ax.imshow(image)
        ax.axis('off')
        plt.show()

        # Plots are static images, there is no Scipion object to browse.
        return []
