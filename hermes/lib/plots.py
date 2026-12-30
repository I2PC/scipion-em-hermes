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
""" Diagnostic plots of the dose analysis.

 Written with the object oriented interface of matplotlib and an Agg canvas:
 these are produced inside a running protocol, which must not touch the figure
 state of the Scipion user interface.
"""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _saveFigure(figure, filename, dpi=120):
    """ Render a figure to a png without going through pyplot. """
    if not filename:
        return None

    FigureCanvasAgg(figure)
    figure.savefig(filename, dpi=dpi, bbox_inches='tight')

    return filename


def _scatterWithLimits(figureLabel, xlabel, ylabel, title, ids, values,
                       limits, labels):
    """ One scatter of values against the movie ids, with horizontal limits. """
    figure = Figure(figsize=(7, 4))
    ax = figure.add_subplot(111)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.scatter(ids, values, s=10, zorder=3)

    for value, label, style in zip(limits, labels,
                                   ('-', '-.', '-.')):
        if value is None:
            continue

        ax.axhline(y=value, linestyle=style,
                   color='g' if style == '-' else 'r', label=label)

    if any(l is not None for l in limits):
        ax.legend(fontsize='small')

    return figure


def plotDoseAnalysis(filename, doseValues, medianGlobal=None, lower=None,
                     upper=None, movieIds=None):
    """ Measured dose of every movie, with the reference and the limits. """
    if not len(doseValues):
        return None

    if movieIds is None:
        movieIds = list(range(1, len(doseValues) + 1))

    figure = _scatterWithLimits(
        'dose', 'Movies ID', 'Dose (e- impacts per A2)', 'Dose vs time',
        movieIds, doseValues,
        (medianGlobal, upper, lower),
        ('Reference dose', 'Upper limit dose', 'Lower limit dose'))

    return _saveFigure(figure, filename)


def plotGainDispersion(filename, movieIds, stdValues, residualIds=None,
                       residualStd=None):
    """ How much the estimated gains vary from pixel to pixel, movie by movie.

    A gain image is a pattern, and its standard deviation says how strong the
    pattern is: a curve that jumps is a detector (or a specimen) that changed
    during the acquisition. The residual, when there is one, is drawn on the same
    axes because the question they answer together is "how much of this pattern
    did the gain reference in use fail to take away".
    """
    if not len(movieIds):
        return None

    figure = Figure(figsize=(7, 4))
    ax = figure.add_subplot(111)
    ax.grid(True)
    ax.set_xlabel('Movies ID')
    ax.set_ylabel('Standard deviation of the gain image')
    ax.set_title('Gain dispersion along the acquisition')

    ax.scatter(movieIds, stdValues, s=14, zorder=3, label='estimated gain')

    if residualIds and residualStd:
        ax.scatter(residualIds, residualStd, s=14, marker='x', zorder=3,
                   label='residual gain')
        ax.legend(fontsize='small')

    if len(stdValues) > 1:
        import numpy as np

        ax.axhline(y=float(np.median(stdValues)), linestyle='-.', color='r',
                   label='median')

    return _saveFigure(figure, filename)


def plotDoseAnalysisDiff(filename, differences, percentageThreshold=5,
                         movieIds=None):
    """ Percentage difference of every movie against the reference dose. """
    if not len(differences):
        return None

    if movieIds is None:
        movieIds = list(range(1, len(differences) + 1))

    import numpy as np

    figure = _scatterWithLimits(
        'dose difference', 'Movies ID', 'Dose differences (%)',
        'Dose differences with respect to the global median vs time',
        movieIds, differences,
        (float(np.median(differences)), percentageThreshold,
         -percentageThreshold),
        ('Median dose difference', 'Upper limit dose', 'Lower limit dose'))

    return _saveFigure(figure, filename)
