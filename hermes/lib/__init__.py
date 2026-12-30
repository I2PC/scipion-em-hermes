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
""" The auxiliary modules of the plugin.

 Everything that is not a protocol, not a program and not the package itself:
 the numerical cores the programs of hermes/bin compute with (gaincore,
 dosestats, extractcore), the image and frame IO they read and write with
 (imageio, readers, extractio), the shared constants of the plugin, and the
 helpers the protocols share (attributes, plots, streaming_base).

 This package on purpose imports nothing: the programs run in an environment
 without the Scipion framework and import only the numerical modules, which
 must stay importable there.
"""
