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
""" Attaching measurements to the objects of a Scipion set.

 A protocol measures things its output set was not designed to hold - the dose
 of a movie, the orientation of a gain, the average intensity of a particle -
 and the way to keep them is an attribute on the item: an extra column of the
 set, which the viewers show, the star conversions carry, and nothing else has
 to know about.

 The value has to arrive as the pyworkflow wrapper of its own type, because the
 set persists what it is given and a plain python float would be stored as a
 string, which reads back as a string three protocols later.
"""
from pyworkflow.object import Boolean, Float, Integer, String


def setAttribute(obj, label, value):
    """ Attach a measurement to a Scipion object, keeping its python type. """
    if value is None:
        return

    if isinstance(value, bool):
        attr = Boolean(value)
    elif isinstance(value, int):
        attr = Integer(value)
    elif isinstance(value, float):
        attr = Float(value)
    else:
        attr = String(str(value))

    setattr(obj, label, attr)
