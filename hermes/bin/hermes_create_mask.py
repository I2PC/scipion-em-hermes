#!/usr/bin/env python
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
""" hermes binary: make a mask, in one go.

 Launched by the protocol with runJob, never imported:

     python hermes_create_mask.py --output mask.mrc --volume map.mrc --threshold 0.02

 The protocol decides what the mask should be and writes the command line; this
 script reads the volume, or draws the shape, applies the post-processing in the
 order it is asked for, and writes the result. Nothing in between is left on
 disk: xmipp chains four or five programs through temporary files to get the
 same mask, one of them per option, and a 512 cubed mask written and read again
 between every operation costs more than all the arithmetic in it.

 The operations themselves are in hermes/lib/maskops.py and the symmetries in
 hermes/lib/symmetries.py, both as functions over arrays: this file is the
 command line, the reading and the writing, and the order. They are separate
 because a mask is wanted by more than the protocol that makes one, and because
 a function over an array is a thing that can be tested without a project.

 Everything here is numpy and scipy over a volume that fits in memory, which a
 mask does; there is no GPU work to give a GPU, the whole of it is arithmetic
 that is bound by moving the voxels once.

 Exit status is 0 when the mask was written, non zero when it was not.
"""
import argparse
import os
import sys

import numpy as np

# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib import maskops
from hermes.lib.imageio import readVolume, writeVolume

#: the shapes, spelled as the protocol spells them: the numbers of an EnumParam
#: belong to the form, and a command line that says "sphere" is a command line
#: that can be read in a log of a run from last year
SHAPES = {name.lower().replace(' ', '_'): index
          for index, name in enumerate(maskops.SHAPE_NAMES)}
COMBINATIONS = {name.lower(): index for index, name in enumerate(maskops.COMBINE_NAMES)}
MORPHOLOGIES = {name.lower(): index for index, name in enumerate(maskops.MORPHOLOGY_NAMES)}
SEGMENTATIONS = ['voxels', 'aminoacids', 'dalton', 'otsu']
OPERATIONS = ['threshold', 'segment', 'postprocess']
#: the types the mask may be written as, and the one that lets the mask decide
DTYPES = {'auto': None, 'int8': np.int8, 'float16': np.float16, 'float32': np.float32}


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        prog='hermes_create_mask',
        description='Make a mask out of a volume, or out of a shape.')
    output = parser.add_argument_group('output')
    output.add_argument('--output', required=True, help='mrc file the mask is '
                        'written to')
    output.add_argument('--sampling-rate', type=float, default=1.0,
                        help='sampling rate of the mask in A/px, written in the '
                             'header; the sampling rate of the input volume when '
                             'the mask comes from one')
    output.add_argument('--dtype', choices=sorted(DTYPES), default='auto',
                        help='write the mask as bytes (int8) when it is binary, '
                             'as half floats (float16) when it is soft, which is '
                             'what "auto" asks; the others are written as they '
                             'were asked for')

    source = parser.add_argument_group('from a volume')
    source.add_argument('--volume', help='the map the mask is made from')
    source.add_argument('--operation', choices=OPERATIONS, default='threshold',
                        help='threshold it, segment it by mass, or take it as '
                             'the mask and only post-process it')
    source.add_argument('--threshold', type=float, default=0.0,
                        help='grey level from which the mask is one')
    source.add_argument('--segment-by', choices=SEGMENTATIONS, default='dalton',
                        help='how the segmentation is told what to keep')
    source.add_argument('--voxels', type=int, default=0,
                        help='number of voxels to keep')
    source.add_argument('--aminoacids', type=int, default=0,
                        help='number of aminoacids the mask holds')
    source.add_argument('--dalton', type=float, default=0.0,
                        help='mass in daltons the mask holds')
    source.add_argument('--lowpass', type=float, default=-1.0,
                        help='low-pass filter the map to this resolution in '
                             'angstroms before deciding anything; negative for '
                             'no filtering')
    source.add_argument('--second-volume', default=None,
                        help='a second map, combined with the first one')
    source.add_argument('--combine', choices=sorted(COMBINATIONS), default='and',
                        help='how the two maps are combined, both of them '
                             'thresholded first')

    geometry = parser.add_argument_group('from a shape')
    geometry.add_argument('--size', type=int, help='edge of the cubic mask, in '
                          'voxels; implies that the mask is a shape')
    geometry.add_argument('--shape', choices=sorted(SHAPES), default='sphere',
                          help='which shape is drawn')
    geometry.add_argument('--radius', type=float, default=-1,
                          help='radius in voxels, half the mask when -1')
    geometry.add_argument('--box-size', type=float, default=-1,
                           help='edge of the box in voxels, half the mask when -1')
    geometry.add_argument('--inner-radius', type=float, default=0,
                          help='inner radius of a crown, in voxels')
    geometry.add_argument('--outer-radius', type=float, default=-1,
                          help='outer radius of a crown, half the mask when -1')
    geometry.add_argument('--height', type=float, default=-1,
                          help='height of a cylinder in voxels, the mask when -1')
    geometry.add_argument('--sigma', type=float, default=-1,
                          help='sigma of the gaussian in voxels, the mask over '
                               'six when -1')
    geometry.add_argument('--border-decay', type=float, default=0,
                          help='width in voxels of the decay of the two borders '
                               'of a raised crown')
    geometry.add_argument('--center', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                          default=None, help='centre of the shape, in voxels and '
                                             'in x y z; the middle of the mask '
                                             'when it is not given')

    post = parser.add_argument_group('post-processing')
    post.add_argument('--remove-small', type=int, default=0,
                      help='drop the pieces of the mask smaller than this many '
                           'voxels; 0 to keep them')
    post.add_argument('--keep-largest', action='store_true',
                      help='keep only the biggest piece of the mask')
    post.add_argument('--symmetry', default=None,
                      help='point group the mask is made to have: c1, c4, d2, t, '
                           'o, i3, ... or a file of generators')
    post.add_argument('--symmetry-center', type=float, nargs=3,
                      metavar=('X', 'Y', 'Z'), default=None,
                      help='centre the symmetry is imposed about, in voxels')
    post.add_argument('--morphology', choices=sorted(MORPHOLOGIES), default=None,
                      help='morphological operation on the white region')
    post.add_argument('--element-size', type=float, default=1,
                      help='radius in voxels of the ball it is done with')
    post.add_argument('--extend', type=int, default=0,
                      help='grow the mask this many voxels out in every direction')
    post.add_argument('--edge', type=int, default=0,
                      help='soften the border of the mask with a raised cosine of '
                           'this many voxels')
    post.add_argument('--smooth', type=float, default=0.0,
                      help='convolve the mask with a gaussian of this sigma, in '
                           'voxels')
    post.add_argument('--invert', action='store_true',
                      help='make the mask the space around what it was')

    return parser.parse_args(argv)


def decideWhereTheParticleIs(volume, args, samplingRate):
    """ Where the particle is, according to the options, in one volume.

    The same rule over both volumes of a comparison, which is what makes the
    comparison a comparison: a grey level, or the same number of brightest
    voxels. Taking the decision twice with two different rules and combining the
    results would be answering two questions and calling it one.
    """
    if args.lowpass and args.lowpass > 0:
        # filtered first, because the threshold that separates particle from ice
        # is only visible once the noise of the map is smaller than the gap
        volume = maskops.lowPassFilter(volume, args.lowpass, samplingRate)

    if args.operation == 'postprocess':
        return volume

    if args.operation == 'segment':
        if args.segment_by == 'otsu':
            return maskops.thresholdMask(volume, maskops.otsuThreshold(volume))

        return maskops.maskByVoxels(volume, _voxelsAskedFor(args, samplingRate))

    return maskops.thresholdMask(volume, args.threshold)


def maskFromVolume(args):
    """ The mask of the volume asked for, before any post-processing. """
    samplingRate = args.sampling_rate
    mask = decideWhereTheParticleIs(readVolume(args.volume), args, samplingRate)

    if args.second_volume:
        other = readVolume(args.second_volume)

        if other.shape != mask.shape:
            raise ValueError('the two volumes compared are of different sizes: '
                             '%s is %s, %s is %s'
                             % (args.volume, mask.shape, args.second_volume,
                                other.shape))

        mask = maskops.combineMasks(
            mask, decideWhereTheParticleIs(other, args, samplingRate),
            COMBINATIONS[args.combine])

    return mask


def _voxelsAskedFor(args, samplingRate):
    """ How many voxels the segmentation is asked to keep. """
    if args.segment_by == 'voxels':
        return args.voxels

    if args.segment_by == 'aminoacids':
        return maskops.voxelsOfMass(args.aminoacids, samplingRate, unit='aminoacids')

    if args.segment_by == 'dalton':
        return maskops.voxelsOfMass(args.dalton, samplingRate)

    raise ValueError('the segmentation "%s" does not count voxels' % args.segment_by)


def maskFromShape(args):
    """ The mask that is only a shape. """
    return maskops.geometricalMask(
        SHAPES[args.shape], args.size, radius=args.radius, boxSize=args.box_size,
        innerRadius=args.inner_radius, outerRadius=args.outer_radius,
        height=args.height, sigma=args.sigma, borderDecay=args.border_decay,
        center=args.center)


def main(argv=None):
    args = parseArgs(argv)

    if args.volume:
        print('Mask from %s (%s)' % (args.volume, args.operation), flush=True)
        mask = maskFromVolume(args)
    elif args.size:
        print('Mask of a %s of %d voxels' % (args.shape.replace('_', ' '), args.size),
              flush=True)
        mask = maskFromShape(args)
    else:
        raise ValueError('a mask comes from a volume (--volume) or from a shape '
                         '(--size and --shape), and neither was given')

    mask = maskops.postProcessMask(
        mask, removeSmall=args.remove_small, keepLargest=args.keep_largest,
        symmetry=args.symmetry, symmetryCenter=args.symmetry_center,
        morphologicalOperation=MORPHOLOGIES[args.morphology] if args.morphology else None,
        elementSize=args.element_size, extend=args.extend, edge=args.edge,
        sigma=args.smooth, invert=args.invert)

    dtype = DTYPES[args.dtype] or maskops.outputDtype(mask)
    writeVolume(args.output, mask, samplingRate=args.sampling_rate, dtype=dtype)

    inside = float((mask > 0.5).sum())
    print('Wrote %s: %s voxels of %s as %s, %d of them inside (%.1f%%)'
          % (args.output, 'x'.join(str(d) for d in mask.shape),
             mask.size, np.dtype(dtype).name, int(inside),
             100.0 * inside / mask.size), flush=True)

    return 0


if __name__ == '__main__':
    try:
        code = main()
    except Exception as error:  # the protocol reads the status, the log reads this
        print('hermes_create_mask: %s' % error, file=sys.stderr)
        # the sentence and not the traceback: the run stops either way, and what
        # a user reads in the log of a failed mask is this line
        code = 1

    sys.exit(code)
