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
""" Make a mask: from a map, or from a shape, and then post-process it.

 A mask is the volume that says which part of a reconstruction is the particle,
 and everything downstream - refinement, subtraction, local resolution, the
 sharpening that needs a solvent to estimate itself from - asks for one.

 The mask comes from one of two places:

 * a **volume**, in which case the question is where the density of the particle
   stops and the ice begins. That is a threshold, or a mass - the brightest
   voxels that add up to the 300 kDa you think you have - or Otsu's valley
   between the two populations of the map. The map may be low-pass filtered
   first, which is often what makes the threshold visible at all, and it may be
   compared with a second map, which is how the part of a particle that is
   different from another one is isolated.
 * a **shape**: sphere, box, crown, cylinder, gaussian, raised cosine, raised
   crown, drawn in a box of the size asked for. Nothing is read, and the mask is
   what it is by construction.

 Then it is post-processed, in the order the options are listed below and for
 the reasons written there: the pieces are chosen, the symmetry is imposed, the
 morphology is applied, the mask is extended and softened, and the inversion -
 because a solvent mask is a particle mask turned inside out - is last.

 Whatever the mask is made of, one program makes it: hermes/bin/
 hermes_create_mask.py, launched once with runJob. The operations are functions
 in hermes/lib/maskops.py and the point groups in hermes/lib/symmetries.py, and
 the protocol never reads a voxel: it decides, it asks, and it wraps the file
 that comes out in the VolumeMask the rest of Scipion expects.

 Derived from the xmipp protocol of the same name, with the feature-file source
 left out - it is a phantom builder, not a mask - and with the low-pass filter,
 the comparison between two maps, the extension and the soft edge of relion's
 create 3d mask added to it.
"""
import math
import os

from pyworkflow import VERSION_3_0
from pyworkflow.protocol.params import (BooleanParam, EnumParam, FloatParam,
                                        IntParam, PointerParam, StringParam,
                                        LEVEL_ADVANCED)
from pwem.objects import VolumeMask
from pwem.protocols import EMProtocol

from .. import Plugin
from ..lib import maskops, symmetries

#: the program that makes the mask, in hermes/bin
CREATE_MASK_SCRIPT = 'hermes_create_mask.py'

#: the name of the only output of the protocol
OUTPUT_MASK = 'outputMask'

#: where the mask comes from
SOURCE_VOLUME, SOURCE_GEOMETRY = range(2)
#: what is asked of the volume
OPERATION_THRESHOLD, OPERATION_SEGMENT, OPERATION_POSTPROCESS = range(3)
#: how a segmentation decides what to keep
SEGMENTATION_VOXELS, SEGMENTATION_AMINOACIDS, SEGMENTATION_DALTON, \
    SEGMENTATION_OTSU = range(4)
#: the pixel size two maps must agree to within to be comparable
PIXEL_TOLERANCE = 1e-3


class HermesProtCreateMask3D(EMProtocol):
    """ Create a 3D mask from a volume or from a geometrical shape. """
    _label = 'hermes - create 3d mask'
    _lastUpdateVersion = VERSION_3_0

    _possibleOutputs = {OUTPUT_MASK: VolumeMask}

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label='Mask generation')

        form.addParam('source', EnumParam, default=SOURCE_VOLUME,
                      choices=['Volume', 'Geometry'], label='Mask source',
                      expertLevel=LEVEL_ADVANCED,
                      help='From the density of a map, or from a shape drawn in '
                           'a box of the size you ask for.')

        isVolume = 'source==%d' % SOURCE_VOLUME
        form.addParam('inputVolume', PointerParam, pointerClass='Volume',
                      label='Input volume', condition=isVolume,
                      help='The map the mask is made from.')
        form.addParam('volumeOperation', EnumParam, default=OPERATION_THRESHOLD,
                      choices=['Threshold', 'Segment', 'Only postprocess'],
                      label='Operation', condition=isVolume,
                      help='Threshold: everything above a grey level.\n'
                           'Segment: the voxels that add up to a given mass, or '
                           "Otsu's threshold between the two populations of the "
                           'map.\n'
                           'Only postprocess: the map is taken as it is, as the '
                           'mask that has already been made, and what follows '
                           'here is applied to it.')
        form.addParam('threshold', FloatParam, default=0.0,
                      condition='volumeOperation==%d and %s'
                                % (OPERATION_THRESHOLD, isVolume),
                      label='Threshold',
                      help='Grey level from which the mask is one. Display the '
                           'map and find the lowest level that leaves no noise '
                           'peaks outside the particle: that is the number.')
        isSegment = 'volumeOperation==%d and %s' % (OPERATION_SEGMENT, isVolume)
        form.addParam('segmentationType', EnumParam, default=SEGMENTATION_DALTON,
                      choices=['Number of voxels', 'Number of aminoacids',
                               'Dalton mass', "Otsu's automatic"],
                      label='Segmentation type', condition=isSegment,
                      help='How much of the map the mask is asked to hold. Otsu '
                           'asks for none: it puts the threshold between the two '
                           'populations the histogram of the map already has.')
        form.addParam('nvoxels', IntParam, default=0,
                      condition='%s and segmentationType==%d'
                                % (isSegment, SEGMENTATION_VOXELS),
                      label='Number of voxels')
        form.addParam('naminoacids', IntParam, default=0,
                      condition='%s and segmentationType==%d'
                                % (isSegment, SEGMENTATION_AMINOACIDS),
                      label='Number of aminoacids',
                      help='At 110 Da each.')
        form.addParam('dalton', FloatParam, default=0.0,
                      condition='%s and segmentationType==%d'
                                % (isSegment, SEGMENTATION_DALTON),
                      label='Mass (Da)')
        form.addParam('lowPass', FloatParam, default=-1.0,
                      condition=isVolume, label='Lowpass filter by (A)',
                      expertLevel=LEVEL_ADVANCED,
                      help='Filter the map to this resolution before anything is '
                           'decided on it; -1 leaves it alone. A mask is a low '
                           'resolution object, and the threshold that separates '
                           'particle from ice is easier to see once the noise of '
                           'the map has been filtered out: 15-20 A is what is '
                           'usually asked for a solvent mask.')
        form.addParam('doCompare', BooleanParam, default=False,
                      condition=isVolume, label='Compare with another volume?',
                      expertLevel=LEVEL_ADVANCED,
                      help='Take the same decision on a second map and combine '
                           'the two. AND_NOT of a map and of a related one is the '
                           'part of the particle that the second one does not '
                           'have, which is how a subparticle is masked out.')
        form.addParam('inputVolume2', PointerParam, pointerClass='Volume',
                      condition='doCompare and %s' % isVolume,
                      label='Input volume (second)',
                      expertLevel=LEVEL_ADVANCED,
                      help='Same box and same sampling rate as the first one.')
        form.addParam('combineOperation', EnumParam, default=0,
                      choices=maskops.COMBINE_NAMES, label='Operation',
                      condition='doCompare and %s' % isVolume,
                      expertLevel=LEVEL_ADVANCED,
                      help='AND: where both maps have particle. OR: where either '
                           'does. AND_NOT: where the first has it and the second '
                           'does not. OR_NOT: where the first has it or the '
                           'second does not.')

        isGeometry = 'source==%d' % SOURCE_GEOMETRY
        form.addParam('samplingRate', FloatParam, default=1.0,
                      condition=isGeometry, label='Sampling Rate (A/px)',
                      help='Only for a mask made of a shape, which has no map to '
                           'be asked: it is written in the header of the mask and '
                           'goes with it.')
        form.addParam('size', IntParam, default=128, condition=isGeometry,
                      label='Mask size (px)',
                      help='The mask is size x size x size voxels.')
        form.addParam('geo', EnumParam, default=maskops.SPHERE,
                      choices=maskops.SHAPE_NAMES, label='Mask type',
                      condition=isGeometry)
        hasRadius = '(geo==%d or geo==%d) and %s' % (maskops.SPHERE,
                                                     maskops.CYLINDER, isGeometry)
        form.addParam('radius', IntParam, default=-1, condition=hasRadius,
                      label='Radius (px)',
                      help='Half the mask when -1.')
        form.addParam('shiftCenter', BooleanParam, default=False,
                      condition=isGeometry, label='Shift center of the mask?')
        line = form.addLine('Shift Center (px):',
                            condition='shiftCenter and %s' % isGeometry,
                            help='Where the centre of the shape goes, in voxels.')
        line.addParam('centerX', IntParam, default=0, label='X')
        line.addParam('centerY', IntParam, default=0, label='Y')
        line.addParam('centerZ', IntParam, default=0, label='Z')
        form.addParam('boxSize', IntParam, default=-1,
                      condition='geo==%d and %s' % (maskops.BOX, isGeometry),
                      label='Box size',
                      help='Edge of the box in voxels, half the mask when -1.')
        hasCrownRadius = '(geo==%d or geo==%d or geo==%d) and %s' % (
            maskops.CROWN, maskops.RAISED_COSINE, maskops.RAISED_CROWN, isGeometry)
        form.addParam('innerRadius', IntParam, default=0, condition=hasCrownRadius,
                      label='Inner radius (px)')
        form.addParam('outerRadius', IntParam, default=-1, condition=hasCrownRadius,
                      label='Outer radius (px)',
                      help='Half the mask when -1.')
        form.addParam('height', IntParam, default=-1,
                      condition='geo==%d and %s' % (maskops.CYLINDER, isGeometry),
                      label='Height (px)',
                      help='Of the cylinder, in voxels; the mask when -1.')
        form.addParam('sigma', FloatParam, default=-1,
                      condition='geo==%d and %s' % (maskops.GAUSSIAN, isGeometry),
                      label='Sigma (px)',
                      help='Of the gaussian, in voxels; the mask over six when -1.')
        form.addParam('borderDecay', IntParam, default=0,
                      condition='geo==%d and %s' % (maskops.RAISED_CROWN, isGeometry),
                      label='Border decay (px)',
                      help='How the two borders of the crown fall off, in voxels.')

        # ------------------------------ postprocessing ----------------------
        # The order below is the order the operations are applied in, and it is
        # not arbitrary: see postProcessMask in hermes/lib/maskops.py.
        form.addSection(label='Postprocessing')

        form.addParam('doSmall', BooleanParam, default=False,
                      label='Remove small objects',
                      help='The islands a threshold leaves behind. The mask has '
                           'to be binary for a piece of it to be counted.')
        form.addParam('smallSize', IntParam, default=50, condition='doSmall',
                      label='Minimum size',
                      help='Connected components smaller than this many voxels '
                           'are removed.')
        form.addParam('doBig', BooleanParam, default=False,
                      label='Keep largest component',
                      help='Everything but the biggest piece of the mask goes '
                           'away.')
        form.addParam('doSymmetrize', BooleanParam, default=False,
                      label='Symmetrize mask',
                      help='Average it over a point group, so that what one arm '
                           'of a symmetric particle holds is what all of them '
                           'hold. A mask that was binary is made binary again '
                           'afterwards.')
        form.addParam('symmetry', StringParam, default='c1',
                      condition='doSymmetrize', label='Symmetry group',
                      help='c1 for none; Cn, Ci, Cs, Cnh, Cnv, Sn, Dn, Dnh, Dnv, '
                           'T, Td, Th, O, Oh, I, I1-I4 and their h variants, as '
                           'xmipp names them, or a file of generators in its '
                           'format. See '
                           'https://i2pc.github.io/docs/Utils/Conventions/index.html#symmetry')
        form.addParam('doMorphological', BooleanParam, default=False,
                      label='Apply morphological operation',
                      help='Dilation grows the white region, erosion shrinks it, '
                           'closing removes the black spots, opening the white '
                           'ones.')
        form.addParam('morphologicalOperation', EnumParam,
                      default=maskops.DILATION,
                      choices=maskops.MORPHOLOGY_NAMES, label='Operation',
                      condition='doMorphological')
        form.addParam('elementSize', IntParam, default=1,
                      condition='doMorphological',
                      label='Structural element size',
                      help='Radius in voxels of the ball it is done with.')
        form.addParam('extend', IntParam, default=0,
                      label='Extend binary mask by (px)',
                      help='Grow the mask this many voxels out in every '
                           'direction, before it is softened: what is asked for '
                           'here is how much room the particle is given.')
        form.addParam('edge', IntParam, default=0, label='Add a soft edge (px)',
                      help='Let the border of the mask go down to zero through a '
                           'raised cosine of this many voxels. A mask whose edge '
                           'is a step puts a slowly decaying ring in every '
                           'Fourier transform it multiplies.')
        form.addParam('doSmooth', BooleanParam, default=False,
                      label='Smooth borders',
                      help='Convolve the mask with a gaussian, which softens it '
                           'inward as well as outward.')
        form.addParam('sigmaConvolution', FloatParam, default=2.0,
                      condition='doSmooth', label='Gaussian sigma (px)')
        form.addParam('doInvert', BooleanParam, default=False,
                      label='Invert the mask',
                      help='The space around what it was, which is what a solvent '
                           'mask is. Done last, so that it inverts the mask that '
                           'would otherwise have been written.')

        form.addParallelSection(threads=1, mpi=1)

    # -------------------------- INSERT steps functions ----------------------
    def _insertAllSteps(self):
        self.maskFile = self._getPath('mask.mrc')
        self._insertFunctionStep(self.createMaskStep)
        self._insertFunctionStep(self.createOutputStep)

    # -------------------------- STEPS functions -----------------------------
    def createMaskStep(self):
        """ Ask the program for the mask, once. """
        program, script = Plugin.getProgram(CREATE_MASK_SCRIPT)
        args = '"%s" --output "%s" --sampling-rate %g' % (script, self.maskFile,
                                                          self._getSamplingRate())

        if self.source == SOURCE_VOLUME:
            args += ' --volume "%s" --operation %s' % (
                os.path.abspath(self._getVolumeFile(self.inputVolume.get())),
                ['threshold', 'segment', 'postprocess'][self.volumeOperation.get()])

            if self.volumeOperation == OPERATION_THRESHOLD:
                args += ' --threshold %g' % self.threshold.get()
            elif self.volumeOperation == OPERATION_SEGMENT:
                args += ' --segment-by %s' % ['voxels', 'aminoacids', 'dalton',
                                              'otsu'][self.segmentationType.get()]

                if self.segmentationType == SEGMENTATION_VOXELS:
                    args += ' --voxels %d' % self.nvoxels.get()
                elif self.segmentationType == SEGMENTATION_AMINOACIDS:
                    args += ' --aminoacids %d' % self.naminoacids.get()
                elif self.segmentationType == SEGMENTATION_DALTON:
                    args += ' --dalton %g' % self.dalton.get()

            if self.lowPass.get() > 0:
                args += ' --lowpass %g' % self.lowPass.get()

            if self.doCompare:
                args += ' --second-volume "%s" --combine %s' % (
                    os.path.abspath(self._getVolumeFile(self.inputVolume2.get())),
                    maskops.COMBINE_NAMES[self.combineOperation.get()].lower())
        else:
            args += ' --size %d --shape %s' % (self.size.get(),
                                               maskops.SHAPE_NAMES[self.geo.get()].lower().replace(' ', '_'))

            for name, value in self._geometryArguments():
                args += ' --%s %g' % (name, value)

            if self.shiftCenter:
                args += ' --center %d %d %d' % (self.centerX.get(),
                                                self.centerY.get(),
                                                self.centerZ.get())

        args += ' %s' % self._postProcessingArguments()

        self.info('Creating the mask.')

        return self.runJob(program, args, env=Plugin.getEnviron())

    def createOutputStep(self):
        mask = VolumeMask()
        mask.setFileName(self.maskFile)
        mask.setSamplingRate(self._getSamplingRate())

        self._defineOutputs(**{OUTPUT_MASK: mask})

        if self.source == SOURCE_VOLUME:
            # the mask is of that map: it inherits from it, in the sense that a
            # change of the map makes the mask stale
            self._defineSourceRelation(self.inputVolume, self.outputMask)

    # -------------------------- INFO functions ------------------------------
    def _summary(self):
        messages = []

        if self.source == SOURCE_VOLUME:
            what = self.getObjectTag('inputVolume')

            if self.volumeOperation == OPERATION_THRESHOLD:
                messages.append('Mask of %s, from the voxels above %g.'
                                % (what, self.threshold.get()))
            elif self.volumeOperation == OPERATION_SEGMENT:
                messages.append('Mask of %s, segmented by %s.'
                                % (what, ['the number of voxels', 'the number of '
                                          'aminoacids', 'the mass in daltons',
                                          "Otsu's threshold"][self.segmentationType.get()]))
            else:
                messages.append('%s taken as the mask, and post-processed.' % what)

            if self.lowPass.get() > 0:
                messages.append('The map was low-pass filtered to %g A first.'
                                % self.lowPass.get())

            if self.doCompare:
                messages.append('Combined with %s (%s).'
                                % (self.getObjectTag('inputVolume2'),
                                   maskops.COMBINE_NAMES[self.combineOperation.get()]))
        else:
            messages.append('Mask of a %s of %d voxels.'
                            % (maskops.SHAPE_NAMES[self.geo.get()].lower(), self.size.get()))

        done = []

        if self.doSmall:
            done.append('pieces smaller than %d voxels removed' % self.smallSize.get())
        if self.doBig:
            done.append('only the largest piece kept')
        if self.doSymmetrize:
            done.append('symmetrized over %s' % self.symmetry.get())
        if self.doMorphological:
            done.append('%s of %d voxels'
                        % (maskops.MORPHOLOGY_NAMES[self.morphologicalOperation.get()],
                           self.elementSize.get()))
        if self.extend.get() > 0:
            done.append('extended by %d voxels' % self.extend.get())
        if self.edge.get() > 0:
            done.append('soft edged over %d voxels' % self.edge.get())
        if self.doSmooth:
            done.append('smoothed with sigma %g' % self.sigmaConvolution.get())
        if self.doInvert:
            done.append('inverted')

        if done:
            messages.append('Post-processing: %s.' % ', '.join(done))

        if self.hasAttribute('outputMask'):
            messages.append('We refer to the output mask as %s.'
                            % self.outputMask.getNameId())

        return messages

    def _validate(self):
        errors = []

        if self.source == SOURCE_VOLUME:
            volume = self.inputVolume.get()

            if volume is None:
                errors.append('An input volume is needed to make a mask from.')
                return errors

            if self.volumeOperation == OPERATION_SEGMENT:
                if self.segmentationType == SEGMENTATION_VOXELS and self.nvoxels.get() <= 0:
                    errors.append('The number of voxels to keep must be positive.')
                if self.segmentationType == SEGMENTATION_AMINOACIDS and self.naminoacids.get() <= 0:
                    errors.append('The number of aminoacids must be positive.')
                if self.segmentationType == SEGMENTATION_DALTON and self.dalton.get() <= 0:
                    errors.append('The mass in daltons must be positive.')

            if self.doCompare:
                other = self.inputVolume2.get()

                if other is None:
                    errors.append('The second volume of the comparison is missing.')
                else:
                    # two maps of different pixel size are two different objects:
                    # combining them voxel by voxel would be comparing a voxel of
                    # one map with a different piece of space of the other
                    first, second = self._getSamplingRate(), other.getSamplingRate()

                    if not math.isclose(first, second, abs_tol=PIXEL_TOLERANCE):
                        errors.append('Both volumes need the same sampling rate '
                                      '(%g and %g).' % (first, second))
        else:
            if self.size.get() < 2:
                errors.append('A mask of %d voxels a side is not a mask.'
                              % self.size.get())

            if self.geo in (maskops.CROWN, maskops.RAISED_COSINE, maskops.RAISED_CROWN):
                outer = self.outerRadius.get()
                if outer != -1 and outer <= self.innerRadius.get():
                    errors.append('The outer radius (%d) has to be bigger than '
                                  'the inner one (%d).'
                                  % (outer, self.innerRadius.get()))

            if self.geo == maskops.RAISED_COSINE and self.innerRadius.get() < 0:
                errors.append('The inner radius of a raised cosine cannot be '
                              'negative.')

        if self.doSymmetrize and not symmetries.isSymmetryGroup(self.symmetry.get()):
            errors.append('"%s" is not a symmetry group this protocol knows: use '
                          'c1 for none, one of the names xmipp uses, or a file of '
                          'generators.' % self.symmetry.get())

        return errors

    # -------------------------- helpers -------------------------------------
    def _getVolumeFile(self, volume):
        """ The file of a volume, absolute: the program is another process.

        A volume that lives inside a stack is not passed on: which of the images
        of an mrcs is a volume and which is a slice cannot be told from the file,
        and a mask made of the wrong one of them is worse than a run that did not
        start. The message says what to do instead, which is to have the volume
        as a file of its own.
        """
        fileName = volume.getFileName()
        index = volume.getIndex() or 0

        if fileName.endswith('.mrcs') or index > 1:
            raise ValueError('%s is an image inside a stack; hermes reads the '
                             'whole file, so import or convert the volume into '
                             'a single .mrc file first.' % fileName)

        return os.path.abspath(fileName)

    def _getSamplingRate(self):
        """ The sampling rate of the mask: the map's when there is a map. """
        if self.source == SOURCE_VOLUME:
            return self.inputVolume.get().getSamplingRate()

        return self.samplingRate.get()

    def _geometryArguments(self):
        """ The shape parameters the program is told about, by their option name. """
        arguments = {
            '--radius': self.radius.get(),
            '--box-size': self.boxSize.get(),
            '--inner-radius': self.innerRadius.get(),
            '--outer-radius': self.outerRadius.get(),
            '--height': self.height.get(),
            '--sigma': self.sigma.get(),
            '--border-decay': self.borderDecay.get(),
        }

        return [(name[2:], value) for name, value in arguments.items()]

    def _postProcessingArguments(self):
        """ The post-processing, in the order it is applied in. """
        args = ''

        if self.doSmall:
            args += ' --remove-small %d' % self.smallSize.get()
        if self.doBig:
            args += ' --keep-largest'
        if self.doSymmetrize:
            args += ' --symmetry %s' % self.symmetry.get()
        if self.doMorphological:
            args += ' --morphology %s --element-size %d' % (
                maskops.MORPHOLOGY_NAMES[self.morphologicalOperation.get()],
                self.elementSize.get())
        if self.extend.get() > 0:
            args += ' --extend %d' % self.extend.get()
        if self.edge.get() > 0:
            args += ' --edge %d' % self.edge.get()
        if self.doSmooth:
            args += ' --smooth %g' % self.sigmaConvolution.get()
        if self.doInvert:
            args += ' --invert'

        return args
