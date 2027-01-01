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
""" The references of the plugin, in bibtex.

 pyworkflow reads the bibtex of a plugin from the docstring of this module
 (hermes/bibtex.py, at the package root - not hermes/lib). A protocol cites one
 of these by putting its key between brackets in the text returned by _methods,
 and Scipion turns it into a link when it renders the Methods section.

@article{hermes2026,
  title = "hermes: lightweight quality control protocols for Scipion",
  journal = "...",
  volume = "...",
  number = "...",
  pages = "...",
  year = "2026",
  author = "you and your team",
  keywords = "Single particle analysis, cryo-EM, quality control",
}

@article{zheng2017motioncor2,
  title={MotionCor2: anisotropic correction of beam-induced motion for improved cryo-electron microscopy},
  author={Zheng, Shawn Q and Palovcak, Eugene and Armache, Jean-Paul and Verba, Kliment A and Cheng, Yifan and Agard, David A},
  journal={Nature methods},
  volume={14},
  number={4},
  pages={331--332},
  year={2017},
  doi={https://dx.doi.org/10.1038/nmeth.4193}
}

@article{smith2026pasr,
  title={Post-acquisition super resolution for cryo-electron microscopy},
  author={Burton-Smith, Raymond N and Murata, Kazuyoshi},
  journal={IUCrJ},
  volume={13},
  number={5},
  pages={589--605},
  year={2026},
  doi={https://dx.doi.org/10.1107/S2052252526005348}
}

"""
