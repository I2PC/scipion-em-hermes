""" Unsupervised, GPU particle picking: the numerical core.

Pure numpy/jax, no Scipion imports (this package is used both by the research
harness and by hermes/bin/hermes_particle_picking.py, which runs in an
environment without the framework). See research/docs/mathematical_description.md
for the method and research/docs/PROJECT_STATE.md for the running state.
"""
