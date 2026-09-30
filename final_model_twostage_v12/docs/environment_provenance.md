# Environment Provenance

The package retains its original Python 3.12.3 environment definition and
pinned dependency files. The OneDrive V12 source export contains no lock file
or complete environment record, so these pins must not be described as a
verified record of the V12 training environment.

The previous package documented a mixed HPC environment with NumPy 2.4.6
and SciPy 1.11.4, and used NumPy 1.26.4 in its clean dependency pins. That
history does not establish the environment used by the supplied V12 run.

The V12 training configuration uses seed 42. The training sampler follows
the supplied V12 implementation. The reported model training and evaluation
were completed on the author's external machine.
