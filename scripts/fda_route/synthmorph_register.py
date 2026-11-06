"""Unmodified `bifrost register`, except that the weights come from a path given here.

    ~/.venvs/bifrost/bin/python synthmorph_register.py <weights.h5> <bifrost register arguments>

register.py hardcodes <package>/weights/synthmorph_weights.h5 and downloads there if missing (register.py:31,83-85).
Setting its module-level MODEL_WEIGHTS_PATH avoids any write into the bifrost source tree; bytecode writing is off too.
"""
import sys

sys.dont_write_bytecode = True
weights = sys.argv[1]

import bifrost.cli.register as R  # noqa: E402

R.MODEL_WEIGHTS_PATH = weights

from bifrost.cli.bifrost import main  # noqa: E402

sys.argv = ["bifrost", "register"] + sys.argv[2:]
main()
