========
elliptical
========

Purpose
--------
A python package for computing ellipses on images (2d arrays), with specific measurements for barred galaxies already built in.

Install
--------
Obtain the package from github. Install by running ``pip install .`` in the elliptical directory once unpacked.

Notes
--------
For a two-dimensional NumPy image, ellipse mapping can infer both the pixel
coordinates and contour levels::

    from elliptical.trace import map_ellipses_image

    ellipses = map_ellipses_image(image)

For examples of the core API, take a look at ``test/test_basics.py``.

License
--------
This project is Copyright (c) Michael Petersen and licensed under the terms of the two-clause BSD license. See the ``licenses`` folder for more information.
