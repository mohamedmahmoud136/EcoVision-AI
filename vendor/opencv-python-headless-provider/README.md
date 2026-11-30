# OpenCV headless dependency provider

Ultralytics declares a dependency on the distribution named `opencv-python`.
For this server-only application, the OpenCV project recommends the headless
distribution instead. This metadata-only local package provides the
`opencv-python` distribution requirement while depending on
`opencv-python-headless`, so pip installs one `cv2` implementation rather than
both GUI and headless wheels.

It contains no Python modules and does not replace or modify OpenCV at runtime.
