# Qt

The AI-BMT runtime uses the Qt framework, version 6.7.3, under the GNU Lesser General Public
License version 3 (LGPL-3.0). Copyright (C) The Qt Company Ltd. and other contributors.

- License texts: [LGPL-3.0.txt](LGPL-3.0.txt) and [GPL-3.0.txt](GPL-3.0.txt) (the LGPL-3.0 is a set of
  additional permissions on top of the GPL-3.0).
- The Qt libraries are unmodified and dynamically linked. They are shipped as separate shared
  libraries in `lib/` (`libQt6*.so*`) and plugins in `plugins/`, so you can replace them with your
  own build of Qt 6.7.3 (or a binary-compatible version).
- Qt source code: https://download.qt.io/archive/qt/6.7/6.7.3/
- Qt licensing overview: https://doc.qt.io/qt-6/licensing.html
