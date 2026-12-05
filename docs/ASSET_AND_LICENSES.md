# Desktop assets and third-party notices

## Windows desktop interface

The primary desktop UI in `brain/desktop.py` is implemented with Python's standard
`tkinter` module and the Tcl/Tk toolkit supplied by the user's Python
installation. The project does not add a commercial UI framework or a paid
runtime dependency for this interface.

The logo mark and abstract network illustration are drawn from primitive
geometric shapes at runtime. No third-party image, icon pack, illustration,
voice recording, soundtrack, animation, or font file is bundled by this UI.
The interface requests the common Windows system font Segoe UI; it does not
redistribute that font.

The UI does not use or reproduce film screenshots, Iron Man armour, Marvel
character artwork, dialogue, voice samples, or soundtrack material. The
project's visual identity is a simple original geometric design.

## Python and Tcl/Tk

Python is distributed under the Python Software Foundation License. Tkinter
is Python's standard interface to Tcl/Tk; the underlying Tcl/Tk components
carry their own Tcl/Tk license terms. When packaging a standalone installer,
retain the license and notice files that accompany the exact Python and
Tcl/Tk runtime being redistributed. Do not remove upstream notices.

Official references:

- Python license: https://docs.python.org/3/license.html
- Tkinter documentation: https://docs.python.org/3/library/tkinter.html
- Tcl/Tk: https://www.tcl.tk/software/tcltk/license.html

## Model and data dependencies

The desktop UI itself introduces no new Python package dependency. The model
runtime and optional import/training paths use the packages declared in
`pyproject.toml`. Before redistributing a packaged build, generate a
third-party license inventory from the exact resolved environment, preserve
all required license texts and notices, and review the model/data licenses
separately from source-code licenses.

The pinned Qwen2.5-0.5B-Instruct importer records the upstream model ID,
revision, hashes, and Apache-2.0 provenance in the checkpoint metadata. The
project does not commit or redistribute those upstream model weights.
Wikimedia and OpenAssistant source records have separate attribution and
license requirements; the existence of an importer does not grant blanket
permission to redistribute imported datasets or trained artifacts.

## Name and trademark caution

A permissive software or asset license does not grant trademark rights in a
product name. The name "JARVIS" has associations beyond this repository. This
file does not claim that the name is cleared for public or commercial use.
Before publishing or selling the application, search for identical and
similar marks in the intended territories and relevant software/service
classes, and obtain qualified legal review when necessary. A clean original
interface does not by itself resolve a naming conflict.

For an EU availability search, EUIPO points users to the free TMview search
covering participating national, EU, and international trademark offices:
https://www.euipo.europa.eu/en/trade-marks/before-applying/availability

This document is a project-maintenance notice, not legal advice or a warranty
against claims. Maintain an updated dependency and asset inventory for every
release.
