# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import glob
import os
import shutil
import sys
sys.path.insert(0, os.path.abspath('..'))

# The notebooks live in examples/ at the top of the repository, outside this source directory. The toctrees name them
# ../examples/<name>, which Sphinx reads as examples/<name> here, so copy them into doc/examples (ignored by git).
_here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(_here, 'examples'), exist_ok=True)
for _notebook in glob.glob(os.path.join(_here, '..', 'examples', '*.ipynb')):
    shutil.copy2(_notebook, os.path.join(_here, 'examples'))


# -- Project information -----------------------------------------------------

project = 'hypertiling'
copyright = '2022-2026, The HYPERTILING project'
author = 'Manuel Schrauth, Yanick Thurn, Florian Goth, Dietmar Herdt, Jefferson S. E. Portela, Felix Dusel'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['nbsphinx', 'sphinx.ext.autodoc', 'sphinx.ext.napoleon', 'nbsphinx', 'sphinx.ext.mathjax', 'sphinx_mdinclude', 'IPython.sphinxext.ipython_console_highlighting']
nbsphinx_execute = 'always'
nbsphinx_allow_errors = True
source_suffix = ['.rst', '.md']
# note: do not add .ipynb when nbspinx is enabled, otherwise you get the "missing title" error

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'html', '_build', '**.ipynb_checkpoints']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'
html_css_files = ['custom.css']
html_logo = "./_static/logo73.png"



# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']


# configure napoleon extension; makes Sphinx understand NumPy or Google style docstrings!
napoleon_google_docstring = False
napoleon_numpy_docstring = True

def _skip_namedtuple_fields(app, what, name, obj, skip, options):
    """Skip the fields of a NamedTuple ("Alias for field number k"): its docstring describes them as Attributes."""
    if (getattr(obj, '__doc__', None) or '').startswith('Alias for field number'):
        return True
    return None


def setup(app):
    app.add_css_file('css/custom.css')
    app.connect('autodoc-skip-member', _skip_namedtuple_fields)
