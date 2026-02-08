import os
import sys

# Ensure Sphinx can find the source code
sys.path.insert(0, os.path.abspath('../../src'))

project = 'Mock AWS Neuron SDK'
copyright = '2026, Marc Bell'
author = 'Marc Bell'
release = '2.14.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.doctest',
    'sphinx_rtd_theme',
    'sphinx_copybutton',
    'sphinx_gallery.gen_gallery',
    'nbsphinx',
]

sphinx_gallery_conf = {
    'examples_dirs': '../../examples',
    'gallery_dirs': 'auto_examples',
}

html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'logo_only': False,
    'display_version': True,
    'style_nav_header_background': '#232f3e', # AWS Dark Blue
}
