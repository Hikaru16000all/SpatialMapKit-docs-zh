project = 'SpatialMapKit'
author = 'SpatialMapKit contributors'
copyright = '2026, SpatialMapKit contributors'
language = 'zh_CN'
extensions = ['myst_parser', 'sphinx_design', 'sphinx_copybutton']
html_theme = 'furo'
html_title = project
html_static_path = ['_static']
html_css_files = ['atlas.css']
html_copy_source = False
html_show_sourcelink = False
html_theme_options = {
    'navigation_with_keys': True,
    'light_css_variables': {'color-brand-primary': '#095e60', 'color-brand-content': '#006c6e'},
    'dark_css_variables': {'color-brand-primary': '#76e1ce', 'color-brand-content': '#76e1ce'},
}
myst_enable_extensions = ['colon_fence']
