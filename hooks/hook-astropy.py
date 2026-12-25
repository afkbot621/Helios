"""Safe PyInstaller hook for astropy that skips optional visualization/pytest submodules."""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

datas = collect_data_files("astropy") + copy_metadata("astropy") + copy_metadata("numpy")
for path, target in collect_data_files("astropy", include_py_files=True):
    if path.endswith(("_parsetab.py", "_lextab.py")):
        datas.append((path, target))

hiddenimports = (
    collect_submodules(
        "astropy",
        filter=lambda name: not name.startswith(("astropy.visualization", "astropy.tests")),
        on_error="ignore",
    )
    + ["astropy.tests", "astropy.tests.runner", "numpy.lib.recfunctions"]
)

excludedimports = [
    "astropy.visualization",
    "pytest",
    "matplotlib",
]
