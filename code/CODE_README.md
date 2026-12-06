# Code

`pvtwin_paper_colab.py` is the complete pipeline in a single file. It writes the
core library and the experiment, figure, and table scripts, runs them in order,
and collects every figure and table.

## Run it (Google Colab)

1. Upload `pvtwin_paper_colab.py` (and the cached intermediate-results archive)
   in the Colab file panel.
2. In a cell, run `%run pvtwin_paper_colab.py` to rebuild all figures and tables
   from the cached results (a few minutes).
3. To rerun every experiment from the raw data instead (several hours), upload
   the datasets archive and run `%run pvtwin_paper_colab.py full`.

The outputs (figures and tables) are written to an archive in the file panel.
Dependencies are in `requirements.txt`; the pipeline also installs what it needs.
