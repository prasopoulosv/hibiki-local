IMAGE POPULATOR

Purpose
-------
Populate ./images/ from the archive references stored in ./images.json without
installing Python packages into the surrounding project.

The launcher uses uv in an isolated, no-project environment so the surrounding
project's virtual environment, pyproject.toml, lockfiles, and installed
dependencies are not modified.

Required Files
--------------
Place these files together in the same directory:

    images.json
    download_images.py

Then add the launcher for your operating system:

macOS:
    populate_images.sh

Linux:
    populate_images_linux.sh

Windows 11:
    populate_images_windows.ps1
    populate_images_windows.bat   (optional double-click launcher)

JSON Filename
-------------
The JSON file must be named exactly:

    images.json

If your downloaded/copied file is named something like:

    images (1).json

rename it to:

    images.json


What Gets Created
-----------------
Downloaded images:

    ./images/

Any failed downloads are logged to:

    ./image_download_failures.json

Re-running is safe. Existing non-empty image files are skipped.


Dependencies
------------
The downloader needs:

    requests
    beautifulsoup4

You do NOT need to install them into the project.

Each launcher runs the downloader with uv using:

    uv run --isolated --no-project --with requests --with beautifulsoup4 ...

This keeps the temporary downloader dependencies separate from the larger
project environment.


macOS
-----
Run:

    ./populate_images.sh

If executable permission was lost while moving or extracting the file:

    chmod +x populate_images.sh

Then run it again:

    ./populate_images.sh


Linux
-----
Run:

    ./populate_images_linux.sh

If needed, make it executable once:

    chmod +x populate_images_linux.sh

Then:

    ./populate_images_linux.sh


Windows 11 - PowerShell
-----------------------
Run from PowerShell:

    .\populate_images_windows.ps1

If Windows blocks local PowerShell scripts, run:

    powershell -ExecutionPolicy Bypass -File .\populate_images_windows.ps1

This changes execution policy only for that invocation.


Windows 11 - Double Click
-------------------------
For a one-click Windows launcher, keep these two files together:

    populate_images_windows.bat
    populate_images_windows.ps1

Then double-click:

    populate_images_windows.bat

The .bat file launches the PowerShell script with a per-run execution-policy
bypass and pauses at the end so the result remains visible.


uv Requirement
--------------
uv must already be installed and available on PATH.

If uv is missing, the launcher exits without installing anything and without
modifying the project environment.


Current Archive Behavior
------------------------
The Densho records are supported and download correctly through their archive
download links.

Some archives may reject scripted access with HTTP 403 Forbidden responses.
Those failures are recorded in image_download_failures.json rather than
modifying the project or corrupting existing image files.


Directory Example
-----------------
A complete cross-platform directory can look like:

    images.json
    download_images.py
    populate_images.sh
    populate_images_linux.sh
    populate_images_windows.ps1
    populate_images_windows.bat
    README.txt

After a successful run:

    images/
        image2.jpg
        image3.jpg
        ...


Safety Notes
------------
- The project virtual environment is not activated.
- The project dependency files are not modified.
- Temporary dependencies are provided only to the isolated uv run.
- Downloads are written only under ./images/.
- Existing non-empty images are skipped.
- Partial downloads use temporary .part files and are not left behind as
  completed images.
