# QuickTime VR viewer

Makes old **QuickTime VR object movies** viewable again in any browser, phones included, and optionally sharpens their small frames with an AI upscaler.

A QuickTime VR object movie (1990s–2000s) is a turntable recording: an object photographed every few degrees, which you could turn on screen with the mouse. Browsers stopped playing them long ago. This project extracts the views from the original `.mov` files and rebuilds them as a static website. You can drag to turn, pinch or scroll to zoom, and switch between the AI-enhanced and the original frames.

It was made for the 31 object movies of the [Global Egyptian Museum](https://globalegyptianmuseum.org/) (around 1999), but `extract.py` works on any QuickTime VR object movie.

## Rights

The **code** in this repository is under the MIT licence (see `LICENSE`).

The **images** in `docs/objects/` are not. They are frames from the original movies, and their copyright belongs to the collection that owns each object; the Global Egyptian Museum's own rules state the same. They are shown non-commercially, credited and linked to each object's record, only so that the objects can be seen again. If you represent one of the collections and want an object removed or shown differently, please open an issue or get in touch, and it will be done promptly.

## How it works

```
gem.py         downloads the museum's movies and runs the two steps below for each (resumable)
extract.py     movie -> frames: reads the QTVR header (views per turn, camera heights) and
               extracts every view in order, also from movies that store some views only once
upscale.py     frames -> 4x larger frames with Real-ESRGAN (realesr-general-x4v3, BSD-3);
               runs on the Mac's GPU, about a minute per object
build_site.py  work/ -> docs/: one page per object plus an overview, for GitHub Pages
site/          the viewer (viewer.js, viewer.css), page templates, texts and settings
experimental/  earlier 3D attempts (Gaussian splats, carved meshes), not used by the site
```

Data flow:

```
work/movies/*.mov  ->  work/<name>/images/*.png  ->  work/<name>/images_x4/*.png  ->  docs/objects/<name>/
```

`work/` holds the downloads and intermediate frames. It is not committed: anyone can rebuild it with `gem.py`.

## Setup (macOS)

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Use

```
python gem.py                  # everything: download, extract, upscale, build docs/
python gem.py --no-upscale     # quick run with the original frames only
python gem.py --only 4966      # one object (id from globalegyptianmuseum.org)
python build_site.py           # rebuild docs/ only, e.g. after editing the texts
```

For any other QuickTime VR object movie:

```
python extract.py some_object.mov --title "Some object" --subtitle "Collection, inv. 123"
python upscale.py work/some_object
python build_site.py
```

To look at the site locally, open `docs/index.html`, or run `python -m http.server -d docs 8000` and go to http://localhost:8000.

## Changing the texts and settings

- `site/texts/intro.md`, `notice.md` and `footer.md` hold the texts of the overview page. They take plain paragraphs, `**bold**` and `[links](https://…)`.
- `site/site.json` holds the settings:
  - `title`: the site title.
  - `contact`: an email address or a URL for removal requests. When it is empty, the page links to the repository's issues.
  - `repository`: the GitHub URL.
  - `noindex`: when `true`, search engines are asked not to list the site.
  - The image sizes and JPEG quality.

Run `python build_site.py` after a change. Don't edit `docs/` by hand: it is rebuilt each time.

## Viewer

- **Turning:** drag or swipe; it keeps turning briefly after you let go, then settles on a real photograph. Only real frames are shown, never blended in-between views.
- **Zoom:** pinch, scroll, or double-tap, up to 4×. With a mouse, shift-drag moves the picture.
- **Keys:**
  - ← → turn one step
  - space: spin
  - E: AI-enhanced or original frames
  - I: object information
  - F: full screen
  - 0: reset zoom
- **Loading:** the frames load as separate images, nearest views first, so the object can be turned while the rest arrives.
