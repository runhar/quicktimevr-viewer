# Publishing on GitHub Pages

The site is the `docs/` folder. GitHub Pages serves it as is: there is no server code.

## Once: GitHub and git

1. Make an account on https://github.com if you don't have one.
2. Install the GitHub command-line tool and log in. It handles the password part of `git push` for you:
   ```
   brew install gh
   gh auth login          # GitHub.com → HTTPS → log in with a web browser
   ```
3. Tell git who you are. GitHub's "noreply" address keeps your own email out of the public history; find it under Settings → Emails on github.com:
   ```
   git config --global user.name "Your Name"
   git config --global user.email "ID+username@users.noreply.github.com"
   ```

## Once: create the repository and publish

1. Fill in `site/site.json`:
   - `"repository": "https://github.com/<username>/quicktimevr-viewer"`
   - optionally `"contact"`: an email address or a URL.
2. Rebuild the site: `python build_site.py`.
3. Create the repository on GitHub and push everything, in one step from inside the project folder:
   ```
   git init -b main
   git add .
   git commit -m "First version"
   gh repo create quicktimevr-viewer --public --source . --push
   ```
   (Or on github.com: New repository → name `quicktimevr-viewer` → Public, without README or licence → then `git remote add origin https://github.com/<username>/quicktimevr-viewer.git` and `git push -u origin main`.)
4. Turn on Pages: on github.com open the repository → Settings → Pages → "Build and deployment" → Source: **Deploy from a branch** → Branch: **main**, folder **/docs** → Save.
5. After a minute or two the site is at `https://<username>.github.io/quicktimevr-viewer/`. The Pages settings show the link.

## Each later change

```
python build_site.py            # after editing site/texts/*.md or site/site.json
git add -A
git commit -m "What changed"
git push
```

## Good to know

- `work/` (movies, PNG frames) and `weights/` are not uploaded: see `.gitignore`.
- **Size:** the 31 objects make about 125 MB. GitHub Pages allows 1 GB per site and has a soft limit of 100 GB of traffic a month.
- **Search engines:** with `"noindex": true` they are asked not to list the site, but anyone with the link can still open it. Set it to `false` once the collections are happy with it.
- **Removing an object on request:** delete its folder from `work/`, run `python build_site.py`, then commit and push. Its pages disappear with the next push.

  Its frames remain in the repository's git history. To remove those too, the history has to be rewritten (for example with `git filter-repo`) or the repository recreated.
