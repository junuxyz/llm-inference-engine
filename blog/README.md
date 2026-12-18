# mlsys-notes blog

A static blog matching the Minima-based theme at https://djdumpling.github.io/2026/01/31/frontier_training.html. It uses the system font, 940 px text column, textured background, blue links, header, mobile menu, article layout, post list, and archive. Article metadata, sharing controls, and the site footer are omitted for a simpler layout.

The name, author, and content are yours. Categories replace publication dates because your notes do not record publication dates. No profile photo is added.

## Run locally

Run this from the repository root or `blog/` with Node.js 22.12 or newer.

```sh
npm run dev
```

Open the address printed in the terminal. It starts at http://127.0.0.1:4321 and tries the next port if needed. Use `PORT=4500 npm run dev` to choose a port. Stop with Ctrl+C.

The first run installs dependencies. The server renders pages on demand and keeps them in memory. Saving a post reloads the open article. Editing `blog/theme/style.css` updates styles in place. Restart the server after changing the build or server code.

## Choose articles

The build automatically includes all nonempty Markdown files under `notes/`, plus existing Markdown files linked from the repository README. Titles come from README links, a leading Markdown title, or the filename. Empty files are skipped. The original Markdown files remain unchanged.

`blog/posts.json` keeps the original nine URLs and their order. Add entries there only to set a specific URL, title, topic, or position. New notes do not need an entry.

The builder removes a leading Markdown title when present, adds the configured title, and renders math, highlighted code, tables, images, and a table of contents. Reading time on the homepage is estimated at 220 words per minute.

Links to included notes become blog links. Other local document links point to their repository source. Referenced local images and PDFs are copied into the output. Missing source images produce a build warning and a visible text label. Obsidian image embeds and heading links are supported. Publish trusted Markdown because embedded HTML is retained.

## Theme files

- `blog/theme/style.css`: the reference theme and small Markdown/accessibility adjustments.
- `blog/build.mjs`: page templates and Markdown rendering.
- `blog/THIRD_PARTY_NOTICES.md`: theme sources and the Minima license.

## Build for hosting

```sh
npm --prefix blog ci
npm run build
```

Publish `blog/dist/` to a static host. Relative links support both a domain root and a repository subpath such as `/mlsys-notes/`. The output includes `.nojekyll` for GitHub Pages. Dependencies and generated output are ignored by Git.

The site has not been deployed. For GitHub Pages, a workflow can install dependencies, run the build command, and upload `blog/dist/` as the Pages artifact.


## Note callouts

Both `> [!NOTE]` and `> **Note**` become note blocks. Add a title with `> **Note: Your title**`, followed by the note body on quoted lines. Tip, Important, Warning, and Caution labels also work. Callouts support math, code, lists, and links. Ordinary blockquotes keep their original style.

The homepage introduction and About page are generated directly from the repository README. Note titles use README link labels when available. No extra biography or article summaries are added.

Notes not linked from the repository README are labeled **Unpublished** on the homepage, archive, and article page. This status is recalculated on each build from README membership.
