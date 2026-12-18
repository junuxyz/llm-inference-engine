import { readFile, writeFile, mkdir, rm, cp, stat, readdir } from 'node:fs/promises';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Marked } from 'marked';
import markedKatex from 'marked-katex-extension';
import katex from 'katex';
import { createHighlighter, bundledLanguages, bundledThemes } from 'shiki';

const root = path.dirname(fileURLToPath(import.meta.url));
const repo = path.dirname(root);
const out = path.join(root, 'dist');
const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// Code highlighting: Shiki (VS Code TextMate grammars) with the github-light theme, rendered at build time.
// github-light leaves Python calls like x.view(...) uncolored (the grammar tags them
// meta.function-call.generic, which the theme skips), so color them GitHub's function purple.
const CODE_THEME = 'github-light-calls';
const baseTheme = (await bundledThemes['github-light']()).default;
const codeTheme = { ...baseTheme, name: CODE_THEME, tokenColors: [...baseTheme.tokenColors, { scope: ['meta.function-call.generic'], settings: { foreground: '#6F42C1' } }] };
const CODE_LANGS = ['python', 'bash', 'sh', 'zsh', 'fish', 'console', 'c', 'cpp', 'cuda', 'json', 'yaml', 'toml', 'ssh-config', 'diff', 'rust', 'go', 'javascript', 'typescript'].filter(l => l in bundledLanguages);
const shiki = await createHighlighter({ themes: [codeTheme], langs: CODE_LANGS });
const LANG_ALIAS = { sshconfig: 'ssh-config' };
function highlightCode(text, lang) {
  const language = LANG_ALIAS[lang] || lang;
  if (!shiki.getLoadedLanguages().includes(language)) return text.split('\n').map(escape);
  return shiki.codeToTokens(text, { lang: language, theme: CODE_THEME }).tokens.map(line => line.map(t => {
    const style = [`color:${t.color}`];
    if (t.fontStyle & 1) style.push('font-style:italic');
    if (t.fontStyle & 2) style.push('font-weight:600');
    return `<span style="${style.join(';')}">${escape(t.content)}</span>`;
  }).join(''));
}
const github = 'https://github.com/junuxyz/mlsys-notes';
const vizScript = `<script>(() => {
  const frames = [...document.querySelectorAll('iframe.viz-auto')];
  addEventListener('message', e => {
    const f = frames.find(f => f.contentWindow === e.source);
    if (f && e.data?.type === 'viz-height') f.style.height = e.data.height + 'px';
  });
  for (const box of document.querySelectorAll('.scrolly')) {
    const frame = box.querySelector('iframe'), steps = [...box.querySelectorAll('.scrolly-step')];
    let view = 'all';
    const send = () => frame.contentWindow?.postMessage({ type: 'viz-view', view: view.split(/\\s+/) }, '*');
    addEventListener('message', e => { if (e.source === frame.contentWindow && e.data?.type === 'viz-ready') { frame.contentWindow.postMessage({ type: 'viz-steps', steps: steps.map(s => s.dataset.view) }, '*'); send(); } });
    // a step becomes current when it crosses the line just below the middle of the screen
    const io = new IntersectionObserver(entries => {
      for (const en of entries) if (en.isIntersecting) {
        steps.forEach(s => s.classList.toggle('is-active', s === en.target)); box.classList.add('has-active');
        if (en.target.dataset.view !== view) { view = en.target.dataset.view; send(); }
      }
    }, { rootMargin: box.classList.contains('scrolly-top') ? '-74% 0px -25% 0px' : '-38% 0px -61% 0px' });
    steps.forEach(s => io.observe(s));
  }
})();</script>`;
const COPY_ICON = '<svg class="icon-copy" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M0 6.75C0 5.784.784 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z"/><path fill="currentColor" d="M5 1.75C5 .784 5.784 0 6.75 0h7.5C15.216 0 16 .784 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z"/></svg>';
const CHECK_ICON = '<svg class="icon-check" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.75.75 0 0 1 1.06-1.06L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z"/></svg>';
const copyScript = `<script>document.addEventListener('click', async e => {
  const btn = e.target.closest('.code-copy'); if (!btn) return;
  const text = btn.closest('.code-window').querySelector('pre:not(.code-gutter) code').innerText;
  try { await navigator.clipboard.writeText(text); }
  catch { const t = document.createElement('textarea'); t.value = text; t.style.position = 'fixed'; t.style.opacity = '0'; document.body.appendChild(t); t.select(); document.execCommand('copy'); t.remove(); }
  btn.classList.add('copied'); btn.setAttribute('aria-label', 'Copied');
  clearTimeout(btn._t); btn._t = setTimeout(() => { btn.classList.remove('copied'); btn.setAttribute('aria-label', 'Copy code'); }, 1500);
});</script>`;
function shell(title, description, body, active = '', extra = '') {
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>${escape(title)} | mlsys-notes</title><meta name="description" content="${escape(description)}"><meta property="og:title" content="${escape(title)}"><meta property="og:description" content="${escape(description)}"><meta property="og:type" content="${active === 'article' ? 'article' : 'website'}"><link rel="stylesheet" href="theme/katex/katex.min.css"><link rel="stylesheet" href="theme/style.css"></head>
<body><a class="skip" href="#main">Skip to content</a><header class="site-header" role="banner"><div class="wrapper"><a class="site-title" rel="author" href="index.html">mlsys-notes</a><nav class="site-nav" aria-label="Main navigation"><input type="checkbox" id="nav-trigger" class="nav-trigger" aria-label="Toggle navigation"><label for="nav-trigger"><span class="menu-icon"><svg aria-hidden="true" viewBox="0 0 18 15" width="18" height="15"><path d="M0 0h18v3H0zm0 6h18v3H0zm0 6h18v3H0z"/></svg></span></label><div class="trigger"><a class="page-link" href="archive.html">Blog Archive</a><a class="page-link" href="about.html">About</a></div></nav></div></header><main id="main" class="page-content" aria-label="Content"><div class="wrapper">${body}</div></main>${extra}</body></html>`;
}

export async function createSite({ dev = false } = {}) {
  const configuredPosts = JSON.parse(await readFile(path.join(root, 'posts.json'), 'utf8'));
  const readme = await readFile(path.join(repo, 'README.md'), 'utf8');
  const readmeBody = readme.replace(/^# [^\n]+\n+/, '');
  const readmeIntro = readmeBody.split(/^## /m)[0].trim();
  const readmeTitleLinks = new Map([...readme.matchAll(/\[([^\]]+)\]\(([^)]+)\)/g)].map(([, title, source]) => [/^[a-z][a-z\d+.-]*:|^\/\//i.test(source) ? source : path.posix.normalize(source), title]));
  const noteSources = (await readdir(path.join(repo, 'notes'), { recursive: true, withFileTypes: true }))
    .filter(entry => entry.isFile() && entry.name.endsWith('.md'))
    .map(entry => path.relative(repo, path.join(entry.parentPath, entry.name)).split(path.sep).join('/'))
    .sort();
  const readmeSources = [...readmeTitleLinks.keys()].filter(source => !/^[a-z][a-z\d+.-]*:|^\/\//i.test(source) && source.endsWith('.md'));
  const markdownBySource = new Map();
  for (const source of new Set([...configuredPosts.map(post => post.source), ...readmeSources, ...noteSources])) {
    const file = path.resolve(repo, source);
    if (!file.startsWith(repo + path.sep) || !(await stat(file).catch(() => null))?.isFile()) continue;
    const markdown = await readFile(file, 'utf8');
    if (!markdown.trim()) continue;
    markdownBySource.set(source, markdown);
  }
  const posts = configuredPosts.filter(post => {
    if (markdownBySource.has(post.source)) return true;
    if (!dev) console.warn(`Skipping configured post with a missing or empty source: ${post.source}`);
    return false;
  });
  const existingSources = new Set(posts.map(post => post.source));
  const usedSlugs = new Set(posts.map(post => post.slug));
  const titleReader = new Marked();
  for (const [source, markdown] of markdownBySource) {
    if (existingSources.has(source)) continue;
    const first = !readmeTitleLinks.has(source) && titleReader.lexer(markdown).find(token => token.type !== 'space');
    const title = readmeTitleLinks.get(source) || (first?.type === 'heading' && first.depth === 1 ? first.text : path.basename(source, '.md'));
    const baseSlug = path.basename(source, '.md').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '').toLowerCase();
    const pathSlug = source.replace(/\.md$/, '').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '').toLowerCase();
    const slug = baseSlug !== 'readme' && !usedSlugs.has(baseSlug) ? baseSlug : pathSlug;
    if (usedSlugs.has(slug)) throw new Error(`Duplicate article URL: ${slug}`);
    usedSlugs.add(slug);
    const topic = path.dirname(source) === 'notes' ? 'Notes' : path.dirname(source).split('/').at(-1);
    posts.push({ source, slug, title, topic });
  }
  for (const post of posts) {
    post.title = readmeTitleLinks.get(post.source) || post.title;
    post.unpublished = !readmeTitleLinks.has(post.source);
  }
  const readmeRenderer = new Marked();
  const renderReadme = markdown => readmeRenderer.parse(markdown).replace(/href="([^"#]+)"/g, (_, href) => {
    if (/^[a-z][a-z\d+.-]*:|^\/\//i.test(href)) return `href="${href}"`;
    const post = posts.find(p => p.source === href);
    return `href="${post ? `${post.slug}.html` : `${github}/blob/main/${href}`}"`;
  });
  const introHTML = renderReadme(readmeIntro);
  const aboutHTML = renderReadme(readmeBody);

  const assetCopies = new Set();
  const figureCopies = new Map();
  const missing = new Set();
  function localURL(value, source, image = false) {
    if (/^(?:[a-z][a-z\d+.-]*:|#|\/\/)/i.test(value)) return value;
    const [, file, suffix = ''] = value.match(/^([^#?]*)(.*)$/);
    const target = file.startsWith('/') ? path.resolve(repo, `.${decodeURI(file)}`) : path.resolve(repo, path.dirname(source), decodeURI(file));
    if (!target.startsWith(repo + path.sep)) return value;
    const relative = path.relative(repo, target).split(path.sep).join('/');
    const post = posts.find(p => p.source === relative);
    if (post) return `${post.slug}.html${suffix}`;
    if (image || /\.(png|jpe?g|gif|svg|webp|pdf|avif)$/i.test(file)) {
      assetCopies.add(relative);
      return `assets/${relative.split('/').map(encodeURIComponent).join('/')}${suffix}`;
    }
    return `${github}/blob/main/${relative.split('/').map(encodeURIComponent).join('/')}${suffix}`;
  }
  // Interactive figures from posts.json "figures": {"name": "path/from/blog/to/figure.html"}.
  //   <!-- figure: name -->                the whole figure inline
  //   <!-- scrolly: name --> ... <!-- /scrolly -->
  //                                        text on the left, the figure sticky on the right
  //   <!-- view: ids... -->                inside a scrolly: what the figure frames from here on
  function figureMarkup(html, post) {
    const src = name => {
      if (!post.figures?.[name]) throw new Error(`${post.source}: unknown figure "${name}"`);
      figureCopies.set(name, post.figures[name]);
      return `figures/${name}.html`;
    };
    html = html.replace(/<!--\s*scrolly:\s*([\w-]+)(?:\s+(top))?\s*-->([\s\S]*?)<!--\s*\/scrolly\s*-->/g, (_, name, layout, inner) => {
      const parts = inner.split(/<!--\s*view:\s*([^>]*?)\s*-->/);
      const steps = parts[0].trim() ? [`<section class="scrolly-step" data-view="all">${parts[0]}</section>`] : [];
      for (let i = 1; i < parts.length; i += 2) steps.push(`<section class="scrolly-step" data-view="${escape(parts[i])}">${parts[i + 1]}</section>`);
      return `<div class="scrolly${layout ? ' scrolly-' + layout : ''}"><div class="scrolly-text">${steps.join('')}</div><div class="scrolly-figure"><iframe src="${src(name)}?mode=scrolly" title="${escape(name)} diagram, following the text"></iframe></div></div>`;
    });
    return html.replace(/<!--\s*figure:\s*([\w-]+)(?:\s+([\w-]+))?\s*-->/g, (_, name, mode) =>
      `<figure class="viz-figure"><iframe class="viz-auto" src="${src(name)}${mode ? `?mode=${mode}` : ''}" title="${escape(name)} diagram" loading="lazy"></iframe></figure>`);
  }
  function renderPost(post) {
    let markdown = markdownBySource.get(post.source);
    markdown = markdown.replace(/^# [^\n]+\n+/, '');
    const headings = [];
    const ids = new Map();
    const marked = new Marked();
    const mathExtension = markedKatex({ throwOnError: false, nonStandard: true });
    // Let display math interrupt a paragraph, including inside blockquotes.
    mathExtension.extensions.find(extension => extension.name === 'blockKatex').start = src => src.match(/^\$\$[ \t]*\n/m)?.index;
    marked.use(mathExtension);
    marked.use({ extensions: [{
      name: 'wikiReference', level: 'inline',
      start: src => src.search(/!\[\[|\[\[#/),
      tokenizer(src) {
        const match = src.match(/^(!?)\[\[([^\]\n]+)\]\]/);
        if (!match || (!match[1] && !match[2].startsWith('#'))) return;
        return { type: 'wikiReference', raw: match[0], image: !!match[1], target: match[2] };
      },
      renderer(token) {
        const [target, alias] = token.target.split('|');
        if (!token.image) {
          const label = target.slice(1);
          const id = label.toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-');
          return `<a href="#${id}">${escape(alias || label)}</a>`;
        }
        const file = existsSync(path.join(repo, target)) ? path.join(repo, target) : path.resolve(repo, path.dirname(post.source), target);
        const relative = path.relative(path.join(repo, path.dirname(post.source)), file).split(path.sep).join('/');
        return `<img src="${escape(relative)}" alt="${escape(target)}">`;
      }
    }] });
    marked.use({ renderer: {
      heading({ tokens, depth }) {
        const text = this.parser.parseInline(tokens);
        const plain = text.replace(/<[^>]+>/g, '').replace(/&(#x[0-9a-f]+|#\d+|amp|quot|apos|lt|gt);/gi, (_, entity) => entity[0] === '#' ? String.fromCodePoint(entity[1].toLowerCase() === 'x' ? parseInt(entity.slice(2), 16) : Number(entity.slice(1))) : ({amp:'&',quot:'"',apos:"'",lt:'<',gt:'>'})[entity.toLowerCase()]);
        const base = plain.toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'section';
        const count = ids.get(base) || 0;
        ids.set(base, count + 1);
        const id = base + (count ? `-${count}` : '');
        if (depth <= 3) headings.push({ text: plain, id, depth });
        return `<h${depth} id="${id}">${text}<a class="heading-anchor" href="#${id}" aria-label="Link to ${escape(plain)}">#</a></h${depth}>`;
      },
      blockquote({ text, tokens }) {
        const marker = text.match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]+([^\n]*))?[ \t]*(?:\n|$)/i)
          || text.match(/^\*\*(Note|Tip|Important|Warning|Caution)(?::[ \t]*([^\n]*?))?\*\*[ \t]*(?:\n|$)/i);
        if (!marker) return `<blockquote>${this.parser.parse(tokens)}</blockquote>`;
        const label = marker[1][0].toUpperCase() + marker[1].slice(1).toLowerCase();
        const title = marker[2] ? `<span class="note-title">${marked.parseInline(marker[2])}</span>` : '';
        const body = marked.parse(text.slice(marker[0].length).trim());
        return `<aside class="note-callout" role="note" aria-label="${label}"><div class="note-header"><span class="note-label">${label}</span>${title}</div><div class="note-body">${body}</div></aside>`;
      },
      code({ text, lang }) {
        if (lang === 'math') return `<div class="math-block">${katex.renderToString(text, { displayMode: true, throwOnError: false })}</div>`;
        const language = (lang || '').split(/\s/)[0];
        const lines = highlightCode(text.replace(/\n$/, ''), language);
        const highlighted = lines.join('\n');
        const gutter = Array.from({ length: lines.length }, (_, i) => i + 1).join('\n');
        const bar = `<div class="code-bar"><span class="code-dots" aria-hidden="true"><span class="code-dot"></span><span class="code-dot"></span><span class="code-dot"></span></span><!--code-src--><button class="code-copy" type="button" aria-label="Copy code" title="Copy code">${COPY_ICON}${CHECK_ICON}</button></div>`;
        return `<div class="code-window">${bar}<div class="code-body"><pre class="code-gutter" aria-hidden="true">${gutter}</pre><pre><code class="language-${escape(language)}">${highlighted}</code></pre></div></div>`;
      }
    }});
    let html = marked.parse(markdown);
    html = html.replace(/\b(src|href)="([^"]+)"/g, (_, attr, url) => `${attr}="${escape(localURL(url.replace(/&amp;/g, '&'), post.source, attr === 'src'))}"`);
    html = figureMarkup(html, post);
    // "Source: ..." paragraphs move into the title bar of the code block they cite.
    // A Source line right before a code block belongs to it (vLLM notes); otherwise one right after it (DFlash note).
    const srcSpan = src => `<span class="code-source">${src.trim().replace(/\.$/, '')}</span>`;
    html = html.replace(/<p>Source:\s*((?:(?!<\/p>)[\s\S])*)<\/p>\s*(<div class="code-window">(?:(?!<!--code-src-->)[\s\S])*)<!--code-src-->/g, (_, src, win) => win + srcSpan(src));
    html = html.replace(/(<div class="code-window">(?:(?!<div class="code-window">)[\s\S])*?)<!--code-src-->((?:(?!<div class="code-window">)[\s\S])*?<\/code><\/pre><\/div><\/div>)\s*<p>Source:\s*((?:(?!<\/p>)[\s\S])*)<\/p>/g, (_, head, tail, src) => head + srcSpan(src) + tail);
    html = html.replaceAll('<!--code-src-->', '');
    html = html.replace(/<img\b[^>]*>/g, tag => {
      const src = tag.match(/\bsrc="([^"]+)"/)?.[1];
      if (!src?.startsWith('assets/')) return tag;
      const asset = decodeURI(src.slice('assets/'.length));
      if (existsSync(path.join(repo, asset))) return tag;
      missing.add(asset);
      const alt = tag.match(/\balt="([^"]*)"/)?.[1] || escape(path.basename(asset));
      return `<span class="missing-image">${alt} <small>(image missing from source)</small></span>`;
    });
    html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>$1</table></div>');
    const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));
    html = html.replace(/href="#([^"]+)"/g, (attribute, id) => {
      if (htmlIds.has(id)) return attribute;
      const matches = [...htmlIds].filter(candidate => candidate.startsWith(`${id}-`));
      return matches.length === 1 ? `href="#${matches[0]}"` : attribute;
    });
    html = html.replace(/<a\b([^>]*?)href="(\.\.\/[^"#]+)"([^>]*)>/g, (_, before, href, after) => `<a${before}aria-disabled="true" title="Linked file is outside this repository"${after}>`);
    const next = posts[(posts.indexOf(post) + 1) % posts.length];
    const tocTree = [];
    const tocStack = [{ depth: 0, children: tocTree }];
    for (const heading of headings) {
      while (tocStack.length > 1 && tocStack.at(-1).depth >= heading.depth) tocStack.pop();
      const node = { ...heading, children: [] };
      tocStack.at(-1).children.push(node);
      tocStack.push(node);
    }
    const tocList = nodes => `<ul>${nodes.map(h => `<li><a href="#${h.id}">${escape(h.text)}</a>${h.children.length ? tocList(h.children) : ''}</li>`).join('')}</ul>`;
    const toc = `<h1 id="table-of-contents">table of contents</h1>${tocList(tocTree)}`;
    const firstHeading = html.search(/<h[1-6] /);
    html = firstHeading >= 0 ? html.slice(0, firstHeading) + toc + html.slice(firstHeading) : html;
    const previous = posts[(posts.indexOf(post) + posts.length - 1) % posts.length];
    const body = `<article class="post h-entry"><header class="post-header"><h1 class="post-title p-name">${escape(post.title)}</h1>${post.unpublished ? '<span class="publication-status">Unpublished</span>' : ''}</header><div class="post-content e-content">${html}</div><hr><div class="post_navi"><a class="post_navi-item nav_prev" href="${previous.slug}.html"><div class="post_navi-arrow">❮</div><div class="post_navi-label">Previous post</div><div>${escape(previous.title)}</div></a><a class="post_navi-item nav_next" href="${next.slug}.html"><div class="post_navi-arrow">❯</div><div class="post_navi-label">Next post</div><div>${escape(next.title)}</div></a></div></article>`;
    return shell(post.title, post.title, body, 'article', (html.includes('<iframe') ? vizScript : '') + (html.includes('code-window') ? copyScript : ''));
  }
  const pages = new Map(posts.map(post => [`${post.slug}.html`, () => renderPost(post)]));
  const topics = [...new Set(posts.map(p => p.topic))];
  pages.set('index.html', () => {
    for (const post of posts) {
      let markdown = markdownBySource.get(post.source);
      markdown = markdown.replace(/^# [^\n]+\n+/, '');
      post.minutes = Math.max(1, Math.ceil(markdown.split(/\s+/).length / 220));
    }
    const entries = posts.map(p => `<div class="post-item" data-publication="${p.unpublished ? 'unpublished' : 'published'}"><div class="post-date">${escape(p.topic)}${p.unpublished ? ' <span class="publication-status">Unpublished</span>' : ''}</div><h3 class="post-title"><a class="post-link" href="${p.slug}.html">${escape(p.title)}</a></h3><div class="post-meta">${p.minutes} min read</div></div>`).join('');
    return shell('mlsys-notes', readmeIntro.replace(/\n+/g, ' '), `<div class="home"><div class="profile-container"><div class="profile-content">${introHTML}</div></div><div class="home-sections"><h2 class="post-list-heading">Posts</h2><div class="post-list">${entries}</div></div></div>`);
  });
  pages.set('archive.html', () => shell('Blog Archive', 'All mlsys-notes articles, grouped by topic.', `<article class="post"><header class="post-header"><h1 class="post-title">Blog Archive</h1></header><div class="post-content">${topics.map(topic => `<section><h3>${escape(topic)}</h3><ul>${posts.filter(p => p.topic === topic).map(p => `<li><a href="${p.slug}.html">${escape(p.title)}</a>${p.unpublished ? ' <span class="publication-status">Unpublished</span>' : ''}</li>`).join('')}</ul></section>`).join('')}</div></article>`));
  pages.set('about.html', () => shell('About', readmeIntro.replace(/\n+/g, ' '), `<article class="post"><header class="post-header"><h1 class="post-title">mlsys-notes</h1></header><div class="post-content">${aboutHTML}</div></article>`));
  return { pages, posts, markdownBySource, assetCopies, figureCopies, missing };
}

async function build() {
  const { pages, posts, assetCopies, figureCopies, missing } = await createSite();
  await rm(out, { recursive: true, force: true, maxRetries: 3 });
  await mkdir(path.join(out, 'assets'), { recursive: true });
  await cp(path.join(root, 'theme'), path.join(out, 'theme'), { recursive: true });
  await cp(path.join(root, 'node_modules/katex/dist'), path.join(out, 'theme/katex'), { recursive: true });
  for (const [name, render] of pages) await writeFile(path.join(out, name), render());
  for (const asset of assetCopies) {
    const source = path.join(repo, asset);
    if (!(await stat(source).catch(() => null))?.isFile()) { missing.add(asset); continue; }
    const destination = path.join(out, 'assets', asset);
    await mkdir(path.dirname(destination), { recursive: true });
    await cp(source, destination);
  }
  for (const [name, file] of figureCopies) {
    await mkdir(path.join(out, 'figures'), { recursive: true });
    await cp(path.resolve(root, file), path.join(out, 'figures', `${name}.html`));
  }
  if (missing.size) console.warn(`Missing source images shown as labels:\n${[...missing].join('\n')}`);
  await writeFile(path.join(out, '.nojekyll'), '');
  console.log(`Built ${posts.length} notes and ${assetCopies.size} assets in ${out}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await build();
