// The owner's pinned message under the countdown. It comes from data/pinned.json, a static file like
// tracker.json, so it costs no database calls however many people visit. The owner edits it from the
// private dashboard (dashboard/pinned-editor.js), which commits the file through GitHub's API.
// Shared by the homepage (app.js) and the dashboard's live preview.

export const PINNED_MAX = 500;
const AVATAR_RE = /^assets\/img\/[\w/.-]+\.(png|jpe?g|webp|svg)$/;

// An optional GIF under the text (`gif` in pinned.json): a file in this repo under assets/img/pinned/
// (the dashboard uploads it there), or an https link straight to the image on Giphy, Tenor or Imgur.
const GIF_LOCAL_RE = /^assets\/img\/pinned\/[\w.-]+\.(gif|webp|png|jpe?g)$/i;
const GIF_HOST_RE = /^https:\/\/(media\d*\.giphy\.com|i\.giphy\.com|media\d*\.tenor\.com|c\.tenor\.com|i\.imgur\.com)\/[^\s"'<>]+$/i;
export const pinnedGif = (g) => (GIF_LOCAL_RE.test(g || '') || GIF_HOST_RE.test(g || '') ? g : null);

// What the owner pastes, made into something pinnedGif accepts: a Giphy page or embed link becomes
// its GIF file; anything else is returned trimmed (and rejected by pinnedGif if it isn't allowed).
export function gifFromLink(s) {
  const v = String(s || '').trim();
  const giphy = v.match(/^https:\/\/(?:www\.)?giphy\.com\/(?:gifs|embed|stickers)\/(?:[\w-]*-)?([A-Za-z0-9]{6,})\/?(?:[?#].*)?$/);
  return giphy ? `https://media.giphy.com/media/${giphy[1]}/giphy.gif` : v;
}
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const bold = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

// An optional call-out under the message (`cta` in pinned.json), e.g. where to send build submissions:
// { "title", "text", "label", "url" }. `text` takes **bold** like the message; the button needs a
// label and an https link. Returns null when it can't be shown.
export function pinnedCta(c) {
  const url = String(c?.url ?? '').trim();
  const label = String(c?.label ?? '').trim().slice(0, 40);
  if (!label || !/^https:\/\/[^\s"'<>]+$/i.test(url)) return null;
  return { title: String(c.title ?? '').trim().slice(0, 40), text: String(c.text ?? '').trim().slice(0, 240), label, url, fluxer: FLUXER_RE.test(url) };
}

// A call-out that links to Fluxer (an invite, or fluxer.com) wears Fluxer's indigo and its mark, like the
// hero's "Join our Fluxer" pill. The mark is Fluxer's own, from fluxer.com's logo.
const FLUXER_RE = /^https:\/\/(fluxer\.gg|fluxer\.app|(www\.)?fluxer\.com)\//i;
const fluxerMark = (cls) => `<svg${cls ? ` class="${cls}"` : ''} viewBox="0 0 512 512" aria-hidden="true"><path d="M256 0c141.385 0 256 114.615 256 256S397.385 512 256 512 0 397.385 0 256 114.615 0 256 0Zm-68.47 266.057c-15.543 0-30.324 3.505-44.343 10.514-13.866 7.01-25.143 18.21-33.828 33.6-5.616 10.129-9.318 22.403-11.1061 36.822-1.6543 13.341 9.5761 24.207 23.0181 24.207 13.778 0 24.065-11.574 27.402-24.941 1.891-7.579 4.939-13.589 9.142-18.03 8.076-8.534 18.286-12.8 30.629-12.8 8.229 0 15.772 2.057 22.629 6.171 6.857 3.962 15.771 10.743 26.742 20.343 16.762 14.781 31.544 25.524 44.344 32.228 12.8 6.553 26.971 9.829 42.514 9.829 15.543 0 30.324-3.505 44.343-10.514 14.019-7.01 25.371-18.21 34.057-33.6 5.738-10.168 9.448-22.497 11.129-36.987 1.543-13.302-9.704-24.042-23.096-24.042-13.863.001-24.202 11.704-27.888 25.07-1.797 6.515-4.512 12.025-8.145 16.53-7.619 9.448-18.057 14.172-31.314 14.172-8.229 0-15.696-1.982-22.4-5.943-6.553-4.115-15.543-10.972-26.972-20.572-16.914-14.171-31.772-24.685-44.572-31.543-12.647-7.009-26.742-10.514-42.285-10.514Zm0-138.057c-15.543 0-30.324 3.505-44.343 10.514-13.866 7.01-25.143 18.21-33.828 33.6-5.616 10.129-9.318 22.403-11.1061 36.821-1.6544 13.341 9.5761 24.207 23.0181 24.208 13.778 0 24.065-11.574 27.402-24.941 1.891-7.579 4.939-13.589 9.142-18.031 8.076-8.533 18.286-12.8 30.629-12.8 8.229 0 15.772 2.058 22.629 6.172 6.857 3.962 15.771 10.743 26.742 20.343 16.762 14.781 31.544 25.524 44.344 32.228 12.8 6.553 26.971 9.829 42.514 9.829 15.543 0 30.324-3.505 44.343-10.514 14.019-7.01 25.371-18.21 34.057-33.6 5.738-10.168 9.448-22.497 11.129-36.987 1.543-13.303-9.704-24.042-23.096-24.042-13.863 0-24.202 11.704-27.888 25.07-1.797 6.515-4.512 12.025-8.145 16.53-7.619 9.448-18.057 14.171-31.314 14.171-8.229 0-15.696-1.981-22.4-5.942-6.553-4.115-15.543-10.972-26.972-20.572-16.914-14.171-31.772-24.686-44.572-31.543C217.168 131.505 203.073 128 187.53 128Z"/></svg>`;

// Plain text with line breaks; https links become links. Everything else is escaped.
export function linkify(text) {
  return String(text).split(/(https:\/\/[^\s<>"']+)/g).map((part, i) => {
    if (i % 2 === 0) return bold(part);
    const url = part.replace(/[.,;:!?)\]]+$/, '');
    const shown = url.replace(/^https:\/\/(www\.)?/, '').replace(/\/$/, '');
    return `<a href="${esc(url)}" target="_blank" rel="noopener nofollow">${esc(shown.length > 42 ? `${shown.slice(0, 40)}…` : shown)}</a>${esc(part.slice(url.length))}`;
  }).join('');
}

// Fills the .pinned card inside `box` and shows it. Returns false (card stays hidden) when there's nothing to pin.
// `base` prefixes local paths, for pages outside the site root (the dashboard passes '../').
// `gifSrc` lets the dashboard preview a GIF that isn't on the site yet (a just-picked file).
export function fillPinned(box, p, { ago = () => '', when = (iso) => new Date(iso).toLocaleString(), base = '', gifSrc = '' } = {}) {
  const text = String(p?.text ?? '').trim().slice(0, PINNED_MAX);
  const gif = pinnedGif(p?.gif);
  const cta = pinnedCta(p?.cta);
  if (!box || !p || p.show === false || (!text && !gif && !cta)) { if (box) box.hidden = true; return false; }

  const name = String(p.name || '4lwayz').slice(0, 40);
  box.querySelector('.pin-name').textContent = name;

  const av = box.querySelector('.pin-avatar');
  av.querySelector('b').textContent = ([...name][0] || '?').toUpperCase();
  av.querySelector('img')?.remove();
  if (AVATAR_RE.test(p.avatar || '')) {
    const img = new Image();
    img.alt = '';
    img.decoding = 'async';
    img.onerror = () => img.remove(); // the letter underneath shows instead
    img.src = base + p.avatar;
    av.prepend(img);
  }

  const textEl = box.querySelector('.pin-text');
  textEl.innerHTML = linkify(text);
  textEl.hidden = !text;
  textEl.parentElement.querySelector('.pin-gif')?.remove();
  if (gif) {
    const img = new Image();
    img.className = 'pin-gif';
    img.alt = '';
    img.decoding = 'async';
    img.referrerPolicy = 'no-referrer'; // Giphy and the like don't learn which page it's on
    img.onerror = () => img.remove();
    img.src = gifSrc || (gif.startsWith('assets/') ? base + gif : gif);
    textEl.after(img);
  }

  textEl.parentElement.querySelector('.pin-cta')?.remove();
  if (cta) {
    const el = document.createElement('div');
    el.className = cta.fluxer ? 'pin-cta pin-cta-fluxer' : 'pin-cta';
    const host = cta.url.replace(/^https:\/\/(www\.)?/, '').replace(/\/$/, '');
    const titleIcon = cta.fluxer ? fluxerMark() : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-6.6L8 21v-4H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zm4 5.5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3zm4 0a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3zm4 0a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3z"/></svg>';
    el.innerHTML = `${cta.title ? `<p class="pin-cta-title">${titleIcon}${esc(cta.title)}</p>` : ''}`
      + `${cta.text ? `<p class="pin-cta-text">${bold(cta.text)}</p>` : ''}`
      + `<a class="pin-cta-btn" href="${esc(cta.url)}" target="_blank" rel="noopener nofollow">${cta.fluxer ? fluxerMark('pin-cta-mark') : ''}<span><b>${esc(cta.label)}</b><small>${esc(host.length > 42 ? `${host.slice(0, 40)}…` : host)}</small></span>`
      + '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>';
    (textEl.parentElement.querySelector('.pin-gif') || textEl).after(el);
  }

  const time = box.querySelector('.pin-time');
  const ok = Number.isFinite(Date.parse(p.updated));
  time.hidden = !ok;
  if (ok) {
    time.dateTime = p.updated;
    time.textContent = ago(p.updated);
    time.title = when(p.updated);
  }
  box.hidden = false;
  return true;
}
