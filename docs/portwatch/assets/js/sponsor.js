// Sponsored placements: the GTA VI deal under the hero's answer and the deals banner between News and the
// Watchlist. Every link carries the affiliate code and rel="sponsored", and every placement is labelled.
// Kept apart from the race, the scores and the news.
//
// Prices come from data/deals.json, which scripts/update-deals.mjs refreshes from instant-gaming.com every few
// hours (.github/workflows/deals.yml); that script reads the products from the `path:` entries below. Each price
// shows only for PRICE_TTL_MS after it was checked, then that product falls back to "Get the key", so the page
// never shows a stale price. Never put an API key or other secret in this file or in deals.json.
import * as i18n from './i18n.js';

// app.js passes its own translation functions in renderSponsor. This file is loaded by a dynamic import whose
// ?v= stamp comes from app.js's address, and on 2026-11-30 a browser got the old app.js under the new address
// while a deploy went live: the stamps differed, this file's i18n.js was a second, never-loaded copy, and the
// banner showed raw keys (ig.dealLead). The module's own functions are only the fallback.
let { t, getLang, locale } = i18n;

const IG = 'https://www.instant-gaming.com';
const REF = 'gamer-053645e'; // affiliate code (?igr=)
// Instant Gaming's store for each site language. It redirects the English product slugs and keeps ?igr=.
const STORE = { en: 'en', 'pt-BR': 'br', es: 'es' };

const PRICE_TTL_MS = 24 * 3600e3;
const PRICE_WAIT_MS = 4000; // past this, the placements render without prices instead of waiting on deals.json
const CDN = 'https://gaming-cdn.com/images/products';

const PRODUCTS = {
  xbox: { path: '15505-buy-grand-theft-auto-vi-xbox-series-x-s-microsoft-store/', name: 'Grand Theft Auto VI', plat: 'Xbox Series X|S', short: 'Xbox Series X|S',
    img: `${CDN}/15505/380x218/grand-theft-auto-vi-xbox-series-x-s-microsoft-store-cover.jpg` },
  ps5: { path: '15506-buy-grand-theft-auto-vi-playstation-5-playstation-store/', name: 'Grand Theft Auto VI', plat: 'PlayStation 5', short: 'PS5',
    img: `${CDN}/15506/380x218/grand-theft-auto-vi-playstation-5-playstation-store-cover.jpg` },
  ultimate: { path: '23073-buy-grand-theft-auto-vi-ultimate-edition-xbox-series-x-s-microsoft-store/', name: 'GTA VI Ultimate Edition', plat: 'Xbox Series X|S',
    img: `${CDN}/23073/380x218/grand-theft-auto-vi-ultimate-edition-xbox-series-x-s-microsoft-store-cover.jpg` },
  gtav: { path: '4211-buy-grand-theft-auto-v-enhanced-pc-rockstar/', name: 'GTA V Enhanced', plat: 'PC · Rockstar',
    img: `${CDN}/4211/380x218/grand-theft-auto-v-enhanced-pc-rockstar-cover.jpg` },
  rdr2: { path: '5653-buy-red-dead-redemption-2-ultimate-edition-ultimate-edition-pc-game-rockstar/', name: 'RDR2 Ultimate Edition', plat: 'PC · Rockstar',
    img: `${CDN}/5653/380x218/red-dead-redemption-2-ultimate-edition-ultimate-edition-pc-game-rockstar-cover.jpg` },
};

// The prices start loading as soon as this module does: { [Instant Gaming product id]: { price, off } }, fresh ones only.
const deals = fetch(`data/deals.json?ts=${Math.floor(Date.now() / 6e4)}`, { cache: 'no-cache', signal: AbortSignal.timeout?.(PRICE_WAIT_MS) })
  .then((r) => (r.ok ? r.json() : null))
  .then((d) => Object.fromEntries(Object.entries(d?.prices || {})
    .filter(([, p]) => Date.now() - Date.parse(p.checked) < PRICE_TTL_MS && Number(p.price) > 0)))
  .catch(() => ({}));

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const igUrl = (path = '') => `${IG}/${STORE[getLang()] || 'en'}/${path}?igr=${REF}`;
const offChip = (d) => (Number(d?.off) > 0 ? `<span class="ig-off">-${Math.round(d.off)}%</span>` : '');
const money = (n) => new Intl.NumberFormat(locale(), { style: 'currency', currency: 'EUR' }).format(n);
const linkAttrs = (href, label) => `href="${esc(href)}" target="_blank" rel="sponsored noopener"${label ? ` aria-label="${esc(label)}"` : ''}`;
const ARROW = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h11m-4.5-4.5L15 10l-4.5 4.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const brand = '<img class="ig-logo" src="assets/img/instant-gaming-logo.svg" alt="Instant Gaming" width="1218" height="348">';
const adTag = () => `<span class="ig-ad">${esc(t('ig.sponsored'))}</span>`;

export async function renderSponsor(fns) {
  if (fns?.t && fns.getLang && fns.locale) ({ t, getLang, locale } = fns);
  const prices = await deals;
  const priceOf = (p) => prices[p.path.split('-')[0]];

  // Hero deal: GTA VI on console, right under the answer.
  const deal = document.getElementById('ig-deal');
  if (deal) {
    const btn = (p) => {
      const label = t('ig.buyFor', { game: p.name, plat: p.plat });
      const d = priceOf(p);
      return `<a class="ig-btn" ${linkAttrs(igUrl(p.path), label)}>` +
        `<span class="ig-btn-text"><small>${esc(p.short)}</small><b>${d ? esc(money(d.price)) : esc(t('ig.getKey'))}</b></span>` +
        offChip(d) +
        `<span class="ig-go">${ARROW}</span></a>`;
    };
    deal.innerHTML =
      `<p class="ig-head">${brand}${adTag()}</p>` +
      `<p class="ig-pitch"><b>${esc(t('ig.dealLead'))}</b> ${esc(t('ig.dealText'))}</p>` +
      `<div class="ig-buy">${btn(PRODUCTS.xbox)}${btn(PRODUCTS.ps5)}</div>`;
    deal.hidden = false;
  }

  // Deals banner between News and the Watchlist.
  const banner = document.getElementById('ig-banner');
  if (banner) {
    const tile = (p) => {
      const label = t('ig.buyFor', { game: p.name, plat: p.plat });
      const d = priceOf(p);
      return `<a class="ig-tile" ${linkAttrs(igUrl(p.path), label)}>` +
        `<span class="ig-cover"><img src="${esc(p.img)}" alt="" width="380" height="218" loading="lazy" decoding="async" referrerpolicy="no-referrer">` +
        offChip(d) + '</span>' +
        `<span class="ig-tile-body"><span class="ig-plat">${esc(p.plat)}</span><b class="ig-name">${esc(p.name)}</b>` +
        `<span class="ig-row"><span class="ig-price">${d ? esc(money(d.price)) : ''}</span><span class="ig-cta">${esc(t('ig.buy'))}${ARROW}</span></span></span></a>`;
    };
    banner.innerHTML =
      '<div class="ig-banner">' +
        '<div class="ig-sun" aria-hidden="true"></div>' +
        '<div class="ig-banner-head">' +
          '<div>' +
            `<p class="ig-head">${brand}${adTag()}</p>` +
            `<h2 class="ig-title">${esc(t('ig.bannerTitle'))}</h2>` +
            `<p class="ig-sub">${esc(t('ig.bannerText'))}</p>` +
          '</div>' +
          `<a class="ig-all" ${linkAttrs(igUrl('l/gta6'))}>${esc(t('ig.allDeals'))}${ARROW}</a>` +
        '</div>' +
        '<div class="ig-groups">' +
          `<div class="ig-group ig-group-vi"><p class="ig-group-label">${esc(t('ig.consoleGroup'))}</p>` +
            `<div class="ig-tiles">${[PRODUCTS.xbox, PRODUCTS.ps5, PRODUCTS.ultimate].map(tile).join('')}</div></div>` +
          `<div class="ig-group ig-group-pc"><p class="ig-group-label">${esc(t('ig.pcGroup'))}</p>` +
            `<div class="ig-tiles">${[PRODUCTS.gtav, PRODUCTS.rdr2].map(tile).join('')}</div></div>` +
        '</div>' +
      '</div>';
    // A cover the CDN can't serve leaves the tile's gradient instead of a broken image.
    for (const img of banner.querySelectorAll('.ig-cover img')) img.addEventListener('error', () => img.remove(), { once: true });
    banner.hidden = false;
  }
}
