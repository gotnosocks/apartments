# NYC Rents · StreetEasy Companion Extension

A lightweight, read-only Chromium Manifest V3 side-panel extension that shows your NYC Rents pricing model directly alongside any StreetEasy rental or unit page — keeping StreetEasy's maps, photos, filters, and alerts while overlaying:

- **Fair-rent range** (50% / 80% / 95% bands + current ask dot)
- **Deal / renewal verdict** & **cautious saving ($/mo)**
- **Estimated time to lease** (*"How quickly you have to move"* — empirical median days on market, 14-day lease probability, price-cut likelihood, and stale-listing warning)
- **Cautions & red flags** (income-restricted, net-rent/deposit mismatch, building raises opening asks, rooms changed, thin building)
- **Unit's past asks** and **same-bedroom building comps** with YoY building median change
- One-click links to the full apartment page and **Lease Renewal Calculator** (`/renewal`)

## Install (Chrome / Edge)

1. Open `chrome://extensions` or `edge://extensions`.
2. Turn on **Developer mode**.
3. Click **Load unpacked** and select `browser-extension-companion/`.
4. Click the extension toolbar icon to open the side panel.
5. Set the Server URL (default `http://thelio.tail3983e0.ts.net:8600`, or `http://127.0.0.1:8600` locally) and browse any `streeteasy.com/rental/...` or `streeteasy.com/building/.../...` page.

This extension makes **zero** background crawls and never scrapes StreetEasy; it only reads the URL (and visible price) of the tab you are viewing and queries your own `/api/lookup` endpoint.
