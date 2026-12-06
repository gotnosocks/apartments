// The Deals map (`/deals?view=map`). It draws Esri's World Topo Map raster
// tiles in true Web Mercator (EPSG:3857) under an SVG pin overlay that shares
// the viewport's pixel grid, so pins keep a constant on-screen size at every
// zoom. The tiles can be rotated (bearing) while the pins are placed through
// the same rotated projection, so each pin stays on its building corner and its
// count stays upright. Tiles come from https://server.arcgisonline.com, which the
// route whitelists in the CSP's img-src only for the map view; dark mode tints
// the layer in CSS. Tiles are created with the DOM API and positioned through
// CSSOM (img.style), never inline style attributes, so the site's strict CSP
// holds. Without this script the page still carries the map data and the List
// view link.
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var PIN_PX = 5.5;
  var PIN_TOP_PX = 6.5;
  var PIN_MULTI_PX = 8;
  var HALO_PX = 2.4;
  var HIT_PX = 15;
  var MIN_ZOOM = 10;
  var MAX_ZOOM = 19;
  var TILE_MIN = 10;
  var TILE_MAX = 19;
  var FIT_MIN = 10.5;
  var FIT_MAX = 16.5;
  var FIT_MARGIN = 0.14;
  var TILE_PX = 256;
  var DRAG_SLOP = 4;
  var ROTATE_STEP = 15;
  var MANHATTAN_BEARING = 29;
  var TWIST_DEADZONE = 4;
  var TWIST_DEADZONE_RAD = (TWIST_DEADZONE * Math.PI) / 180;

  var block = document.getElementById("deals-map-data");
  var svg = document.querySelector(".deals-map-svg");
  var vp = document.querySelector(".deals-map-vp");
  var tilesEl = document.querySelector(".deals-map-tiles");
  if (!block || !svg || !vp) return;
  var data;
  try {
    data = JSON.parse(block.textContent);
  } catch (error) {
    return;
  }
  if (!data || !data.points) return;

  var tip = vp.querySelector(".deals-map-tip");
  var statusEl = vp.querySelector(".deals-map-status");
  var cardsEl = document.querySelector(".deals-map-cards");
  var hintEl = document.querySelector(".deals-map-hint");
  var themeButton = vp.querySelector('[data-map="theme"]');
  var pinLayer = null;
  var pins = [];
  var selected = null;
  var suppressClick = false;
  var chromeTimer = 0;
  var raf = 0;
  var vpW = 0;
  var vpH = 0;
  var cx = 0.5;
  var cy = 0.5;
  var zoom = 12;
  var worldPx = TILE_PX * Math.pow(2, zoom);
  // Bearing in degrees clockwise from North, in (-180, 180]. 29 lines
  // Manhattan's avenues straight up.
  var bearing = 0;
  var cosB = 1;
  var sinB = 0;
  var fitBox = null;
  var tileZ = 0;
  var currentKeys = null;
  var tileEls = Object.create(null);
  var pointers = Object.create(null);
  var pointerCount = 0;
  var drag = null;
  var pinch = null;
  var rotate = null;
  var rightDragMoved = false;
  var compassButton = null;
  var compassIcon = null;

  if (statusEl) statusEl.textContent = "Loading map…";

  function element(name, attrs) {
    var node = document.createElementNS(SVG, name);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, attrs[key]);
      });
    }
    return node;
  }

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  // --- Rotation ------------------------------------------------------------
  // Bearing is the compass direction shown at the top of the map. The tile
  // layer turns by -bearing around the viewport center while the SVG overlay
  // stays upright, and project() applies the same rotation to each pin.

  function normalizeBearing(value) {
    var turned = value % 360;
    if (turned > 180) turned -= 360;
    if (turned <= -180) turned += 360;
    return turned;
  }

  function setBearing(value) {
    var next = normalizeBearing(value);
    if (next === bearing) return;
    bearing = next;
    var rad = (-bearing * Math.PI) / 180;
    cosB = Math.cos(rad);
    sinB = Math.sin(rad);
    if (tilesEl) {
      tilesEl.style.transform = bearing
        ? "rotate(" + (-bearing).toFixed(2) + "deg)"
        : "";
    }
    if (compassIcon) {
      compassIcon.style.transform = "rotate(" + (-bearing).toFixed(1) + "deg)";
    }
    if (compassButton) {
      compassButton.setAttribute(
        "aria-pressed",
        Math.abs(bearing) > 0.5 ? "true" : "false"
      );
    }
    updateStatus();
  }

  // --- Map theme -----------------------------------------------------------
  // The map has its own light/dark palette, so it can differ from the page.
  // The button stores an explicit choice in localStorage; until then the map
  // follows the device's prefers-color-scheme and tracks it live.

  var THEME_KEY = "nyc-rents-map-theme";
  var themeQuery =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)");
  var savedTheme = readSavedTheme();

  function readSavedTheme() {
    try {
      var value = window.localStorage.getItem(THEME_KEY);
      return value === "dark" || value === "light" ? value : null;
    } catch (error) {
      // Private browsing can refuse storage; fall back to the device theme.
      return null;
    }
  }

  function writeSavedTheme(value) {
    try {
      window.localStorage.setItem(THEME_KEY, value);
    } catch (error) {
      // The switch still works for this page view without persistence.
    }
  }

  function resolvedTheme(value) {
    if (value === "dark" || value === "light") return value;
    return themeQuery && themeQuery.matches ? "dark" : "light";
  }

  function applyTheme(value) {
    var theme = resolvedTheme(value);
    if (theme === "dark") {
      vp.classList.add("map-dark");
      vp.classList.remove("map-light");
    } else {
      vp.classList.add("map-light");
      vp.classList.remove("map-dark");
    }
    if (themeButton) {
      themeButton.textContent = theme === "dark" ? "Light" : "Dark";
      themeButton.setAttribute(
        "aria-pressed",
        theme === "dark" ? "true" : "false"
      );
      themeButton.title =
        theme === "dark" ? "Switch to light map" : "Switch to dark map";
    }
    return theme;
  }

  function currentTheme() {
    return resolvedTheme(savedTheme);
  }

  function wireTheme() {
    applyTheme(savedTheme);
    if (themeButton) {
      themeButton.addEventListener("click", function () {
        savedTheme = currentTheme() === "dark" ? "light" : "dark";
        writeSavedTheme(savedTheme);
        applyTheme(savedTheme);
      });
    }
    if (themeQuery) {
      var onThemeChange = function () {
        if (!savedTheme) applyTheme(null);
      };
      if (themeQuery.addEventListener) {
        themeQuery.addEventListener("change", onThemeChange);
      } else if (themeQuery.addListener) {
        themeQuery.addListener(onThemeChange);
      }
    }
  }

  // --- Mercator projection -------------------------------------------------
  // Normalised world coordinates in [0, 1]; world pixel size is 256 * 2^zoom.

  function lonToX(lon) {
    return (lon + 180) / 360;
  }

  function latToY(lat) {
    var rad = (lat * Math.PI) / 180;
    return (
      (1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2
    );
  }

  // Rotate world-normalised Mercator coordinates into viewport pixels around
  // the viewport center. unproject() is the exact inverse, which keeps the
  // point under the cursor fixed while zooming and the point under a finger
  // fixed while pinching.
  function project(mx, my) {
    var dx = (mx - cx) * worldPx;
    var dy = (my - cy) * worldPx;
    return {
      x: vpW / 2 + dx * cosB - dy * sinB,
      y: vpH / 2 + dx * sinB + dy * cosB,
    };
  }

  function unproject(sx, sy) {
    var ux = sx - vpW / 2;
    var uy = sy - vpH / 2;
    return {
      x: cx + (ux * cosB + uy * sinB) / worldPx,
      y: cy + (-ux * sinB + uy * cosB) / worldPx,
    };
  }

  // --- Pins ----------------------------------------------------------------

  function buildPins() {
    var groups = Object.create(null);
    data.points.forEach(function (point) {
      var key = point.lat.toFixed(5) + "," + point.lon.toFixed(5);
      var pin = groups[key];
      if (!pin) {
        pin = groups[key] = {
          mx: lonToX(point.lon),
          my: latToY(point.lat),
          deals: [],
          multi: false,
        };
      }
      pin.deals.push(point);
    });
    pins = Object.keys(groups).map(function (key) {
      var pin = groups[key];
      pin.deals.sort(function (a, b) {
        return a.rank - b.rank;
      });
      pin.rank = pin.deals[0].rank;
      pin.multi = pin.deals.length > 1;
      return pin;
    });
    var byRank = pins.slice().sort(function (a, b) {
      return a.rank - b.rank;
    });
    byRank.slice(0, 50).forEach(function (pin) {
      pin.top = true;
    });
    // Worst first so the best deal paints on top of its neighbours.
    pins.sort(function (a, b) {
      return b.rank - a.rank;
    });
    pinLayer = element("g", { class: "map-layer map-pins" });
    var fragment = document.createDocumentFragment();
    pins.forEach(function (pin) {
      createPin(pin, fragment);
    });
    pinLayer.appendChild(fragment);
    svg.appendChild(pinLayer);
  }

  function pinClass(pin) {
    var deal = pin.deals[0];
    if (deal.cs_usd !== null && deal.cs_usd > 0) return "pin-strong";
    if (deal.gap_pct !== null && deal.gap_pct > 0) return "pin-below";
    return "pin-mid";
  }

  function createPin(pin, parent) {
    var radius = pin.multi ? PIN_MULTI_PX : pin.top ? PIN_TOP_PX : PIN_PX;
    var group = element("g", {
      class: "map-pin " + pinClass(pin),
      transform: "translate(0 0)",
    });
    if (pin.multi) {
      pin.halo = element("circle", {
        cx: 0,
        cy: 0,
        r: radius + HALO_PX,
        class: "pin-halo",
      });
      group.appendChild(pin.halo);
    }
    pin.hit = element("circle", { cx: 0, cy: 0, r: HIT_PX, class: "pin-hit" });
    group.appendChild(pin.hit);
    pin.body = element("circle", { cx: 0, cy: 0, r: radius, class: "pin-body" });
    group.appendChild(pin.body);
    if (pin.multi) {
      pin.count = element("text", {
        x: 0,
        y: 0,
        "font-size": 8.5,
        class: "pin-count",
        "text-anchor": "middle",
        "dominant-baseline": "central",
      });
      pin.count.textContent = String(pin.deals.length);
      group.appendChild(pin.count);
    }
    group.__pin = pin;
    pin.group = group;
    parent.appendChild(group);
  }

  function pinVisible(pin) {
    var pos = project(pin.mx, pin.my);
    return (
      pos.x >= -40 && pos.x <= vpW + 40 && pos.y >= -40 && pos.y <= vpH + 40
    );
  }

  function renderPins() {
    pins.forEach(function (pin) {
      if (!pinVisible(pin)) {
        if (!pin.hidden) {
          pin.group.setAttribute("display", "none");
          pin.hidden = true;
        }
        return;
      }
      if (pin.hidden) {
        pin.group.removeAttribute("display");
        pin.hidden = false;
      }
      var pos = project(pin.mx, pin.my);
      pin.group.setAttribute(
        "transform",
        "translate(" + pos.x.toFixed(2) + " " + pos.y.toFixed(2) + ")"
      );
    });
  }

  // --- Auto-fit ------------------------------------------------------------

  function percentile(sorted, fraction) {
    var index = (sorted.length - 1) * fraction;
    var low = Math.floor(index);
    var high = Math.ceil(index);
    return sorted[low] + (sorted[high] - sorted[low]) * (index - low);
  }

  function fitFor(list) {
    if (!list.length) {
      // No matching pins: rest on the city rather than the middle of the world.
      return {
        x0: lonToX(-74.265),
        y0: latToY(40.92),
        x1: lonToX(-73.695),
        y1: latToY(40.49),
      };
    }
    var xs = list
      .map(function (pin) {
        return pin.mx;
      })
      .sort(function (a, b) {
        return a - b;
      });
    var ys = list
      .map(function (pin) {
        return pin.my;
      })
      .sort(function (a, b) {
        return a - b;
      });
    var x0, y0, x1, y1;
    if (list.length <= 40) {
      x0 = xs[0];
      y0 = ys[0];
      x1 = xs[xs.length - 1];
      y1 = ys[ys.length - 1];
    } else {
      x0 = percentile(xs, 0.02);
      y0 = percentile(ys, 0.02);
      x1 = percentile(xs, 0.98);
      y1 = percentile(ys, 0.98);
    }
    return { x0: x0, y0: y0, x1: x1, y1: y1 };
  }

  function fitZoom(width, height) {
    // Math.log(x) / Math.LN2 is log2(x), kept explicit for old parsers.
    var usableW = vpW * (1 - 2 * FIT_MARGIN);
    var usableH = vpH * (1 - 2 * FIT_MARGIN);
    var zW =
      width > 0 ? Math.log(usableW / (width * TILE_PX)) / Math.LN2 : Infinity;
    var zH =
      height > 0 ? Math.log(usableH / (height * TILE_PX)) / Math.LN2 : Infinity;
    var z = Math.min(zW, zH);
    if (!isFinite(z)) z = FIT_MAX;
    return clamp(z, FIT_MIN, FIT_MAX);
  }

  function applyFit() {
    if (!fitBox) return;
    cx = (fitBox.x0 + fitBox.x1) / 2;
    cy = (fitBox.y0 + fitBox.y1) / 2;
    // A rotated box needs its rotated bounding extents to fit in the viewport.
    var width = fitBox.x1 - fitBox.x0;
    var height = fitBox.y1 - fitBox.y0;
    var fitWidth = width * Math.abs(cosB) + height * Math.abs(sinB);
    var fitHeight = width * Math.abs(sinB) + height * Math.abs(cosB);
    zoom = fitZoom(fitWidth, fitHeight);
    clampCenter();
    worldPx = TILE_PX * Math.pow(2, zoom);
  }

  function clampCenter() {
    cx = clamp(cx, 0, 1);
    cy = clamp(cy, 0, 1);
  }

  // --- Raster tiles --------------------------------------------------------

  function tileUrl(z, tx, ty) {
    var template = data.tile_url;
    if (!template) return "";
    return template
      .replace("{z}", z)
      .replace("{x}", tx)
      .replace("{y}", ty);
  }

  function tileKey(z, tx, ty) {
    return z + "/" + tx + "/" + ty;
  }

  function removeTile(key) {
    var img = tileEls[key];
    if (!img) return;
    if (img.parentNode) img.parentNode.removeChild(img);
    delete tileEls[key];
  }

  function makeTile(key, z, tx, ty) {
    var img = document.createElement("img");
    img.className = "map-tile";
    img.decoding = "async";
    img.draggable = false;
    img.alt = "";
    // The site sends Referrer-Policy: same-origin, which strips Referer on
    // cross-origin requests. Esri's tile service does not need it, but sending
    // only the bare origin (never paths or query filters) is harmless and keeps
    // the map working if the tile source is swapped again.
    img.referrerPolicy = "origin";
    img.__tile = { z: z, tx: tx, ty: ty, loaded: false };
    img.addEventListener("load", function () {
      img.__tile.loaded = true;
      if (currentKeys && allTilesReady(currentKeys)) pruneRetained();
    });
    img.addEventListener("error", function () {
      img.__tile.failed = true;
    });
    img.src = tileUrl(z, tx, ty);
    tilesEl.appendChild(img);
    tileEls[key] = img;
    return img;
  }

  function positionTile(img) {
    var tile = img.__tile;
    var count = Math.pow(2, tile.z);
    var size = worldPx / count;
    // A hair over one tile hides seams between independently scaled images.
    img.style.width = (size + 0.6).toFixed(2) + "px";
    img.style.height = (size + 0.6).toFixed(2) + "px";
    img.style.transform =
      "translate(" +
      Math.floor(vpW / 2 + (tile.tx / count - cx) * worldPx) +
      "px," +
      Math.floor(vpH / 2 + (tile.ty / count - cy) * worldPx) +
      "px)";
  }

  function allTilesReady(keys) {
    var names = Object.keys(keys);
    for (var i = 0; i < names.length; i++) {
      var img = tileEls[names[i]];
      if (!img) return false;
      if (!img.__tile.loaded && !img.__tile.failed) return false;
    }
    return true;
  }

  function pruneRetained() {
    if (!currentKeys) return;
    Object.keys(tileEls).forEach(function (key) {
      if (currentKeys[key]) return;
      var tile = tileEls[key].__tile;
      if (tile.z !== tileZ) removeTile(key);
    });
  }

  function renderTiles() {
    if (!tilesEl || !vpW || !vpH) return;
    var z = clamp(Math.round(zoom), TILE_MIN, TILE_MAX);
    tileZ = z;
    var count = Math.pow(2, z);
    // The viewport turns with the tile layer, so ask for the axis-aligned
    // bounding box of that turn in unrotated layer pixels. Its corners are
    // always covered, which keeps every rotated corner full of tile.
    var halfW = (vpW * Math.abs(cosB) + vpH * Math.abs(sinB)) / 2;
    var halfH = (vpW * Math.abs(sinB) + vpH * Math.abs(cosB)) / 2;
    var mxMin = cx - halfW / worldPx;
    var mxMax = cx + halfW / worldPx;
    var myMin = cy - halfH / worldPx;
    var myMax = cy + halfH / worldPx;
    var xMin = clamp(Math.floor(mxMin * count), 0, count - 1);
    var xMax = clamp(Math.floor(mxMax * count), 0, count - 1);
    var yMin = clamp(Math.floor(myMin * count), 0, count - 1);
    var yMax = clamp(Math.floor(myMax * count), 0, count - 1);
    currentKeys = Object.create(null);
    for (var ty = yMin; ty <= yMax; ty++) {
      for (var tx = xMin; tx <= xMax; tx++) {
        var key = tileKey(z, tx, ty);
        currentKeys[key] = true;
        positionTile(tileEls[key] || makeTile(key, z, tx, ty));
      }
    }
    // Keep the previous integer zoom underneath while the new layer loads, then
    // drop stale/offscreen images so zooming never accumulates DOM nodes.
    Object.keys(tileEls).forEach(function (name) {
      if (currentKeys[name]) return;
      var tile = tileEls[name].__tile;
      if (tile.z !== z && !allTilesReady(currentKeys)) {
        positionTile(tileEls[name]);
      } else {
        removeTile(name);
      }
    });
    if (allTilesReady(currentKeys)) pruneRetained();
  }

  // --- Rendering -----------------------------------------------------------

  function renderAll() {
    if (!vpW || !vpH) return;
    worldPx = TILE_PX * Math.pow(2, zoom);
    renderTiles();
    renderPins();
    updateStatus();
    scheduleChrome();
  }

  function requestRender() {
    if (raf) return;
    raf = requestAnimationFrame(function () {
      raf = 0;
      renderAll();
    });
  }

  function scheduleChrome() {
    window.clearTimeout(chromeTimer);
    chromeTimer = window.setTimeout(renderSummary, 120);
  }

  function updateStatus() {
    if (!statusEl) return;
    var count = data.points.length;
    var text = count.toLocaleString("en-US") + (count === 1 ? " deal" : " deals");
    if (data.total && data.total > count) {
      text =
        count.toLocaleString("en-US") +
        " of " +
        data.total.toLocaleString("en-US") +
        " deals";
    }
    text += " · z" + Math.round(zoom);
    if (Math.abs(bearing) >= 1) {
      text += " · " + Math.round(bearing) + "°";
    }
    statusEl.textContent = text;
  }

  // --- Detail panel --------------------------------------------------------

  function setChildren(node, children) {
    while (node.firstChild) node.removeChild(node.firstChild);
    children.forEach(function (child) {
      node.appendChild(child);
    });
  }

  function money(value) {
    if (value === null || value === undefined) return "—";
    var rounded = Math.round(value);
    var sign = rounded < 0 ? "−" : "";
    return sign + "$" + Math.abs(rounded).toLocaleString("en-US");
  }

  function bedsLabel(value) {
    if (value === null || value === undefined) return "—";
    var rooms = Math.round(value);
    return rooms === 0 ? "Studio" : rooms + " BR";
  }

  function trimNumber(value) {
    if (value === null || value === undefined) return null;
    return String(Math.round(value * 10) / 10);
  }

  function card(deal) {
    var article = document.createElement("article");
    article.className = "deals-map-card";

    var top = document.createElement("div");
    top.className = "map-card-top";
    var title = document.createElement("h3");
    title.className = "map-card-title";
    if (deal.href) {
      var link = document.createElement("a");
      link.href = deal.href;
      link.textContent = deal.addr || "Listing";
      title.appendChild(link);
    } else {
      title.textContent = deal.addr || "Listing";
    }
    top.appendChild(title);
    if (deal.basis) {
      var badge = document.createElement("span");
      badge.className = "chip basis-badge";
      badge.textContent = deal.basis;
      top.appendChild(badge);
    }
    article.appendChild(top);

    var where = document.createElement("p");
    where.className = "map-card-where";
    where.textContent = [deal.hood, deal.unit].filter(Boolean).join(" · ");
    if (where.textContent) article.appendChild(where);

    var ask = document.createElement("p");
    ask.className = "map-card-ask";
    ask.textContent = money(deal.ask);
    var askNote = document.createElement("span");
    askNote.textContent = " ask";
    ask.appendChild(askNote);
    article.appendChild(ask);

    var model = document.createElement("p");
    model.className = "map-card-line";
    model.textContent =
      "Middle " +
      money(deal.mid) +
      " · 80% " +
      money(deal.lo80) +
      " to " +
      money(deal.hi80);
    article.appendChild(model);

    var saving = document.createElement("p");
    saving.className = "map-card-line map-saving";
    if (deal.cs_usd !== null && deal.cs_usd > 0) {
      saving.textContent =
        "Saves " + money(deal.cs_usd) + "/mo below the 80% range";
      saving.classList.add("is-good");
    } else if (deal.cs_usd !== null && deal.cs_usd < 0) {
      saving.textContent = money(-deal.cs_usd) + "/mo above the 80% range";
    } else {
      saving.textContent = "No saving against the 80% range";
    }
    article.appendChild(saving);

    var gap = document.createElement("p");
    gap.className = "map-card-line";
    if (deal.gap_pct !== null && Math.abs(deal.gap_pct) < 0.5) {
      gap.textContent = "At the middle estimate";
    } else if (deal.gap_pct !== null && deal.gap_pct > 0) {
      gap.textContent = deal.gap_pct.toFixed(0) + "% under the middle";
    } else if (deal.gap_pct !== null) {
      gap.textContent = Math.abs(deal.gap_pct).toFixed(0) + "% over the middle";
    } else {
      gap.textContent = "Middle gap not stated";
    }
    article.appendChild(gap);

    var facts = [
      bedsLabel(deal.beds),
      trimNumber(deal.baths) ? trimNumber(deal.baths) + " ba" : null,
      trimNumber(deal.sqft) ? trimNumber(deal.sqft) + " ft²" : null,
      trimNumber(deal.floor) ? "floor " + trimNumber(deal.floor) : null,
      deal.pet || null,
    ].filter(Boolean);
    var features = document.createElement("p");
    features.className = "map-card-line map-card-facts";
    features.textContent = facts.join(" · ");
    article.appendChild(features);

    var listed = document.createElement("p");
    listed.className = "map-card-line";
    listed.textContent =
      deal.dom === null || deal.dom === undefined
        ? "Days listed not stated"
        : deal.dom + (deal.dom === 1 ? " day listed" : " days listed");
    article.appendChild(listed);

    if (deal.cautions && deal.cautions.length) {
      var chips = document.createElement("p");
      chips.className = "map-card-chips";
      deal.cautions.forEach(function (label) {
        var chip = document.createElement("span");
        chip.className = "chip warn-chip";
        chip.textContent = label;
        chips.appendChild(chip);
      });
      article.appendChild(chips);
    }

    var links = document.createElement("p");
    links.className = "map-card-links";
    if (deal.href) {
      var page = document.createElement("a");
      page.href = deal.href;
      page.textContent = "Listing page";
      links.appendChild(page);
    }
    if (deal.se) {
      var street = document.createElement("a");
      street.href = deal.se;
      street.target = "_blank";
      street.rel = "noopener noreferrer";
      street.textContent = "StreetEasy ↗";
      links.appendChild(street);
    }
    if (links.firstChild) article.appendChild(links);
    return article;
  }

  function summaryItem(deal) {
    var item = document.createElement("li");
    var link = document.createElement("a");
    link.href = deal.href || "#";
    link.textContent = deal.addr || "Listing";
    if (deal.unit) link.textContent += " · " + deal.unit;
    item.appendChild(link);
    var detail = document.createElement("span");
    detail.className = "map-summary-detail";
    var bits = [money(deal.ask)];
    if (deal.hood) bits.push(deal.hood);
    detail.textContent = " " + bits.join(" · ");
    item.appendChild(detail);
    return item;
  }

  function renderSummary() {
    if (!cardsEl || selected) return;
    var visible = pins
      .filter(pinVisible)
      .sort(function (a, b) {
        return a.rank - b.rank;
      })
      .slice(0, 5);
    if (hintEl) hintEl.hidden = false;
    var children = [];
    if (visible.length) {
      var heading = document.createElement("h2");
      heading.className = "deals-map-detail-head";
      heading.textContent = "Top 5 in view";
      children.push(heading);
      var list = document.createElement("ol");
      list.className = "deals-map-top";
      visible.forEach(function (pin) {
        list.appendChild(summaryItem(pin.deals[0]));
      });
      children.push(list);
    } else {
      var empty = document.createElement("p");
      empty.className = "note";
      empty.textContent = "No deal pin is in view. Zoom out with Fit.";
      children.push(empty);
    }
    setChildren(cardsEl, children);
  }

  function renderDetail(pin) {
    if (!cardsEl) return;
    if (hintEl) hintEl.hidden = true;
    var children = [];
    var heading = document.createElement("h2");
    heading.className = "deals-map-detail-head";
    heading.textContent =
      pin.deals.length > 1
        ? pin.deals.length + " deals in this building"
        : "Deal detail";
    children.push(heading);
    pin.deals.forEach(function (deal) {
      children.push(card(deal));
    });
    setChildren(cardsEl, children);
  }

  function select(pin) {
    if (selected) selected.group.classList.remove("pin-selected");
    selected = pin;
    pin.group.classList.add("pin-selected");
    // Bring the selected building's pin above its neighbours.
    if (pin.group.parentNode) pin.group.parentNode.appendChild(pin.group);
    renderDetail(pin);
  }

  function clearSelection() {
    if (selected) selected.group.classList.remove("pin-selected");
    selected = null;
    renderSummary();
  }

  function closestPin(node) {
    var current = node;
    while (current && current !== svg) {
      if (current.__pin) return current;
      current = current.parentNode;
    }
    return null;
  }

  function textBlock(tag, className, text) {
    var node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
  }

  function showTip(pin, clientX, clientY) {
    if (!tip) return;
    var deal = pin.deals[0];
    var count = pin.deals.length;
    var title = deal.addr || "Listing";
    if (deal.unit) title += " · " + deal.unit;
    var children = [
      textBlock("div", "tip-title", title),
      textBlock("div", "tip-line", money(deal.ask) + " ask"),
      textBlock("div", "tip-line", "Middle " + money(deal.mid)),
    ];
    if (deal.cs_usd !== null && deal.cs_usd > 0) {
      children.push(
        textBlock("div", "tip-line", "Saves " + money(deal.cs_usd) + "/mo")
      );
    }
    if (count > 1) {
      children.push(textBlock("div", "tip-title", count + " deals in building"));
    }
    setChildren(tip, children);
    tip.hidden = false;
    var rect = vp.getBoundingClientRect();
    var left = clientX - rect.left + 12;
    var top = clientY - rect.top + 12;
    if (left + tip.offsetWidth > vp.clientWidth - 6) {
      left = clientX - rect.left - tip.offsetWidth - 12;
    }
    if (top + tip.offsetHeight > vp.clientHeight - 6) {
      top = clientY - rect.top - tip.offsetHeight - 12;
    }
    tip.style.left = Math.max(4, left) + "px";
    tip.style.top = Math.max(4, top) + "px";
  }

  function hideTip() {
    if (tip) tip.hidden = true;
  }

  // --- Viewport and interaction -------------------------------------------

  function measure() {
    vpW = vp.clientWidth || 0;
    vpH = vp.clientHeight || 0;
    if (!vpW || !vpH) return false;
    svg.setAttribute("viewBox", "0 0 " + vpW + " " + vpH);
    return true;
  }

  function anchorAt(anchor, sx, sy) {
    // Put a world point back under a viewport pixel for the current bearing,
    // zoom and center constraints.
    var ux = sx - vpW / 2;
    var uy = sy - vpH / 2;
    cx = anchor.x - (ux * cosB + uy * sinB) / worldPx;
    cy = anchor.y - (-ux * sinB + uy * cosB) / worldPx;
    clampCenter();
  }

  function zoomAround(px, py, factor) {
    var target = clamp(zoom + Math.log(factor) / Math.LN2, MIN_ZOOM, MAX_ZOOM);
    if (target === zoom) return;
    var anchor = unproject(px, py);
    zoom = target;
    worldPx = TILE_PX * Math.pow(2, zoom);
    anchorAt(anchor, px, py);
    requestRender();
  }

  function pointerIds() {
    return Object.keys(pointers);
  }

  function pinchSetup() {
    var ids = pointerIds();
    if (ids.length < 2) {
      pinch = null;
      return;
    }
    var a = pointers[ids[0]];
    var b = pointers[ids[1]];
    var rect = vp.getBoundingClientRect();
    var midX = (a.x + b.x) / 2 - rect.left;
    var midY = (a.y + b.y) / 2 - rect.top;
    pinch = {
      distance: Math.sqrt(
        (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)
      ),
      angle: Math.atan2(b.y - a.y, b.x - a.x),
      prevAngle: Math.atan2(b.y - a.y, b.x - a.x),
      bearing: bearing,
      anchor: unproject(midX, midY),
      zoom: zoom,
      pending: 0,
      twist: false,
    };
  }

  function normalizeAngle(radians) {
    var turned = radians % (Math.PI * 2);
    if (turned > Math.PI) turned -= Math.PI * 2;
    if (turned <= -Math.PI) turned += Math.PI * 2;
    return turned;
  }

  function pinchUpdate() {
    if (!pinch) return;
    var ids = pointerIds();
    if (ids.length < 2) return;
    var a = pointers[ids[0]];
    var b = pointers[ids[1]];
    var rect = vp.getBoundingClientRect();
    var midX = (a.x + b.x) / 2 - rect.left;
    var midY = (a.y + b.y) / 2 - rect.top;
    var distance = Math.sqrt(
      (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)
    );
    if (!pinch.distance || !distance) return;
    // Twist the map only after the fingers have turned past a small deadzone,
    // so a plain pinch does not wobble it. Accumulate per-event turns so the
    // rotation follows the fingers smoothly and back again.
    var angle = Math.atan2(b.y - a.y, b.x - a.x);
    var turned = normalizeAngle(angle - pinch.prevAngle);
    pinch.prevAngle = angle;
    var rotateBy = 0;
    if (!pinch.twist) {
      pinch.pending += turned;
      if (Math.abs(pinch.pending) > TWIST_DEADZONE_RAD) {
        pinch.twist = true;
        rotateBy =
          pinch.pending -
          (pinch.pending > 0 ? TWIST_DEADZONE_RAD : -TWIST_DEADZONE_RAD);
      }
    } else {
      rotateBy = turned;
    }
    if (rotateBy) {
      setBearing(bearing + (rotateBy * 180) / Math.PI);
    }
    var target = clamp(
      pinch.zoom + Math.log(distance / pinch.distance) / Math.LN2,
      MIN_ZOOM,
      MAX_ZOOM
    );
    zoom = target;
    worldPx = TILE_PX * Math.pow(2, zoom);
    anchorAt(pinch.anchor, midX, midY);
    requestRender();
  }

  function onPointerDown(event) {
    if (event.pointerType === "mouse") {
      if (event.button === 2 || (event.button === 0 && event.shiftKey)) {
        rotate = {
          id: event.pointerId,
          x: event.clientX,
          bearing: bearing,
          button: event.button,
          moved: false,
        };
        drag = null;
        return;
      }
      if (event.button !== 0) return;
    }
    pointers[event.pointerId] = {
      x: event.clientX,
      y: event.clientY,
      type: event.pointerType,
    };
    pointerCount = pointerIds().length;
    if (pointerCount === 1) {
      drag = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        cx: cx,
        cy: cy,
        moved: false,
      };
      pinch = null;
    } else if (pointerCount === 2) {
      drag = null;
      pinchSetup();
    }
  }

  function onPointerMove(event) {
    if (rotate && event.pointerId === rotate.id) {
      var rdx = event.clientX - rotate.x;
      if (!rotate.moved && Math.abs(rdx) < DRAG_SLOP) return;
      rotate.moved = true;
      if (rotate.button === 2) rightDragMoved = true;
      hideTip();
      setBearing(rotate.bearing + rdx * 0.4);
      requestRender();
      return;
    }
    var pointer = pointers[event.pointerId];
    if (!pointer) return;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    if (pointerCount >= 2 && pinch) {
      pinchUpdate();
      return;
    }
    if (!drag || event.pointerId !== drag.id) return;
    var dx = event.clientX - drag.x;
    var dy = event.clientY - drag.y;
    if (!drag.moved && Math.sqrt(dx * dx + dy * dy) < DRAG_SLOP) return;
    drag.moved = true;
    hideTip();
    // Drag the map under the pointer: move the center by the drag delta taken
    // back through the rotation.
    cx = drag.cx - (dx * cosB + dy * sinB) / worldPx;
    cy = drag.cy - (-dx * sinB + dy * cosB) / worldPx;
    clampCenter();
    requestRender();
  }

  function onPointerEnd(event) {
    if (rotate && event.pointerId === rotate.id) {
      if (rotate.moved) {
        suppressClick = true;
        window.setTimeout(function () {
          suppressClick = false;
        }, 60);
      }
      if (rotate.button === 2 && rotate.moved) {
        window.setTimeout(function () {
          rightDragMoved = false;
        }, 500);
      }
      rotate = null;
      return;
    }
    if (!(event.pointerId in pointers)) return;
    var moved = drag && drag.id === event.pointerId && drag.moved;
    delete pointers[event.pointerId];
    pointerCount = pointerIds().length;
    if (moved) {
      suppressClick = true;
      window.setTimeout(function () {
        suppressClick = false;
      }, 60);
    }
    if (pointerCount < 2) pinch = null;
    if (pointerCount === 1) {
      var id = pointerIds()[0];
      var rest = pointers[id];
      drag = {
        id: id,
        x: rest.x,
        y: rest.y,
        cx: cx,
        cy: cy,
        moved: false,
      };
    } else if (pointerCount === 0) {
      drag = null;
    }
  }

  function wireControls() {
    vp.addEventListener(
      "wheel",
      function (event) {
        event.preventDefault();
        var rect = vp.getBoundingClientRect();
        var step =
          event.deltaMode === 1 ? 0.05 : event.deltaMode === 2 ? 0.5 : 0.0016;
        var factor = clamp(Math.exp(-event.deltaY * step), 0.5, 2);
        zoomAround(event.clientX - rect.left, event.clientY - rect.top, factor);
      },
      { passive: false }
    );

    vp.querySelectorAll(".map-zoom").forEach(function (button) {
      button.addEventListener("click", function () {
        var kind = button.getAttribute("data-zoom");
        if (kind === "fit") {
          clearSelection();
          applyFit();
          requestRender();
        } else {
          zoomAround(vpW / 2, vpH / 2, kind === "in" ? 2 : 0.5);
        }
      });
    });

    compassButton = vp.querySelector('[data-map="compass"]');
    compassIcon = vp.querySelector(".map-compass-icon");
    if (compassButton) {
      compassButton.addEventListener("click", function () {
        // North up first, then the Manhattan grid, so one button does both.
        setBearing(Math.abs(bearing) > 0.5 ? 0 : MANHATTAN_BEARING);
        requestRender();
      });
    }
    [
      ["rot-ccw", -ROTATE_STEP],
      ["rot-cw", ROTATE_STEP],
    ].forEach(function (pair) {
      var button = vp.querySelector('[data-map="' + pair[0] + '"]');
      if (!button) return;
      button.addEventListener("click", function () {
        setBearing(bearing + pair[1]);
        requestRender();
      });
    });

    vp.addEventListener("contextmenu", function (event) {
      // A right-button drag rotates; a plain right-click still opens the menu.
      if (rightDragMoved) {
        event.preventDefault();
        rightDragMoved = false;
      }
    });

    function isTypingTarget(target) {
      if (!target) return false;
      var tag = target.tagName ? target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "select" || tag === "textarea") return true;
      return target.isContentEditable === true;
    }

    window.addEventListener("keydown", function (event) {
      if (event.defaultPrevented) return;
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (isTypingTarget(event.target)) return;
      var key = event.key;
      if (key === "[" || key === "q" || key === "Q") {
        setBearing(bearing - ROTATE_STEP);
      } else if (key === "]" || key === "e" || key === "E") {
        setBearing(bearing + ROTATE_STEP);
      } else if (key === "n" || key === "N") {
        setBearing(0);
      } else {
        return;
      }
      event.preventDefault();
      requestRender();
    });

    vp.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerup", onPointerEnd);
    window.addEventListener("pointercancel", onPointerEnd);

    pinLayer.addEventListener("click", function (event) {
      if (suppressClick) return;
      var group = closestPin(event.target);
      if (!group) return;
      event.stopPropagation();
      select(group.__pin);
    });

    pinLayer.addEventListener("pointermove", function (event) {
      if (event.pointerType === "touch") return;
      if (drag && drag.moved) return;
      var group = closestPin(event.target);
      if (group) showTip(group.__pin, event.clientX, event.clientY);
      else hideTip();
    });
    pinLayer.addEventListener("pointerleave", hideTip);

    svg.addEventListener("click", function (event) {
      if (suppressClick) return;
      if (!closestPin(event.target)) clearSelection();
    });

    function onResize() {
      if (!measure()) return;
      requestRender();
    }
    if (window.ResizeObserver) {
      new window.ResizeObserver(onResize).observe(vp);
    } else {
      window.addEventListener("resize", onResize);
    }
  }

  function start() {
    buildPins();
    fitBox = fitFor(pins);
    function ready() {
      if (!measure()) {
        requestAnimationFrame(ready);
        return;
      }
      applyFit();
      wireTheme();
      wireControls();
      renderAll();
    }
    ready();
  }

  start();
})();
