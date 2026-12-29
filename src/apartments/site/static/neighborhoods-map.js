// The Neighborhoods page (`/neighborhoods`): StreetEasy's area boundaries as SVG
// paths over the Esri tiles the Deals map uses (deals-map.js), north up. Paths are
// built once in pixels at zoom BASE_ZOOM around an origin in the city; panning and
// zooming only change their group's transform. Areas arrive parents first, so an area
// inside another paints on top and takes the pointer. The address's #id is the
// selection, which makes every area a link.
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var TILE_PX = 256;
  var MIN_ZOOM = 9;
  var MAX_ZOOM = 19;
  var BASE_ZOOM = 14;
  var BASE_PX = TILE_PX * Math.pow(2, BASE_ZOOM);
  var DRAG_SLOP = 4;
  var LABEL_CHAR_PX = 6.4;
  var LABEL_H = 15;
  // From this zoom an area that its child areas cover leaves the labels to them.
  var COVERED_MAX_ZOOM = 13;
  var ALL_LABELS_ZOOM = 15;
  var THEME_KEY = "nyc-rents-map-theme"; // shared with the Deals map

  var vp = document.querySelector(".hood-map");
  if (!vp) return;
  var svg = vp.querySelector(".deals-map-svg");
  var tilesEl = vp.querySelector(".deals-map-tiles");
  var tip = vp.querySelector(".deals-map-tip");
  var statusEl = vp.querySelector(".deals-map-status");
  var themeButton = vp.querySelector('[data-map="theme"]');
  var detail = document.querySelector(".hood-detail");
  var hint = detail.firstElementChild;
  var filter = document.getElementById("hood-filter");
  var shapes = element("g", { class: "hood-shapes" });
  var labels = element("g", { class: "hood-labels" });
  var outline = element("path", { class: "hood-outline", d: "" });

  var areas = [];
  var bySize = [];
  var byId = Object.create(null);
  var selected = null;
  var originX = lonToX(-73.95);
  var originY = latToY(40.72);
  var cx = originX;
  var cy = originY;
  var zoom = 11;
  var vpW = 0;
  var vpH = 0;
  var raf = 0;
  var tiles = Object.create(null);
  var wanted = Object.create(null);
  var pointers = Object.create(null);
  var gesture = null;
  var moved = false;

  function element(name, attrs) {
    var node = document.createElementNS(SVG, name);
    Object.keys(attrs).forEach(function (key) {
      node.setAttribute(key, attrs[key]);
    });
    return node;
  }

  function html(name, text, className) {
    var node = document.createElement(name);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  function lonToX(lon) {
    return (lon + 180) / 360;
  }

  function latToY(lat) {
    var rad = (lat * Math.PI) / 180;
    return (1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2;
  }

  function worldPx() {
    return TILE_PX * Math.pow(2, zoom);
  }

  // --- Areas ---------------------------------------------------------------

  // Google's encoded polyline: signed steps of 1e-5 degrees, latitude first.
  function decode(text) {
    var points = [];
    var at = 0;
    var lat = 0;
    var lon = 0;
    function step() {
      var value = 0;
      var shift = 0;
      var byte;
      do {
        byte = text.charCodeAt(at++) - 63;
        value |= (byte & 31) << shift;
        shift += 5;
      } while (byte >= 32);
      return value & 1 ? ~(value >> 1) : value >> 1;
    }
    while (at < text.length) {
      lat += step();
      lon += step();
      points.push([lonToX(lon / 1e5), latToY(lat / 1e5)]);
    }
    return points;
  }

  function addArea(area) {
    var ring = decode(area.boundary);
    var xs = ring.map(function (p) { return p[0]; });
    var ys = ring.map(function (p) { return p[1]; });
    area.box = {
      x0: Math.min.apply(null, xs),
      x1: Math.max.apply(null, xs),
      y0: Math.min.apply(null, ys),
      y1: Math.max.apply(null, ys),
    };
    area.size = (area.box.x1 - area.box.x0) * (area.box.y1 - area.box.y0);
    area.lx = lonToX(area.label[0]);
    area.ly = latToY(area.label[1]);
    area.path = element("path", {
      class: "hood-area hood-c" + area.color,
      d:
        "M" +
        ring
          .map(function (p) {
            return (
              ((p[0] - originX) * BASE_PX).toFixed(1) +
              " " +
              ((p[1] - originY) * BASE_PX).toFixed(1)
            );
          })
          .join("L") +
        "Z",
    });
    area.path.__area = area;
    shapes.appendChild(area.path);
    area.text = element("text", { class: "hood-label", display: "none" });
    area.text.textContent = area.name;
    labels.appendChild(area.text);
    byId[area.id] = area;
  }

  function where(area) {
    var parent = byId[area.inside];
    return area.borough + (parent ? " · inside " + parent.name : "");
  }

  function areaLinks(list) {
    var line = html("p", "Contains ", "note");
    list.forEach(function (area, index) {
      if (index) line.appendChild(document.createTextNode(", "));
      var link = html("a", area.name);
      link.href = "#" + area.id;
      line.appendChild(link);
    });
    return line;
  }

  function select(area) {
    if (selected) selected.path.classList.remove("is-selected");
    selected = area;
    while (detail.firstChild) detail.removeChild(detail.firstChild);
    document.querySelectorAll(".hood-list a").forEach(function (link) {
      if (area && link.getAttribute("href") === "#" + area.id) {
        link.setAttribute("aria-current", "true");
      } else {
        link.removeAttribute("aria-current");
      }
    });
    outline.setAttribute("d", area ? area.path.getAttribute("d") : "");
    if (area) {
      area.path.classList.add("is-selected");
      var inside = areas.filter(function (a) { return a.inside === area.id; });
      detail.appendChild(html("h2", area.name, "deals-map-detail-head"));
      detail.appendChild(html("p", where(area)));
      if (inside.length) detail.appendChild(areaLinks(inside));
    } else {
      detail.appendChild(hint);
    }
    requestRender();
  }

  function selectFromAddress() {
    var area = byId[location.hash.slice(1)] || null;
    select(area);
    if (area) {
      fit([area], 16);
      vp.scrollIntoView({ block: "nearest" });
    }
  }

  // --- Drawing -------------------------------------------------------------

  function makeTile(key, z, x, y) {
    var img = document.createElement("img");
    img.className = "map-tile";
    img.draggable = false;
    img.alt = "";
    img.referrerPolicy = "origin";
    img.__tile = { z: z, x: x, y: y, done: false };
    img.onload = img.onerror = function () {
      img.__tile.done = true;
      dropOldTiles();
    };
    img.src = vp.dataset.tiles
      .replace("{z}", z)
      .replace("{x}", x)
      .replace("{y}", y);
    tilesEl.appendChild(img);
    tiles[key] = img;
  }

  // The last zoom's tiles stay underneath until the new ones have loaded.
  function dropOldTiles() {
    var waiting = Object.keys(wanted).some(function (key) {
      return !tiles[key].__tile.done;
    });
    if (waiting) return;
    Object.keys(tiles).forEach(function (key) {
      if (wanted[key]) return;
      tilesEl.removeChild(tiles[key]);
      delete tiles[key];
    });
  }

  function renderTiles() {
    var world = worldPx();
    var z = Math.round(zoom);
    var count = Math.pow(2, z);
    var x1 = Math.floor((cx + vpW / 2 / world) * count);
    var y1 = Math.floor((cy + vpH / 2 / world) * count);
    wanted = Object.create(null);
    for (var y = Math.floor((cy - vpH / 2 / world) * count); y <= y1; y++) {
      for (var x = Math.floor((cx - vpW / 2 / world) * count); x <= x1; x++) {
        var key = z + "/" + x + "/" + y;
        wanted[key] = true;
        if (!tiles[key]) makeTile(key, z, x, y);
      }
    }
    Object.keys(tiles).forEach(function (key) {
      var img = tiles[key];
      var tile = img.__tile;
      var n = Math.pow(2, tile.z);
      img.style.zIndex = tile.z === z ? 1 : 0;
      // A hair over one tile hides seams between separately scaled images.
      img.style.width = img.style.height = (world / n + 0.6).toFixed(2) + "px";
      img.style.transform =
        "translate(" +
        Math.floor(vpW / 2 + (tile.x / n - cx) * world) +
        "px," +
        Math.floor(vpH / 2 + (tile.y / n - cy) * world) +
        "px)";
    });
    dropOldTiles();
  }

  // Selected area first, then the largest; a label that would cover one already
  // placed, or that is much wider than its area, waits for a closer zoom.
  function renderLabels() {
    var world = worldPx();
    var placed = [];
    var rest = bySize.filter(function (area) { return area !== selected; });
    (selected ? [selected] : []).concat(rest).forEach(function (area) {
      var x = vpW / 2 + (area.lx - cx) * world;
      var y = vpH / 2 + (area.ly - cy) * world;
      var half = (area.name.length * LABEL_CHAR_PX) / 2;
      var show =
        x > -half && x < vpW + half && y > -LABEL_H && y < vpH + LABEL_H;
      if (show && area !== selected) {
        show =
          !(area.covered && zoom >= COVERED_MAX_ZOOM) &&
          (zoom >= ALL_LABELS_ZOOM ||
            2 * half < 1.2 * (area.box.x1 - area.box.x0) * world) &&
          !placed.some(function (p) {
            return (
              Math.abs(p.x - x) < p.half + half && Math.abs(p.y - y) < LABEL_H
            );
          });
      }
      if (show) {
        placed.push({ x: x, y: y, half: half });
        area.text.removeAttribute("display");
        area.text.setAttribute("x", x.toFixed(1));
        area.text.setAttribute("y", y.toFixed(1));
        area.text.classList.toggle("is-selected", area === selected);
      } else {
        area.text.setAttribute("display", "none");
      }
    });
  }

  function render() {
    raf = 0;
    if (!vpW || !vpH) return;
    var world = worldPx();
    shapes.setAttribute(
      "transform",
      "translate(" +
        (vpW / 2 + (originX - cx) * world).toFixed(2) +
        " " +
        (vpH / 2 + (originY - cy) * world).toFixed(2) +
        ") scale(" +
        world / BASE_PX +
        ")"
    );
    renderTiles();
    renderLabels();
  }

  function requestRender() {
    if (!raf) raf = requestAnimationFrame(render);
  }

  // --- View ----------------------------------------------------------------

  function fit(list, maxZoom) {
    var x0 = Math.min.apply(null, list.map(function (a) { return a.box.x0; }));
    var x1 = Math.max.apply(null, list.map(function (a) { return a.box.x1; }));
    var y0 = Math.min.apply(null, list.map(function (a) { return a.box.y0; }));
    var y1 = Math.max.apply(null, list.map(function (a) { return a.box.y1; }));
    var scale = Math.min(vpW / (x1 - x0), vpH / (y1 - y0)) * 0.9;
    zoom = clamp(Math.log(scale / TILE_PX) / Math.LN2, MIN_ZOOM, maxZoom);
    cx = (x0 + x1) / 2;
    cy = (y0 + y1) / 2;
    requestRender();
  }

  // Zoom while the point at (sx, sy) in the viewport stays where it is.
  function zoomAround(sx, sy, nextZoom) {
    var before = worldPx();
    var px = cx + (sx - vpW / 2) / before;
    var py = cy + (sy - vpH / 2) / before;
    zoom = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
    cx = clamp(px - (sx - vpW / 2) / worldPx(), 0, 1);
    cy = clamp(py - (sy - vpH / 2) / worldPx(), 0, 1);
    requestRender();
  }

  // One finger or the mouse drags; two fingers drag and zoom around their middle.
  function touchState() {
    var ids = Object.keys(pointers);
    var rect = vp.getBoundingClientRect();
    var a = pointers[ids[0]];
    var b = pointers[ids[1]] || a;
    return {
      count: ids.length,
      x: (a.x + b.x) / 2 - rect.left,
      y: (a.y + b.y) / 2 - rect.top,
      spread: Math.hypot(a.x - b.x, a.y - b.y),
    };
  }

  function onPointerDown(event) {
    if (event.target.closest("button, a")) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    if (!Object.keys(pointers).length) moved = false;
    pointers[event.pointerId] = { x: event.clientX, y: event.clientY };
    gesture = touchState();
  }

  function onPointerMove(event) {
    if (!pointers[event.pointerId]) return;
    pointers[event.pointerId] = { x: event.clientX, y: event.clientY };
    var next = touchState();
    var dx = next.x - gesture.x;
    var dy = next.y - gesture.y;
    if (!moved && next.count === 1 && Math.hypot(dx, dy) < DRAG_SLOP) return;
    moved = true;
    tip.hidden = true;
    cx = clamp(cx - dx / worldPx(), 0, 1);
    cy = clamp(cy - dy / worldPx(), 0, 1);
    if (next.count === 2 && gesture.spread > 0 && next.spread > 0) {
      zoomAround(
        next.x,
        next.y,
        zoom + Math.log(next.spread / gesture.spread) / Math.LN2
      );
    }
    gesture = next;
    requestRender();
  }

  function onPointerEnd(event) {
    if (!pointers[event.pointerId]) return;
    delete pointers[event.pointerId];
    if (Object.keys(pointers).length) gesture = touchState();
  }

  function onHover(event) {
    var area = event.target.__area;
    if (!area || event.pointerType === "touch" || event.buttons) {
      tip.hidden = true;
      return;
    }
    tip.textContent = "";
    tip.appendChild(html("div", area.name, "tip-line"));
    tip.appendChild(html("div", where(area), "tip-title"));
    tip.hidden = false;
    var rect = vp.getBoundingClientRect();
    var x = event.clientX - rect.left + 14;
    var y = event.clientY - rect.top + 14;
    if (x + tip.offsetWidth > vpW - 4) x -= tip.offsetWidth + 28;
    if (y + tip.offsetHeight > vpH - 4) y -= tip.offsetHeight + 28;
    tip.style.left = Math.max(4, x) + "px";
    tip.style.top = Math.max(4, y) + "px";
  }

  // --- Controls ------------------------------------------------------------

  function wireTheme() {
    var query = window.matchMedia("(prefers-color-scheme: dark)");
    var saved = null;
    try {
      saved = window.localStorage.getItem(THEME_KEY);
    } catch (error) {
      // Private browsing can refuse storage: follow the device.
    }
    function dark() {
      return saved ? saved === "dark" : query.matches;
    }
    function apply() {
      vp.classList.toggle("map-dark", dark());
      vp.classList.toggle("map-light", !dark());
      themeButton.textContent = dark() ? "Light" : "Dark";
      themeButton.setAttribute("aria-pressed", String(dark()));
      themeButton.title = "Switch to " + (dark() ? "light" : "dark") + " map";
    }
    themeButton.addEventListener("click", function () {
      saved = dark() ? "light" : "dark";
      try {
        window.localStorage.setItem(THEME_KEY, saved);
      } catch (error) {
        // The switch still holds for this page view.
      }
      apply();
    });
    query.addEventListener("change", apply);
    apply();
  }

  function wireFilter() {
    var sections = Array.from(document.querySelectorAll(".hood-list section"));
    filter.addEventListener("input", function () {
      var words = filter.value.trim().toLowerCase();
      var any = false;
      sections.forEach(function (section) {
        var shown = 0;
        section.querySelectorAll("li").forEach(function (item) {
          item.hidden = item.textContent.toLowerCase().indexOf(words) < 0;
          if (!item.hidden) shown++;
        });
        section.hidden = !shown;
        section.querySelector(".hood-count").textContent = shown;
        any = any || shown > 0;
      });
      document.querySelector(".hood-none").hidden = any;
    });
    filter.addEventListener("keydown", function (event) {
      if (event.key !== "Enter") return;
      var first = document.querySelector(
        ".hood-list section:not([hidden]) li:not([hidden]) a"
      );
      if (first) first.click();
    });
    // The address does not change when the selected area's link is used again.
    document.querySelector(".hood-list").addEventListener("click", function (event) {
      if (event.target.hash && event.target.hash === location.hash) selectFromAddress();
    });
  }

  function wireMap() {
    vp.addEventListener(
      "wheel",
      function (event) {
        event.preventDefault();
        var rect = vp.getBoundingClientRect();
        var step = event.deltaMode ? 0.07 : 0.0023;
        zoomAround(
          event.clientX - rect.left,
          event.clientY - rect.top,
          zoom - clamp(event.deltaY * step, -1, 1)
        );
      },
      { passive: false }
    );
    vp.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerEnd);
    window.addEventListener("pointercancel", onPointerEnd);
    svg.addEventListener("pointermove", onHover);
    svg.addEventListener("pointerleave", function () {
      tip.hidden = true;
    });
    svg.addEventListener("click", function (event) {
      if (moved) return;
      var area = event.target.__area || null;
      // replaceState fires no hashchange, so a click never moves the map.
      history.replaceState(
        null,
        "",
        location.pathname + (area ? "#" + area.id : "")
      );
      select(area);
    });
    vp.querySelectorAll("[data-zoom]").forEach(function (button) {
      button.addEventListener("click", function () {
        var kind = button.dataset.zoom;
        if (kind === "fit") fit(areas, MAX_ZOOM);
        else zoomAround(vpW / 2, vpH / 2, zoom + (kind === "in" ? 1 : -1));
      });
    });
    window.addEventListener("hashchange", selectFromAddress);
  }

  function measure() {
    vpW = vp.clientWidth;
    vpH = vp.clientHeight;
    svg.setAttribute("viewBox", "0 0 " + vpW + " " + vpH);
  }

  function start(data) {
    areas = data.areas;
    areas.forEach(addArea);
    shapes.appendChild(outline);
    bySize = areas.slice().sort(function (a, b) { return b.size - a.size; });
    svg.appendChild(shapes);
    svg.appendChild(labels);
    measure();
    fit(areas, MAX_ZOOM);
    wireMap();
    wireFilter();
    selectFromAddress();
    new ResizeObserver(function () {
      measure();
      requestRender();
    }).observe(vp);
    statusEl.textContent = areas.length + " areas";
  }

  wireTheme();
  fetch(vp.dataset.areas)
    .then(function (response) {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    })
    .then(start)
    .catch(function (error) {
      statusEl.textContent = "The boundaries did not load. Reload the page to try again.";
      console.error(error);
    });
})();
