// The Deals map (`/deals?view=map`). It draws a small, self-hosted vector basemap
// (nyc-basemap.json: borough shorelines, parks, major streets and subway complexes)
// and the filtered deals on top, all in the same SVG pixel grid. Pins group by
// building, the initial viewBox fits the matching pins, and wheel/drag/buttons zoom
// and pan. Everything is created with the DOM API and CSS classes, so the site's
// strict CSP holds. Without this script the page still carries the map data and the
// List view link.
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var PIN_PX = 4.6;
  var PIN_TOP_PX = 6.2;
  var PIN_MULTI_PX = 6.0;
  var HALO_PX = 2.4;
  var HIT_PX = 15;
  var LABEL_PX = 9;
  var STREET_ZOOM = 2.2;
  var SUBWAY_ZOOM = 2.2;
  var LABEL_ZOOM = 3.2;
  var MAX_ZOOM = 40;

  var block = document.getElementById("deals-map-data");
  var svg = document.querySelector(".deals-map-svg");
  var vp = document.querySelector(".deals-map-vp");
  if (!block || !svg || !vp) return;
  var data;
  try {
    data = JSON.parse(block.textContent);
  } catch (error) {
    return;
  }
  if (!data || !data.basemap_url || !data.points) return;

  var tip = vp.querySelector(".deals-map-tip");
  var statusEl = vp.querySelector(".deals-map-status");
  var cardsEl = document.querySelector(".deals-map-cards");
  var hintEl = document.querySelector(".deals-map-hint");
  var proj = null;
  var aspect = 1;
  var vb = { x: 0, y: 0, w: 0, h: 0 };
  var fitBox = null;
  var pins = [];
  var labels = [];
  var streets = null;
  var subways = null;
  var pinLayer = null;
  var selected = null;
  var drag = null;
  var suppressClick = false;
  var chromeTimer = 0;

  if (statusEl) statusEl.textContent = "Loading map…";

  fetch(data.basemap_url, { credentials: "same-origin" })
    .then(function (response) {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    })
    .then(function (basemap) {
      proj = basemap.proj;
      aspect = proj.w / proj.h;
      build(basemap);
    })
    .catch(function () {
      if (statusEl) statusEl.textContent = "The map could not load. Use the List view.";
    });

  function element(name, attrs) {
    var node = document.createElementNS(SVG, name);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, attrs[key]);
      });
    }
    return node;
  }

  function build(basemap) {
    var land = element("g", { class: "map-layer map-land-layer" });
    (basemap.coastlines || []).forEach(function (path) {
      land.appendChild(
        element("path", {
          d: path,
          class: "map-land",
          "vector-effect": "non-scaling-stroke",
        })
      );
    });
    svg.appendChild(land);

    var parks = element("g", { class: "map-layer map-parks" });
    (basemap.parks || []).forEach(function (path) {
      parks.appendChild(element("path", { d: path, class: "map-park" }));
    });
    svg.appendChild(parks);

    streets = element("path", {
      d: basemap.streets || "",
      class: "map-street",
      "vector-effect": "non-scaling-stroke",
    });
    svg.appendChild(streets);

    subways = element("g", { class: "map-layer map-subways" });
    (basemap.subways || []).forEach(function (stop) {
      var dot = element("circle", {
        cx: stop[0],
        cy: stop[1],
        class: "map-subway-dot",
      });
      var title = element("title");
      title.textContent = stop[2] + (stop[3] ? " · " + stop[3] : "");
      dot.appendChild(title);
      subways.appendChild(dot);
      var label = element("text", {
        class: "map-subway-label",
        "text-anchor": "start",
      });
      label.textContent = stop[2];
      subways.appendChild(label);
      labels.push({ node: label, x: stop[0], y: stop[1], text: stop[2] });
    });
    svg.appendChild(subways);

    pinLayer = element("g", { class: "map-layer map-pins" });
    svg.appendChild(pinLayer);

    buildPins();
    fitBox = fitFor(pins);
    setBox(cloneBox(fitBox), true);
    wireControls();
  }

  function project(lat, lon) {
    return {
      x: (lon - proj.lon_min) * proj.px_per_lon,
      y: (proj.lat_max - lat) * proj.px_per_lat,
    };
  }

  function buildPins() {
    var groups = {};
    data.points.forEach(function (point) {
      var key = point.lat.toFixed(5) + "," + point.lon.toFixed(5);
      var pin = groups[key];
      if (!pin) {
        var at = project(point.lat, point.lon);
        pin = groups[key] = { x: at.x, y: at.y, deals: [], multi: false };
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
    var fragment = document.createDocumentFragment();
    pins.forEach(function (pin) {
      createPin(pin, fragment);
    });
    pinLayer.appendChild(fragment);
  }

  function pinClass(pin) {
    var deal = pin.deals[0];
    if (deal.cs_usd !== null && deal.cs_usd > 0) return "pin-strong";
    if (deal.gap_pct !== null && deal.gap_pct > 0) return "pin-below";
    return "pin-mid";
  }

  function createPin(pin, parent) {
    var group = element("g", {
      class: "map-pin " + pinClass(pin),
      transform: "translate(" + pin.x.toFixed(2) + " " + pin.y.toFixed(2) + ")",
    });
    if (pin.multi) {
      pin.halo = element("circle", { cx: 0, cy: 0, class: "pin-halo" });
      group.appendChild(pin.halo);
    }
    pin.hit = element("circle", { cx: 0, cy: 0, class: "pin-hit" });
    group.appendChild(pin.hit);
    pin.body = element("circle", { cx: 0, cy: 0, class: "pin-body" });
    group.appendChild(pin.body);
    if (pin.multi) {
      pin.count = element("text", {
        x: 0,
        y: 0,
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

  function fitFor(list) {
    if (!list.length) return { x: 0, y: 0, w: proj.w, h: proj.h };
    var xs = list
      .map(function (pin) {
        return pin.x;
      })
      .sort(function (a, b) {
        return a - b;
      });
    var ys = list
      .map(function (pin) {
        return pin.y;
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
      var lo = Math.max(0, Math.floor(0.02 * (list.length - 1)));
      var hi = Math.min(list.length - 1, Math.ceil(0.98 * (list.length - 1)));
      x0 = xs[lo];
      y0 = ys[lo];
      x1 = xs[hi];
      y1 = ys[hi];
    }
    var rawWidth = x1 - x0;
    var rawHeight = y1 - y0;
    // Keep a single pin or a tight cluster readable, but centre it in that minimum.
    var width = Math.max(rawWidth, 26);
    var height = Math.max(rawHeight, 26);
    x0 -= (width - rawWidth) / 2;
    y0 -= (height - rawHeight) / 2;
    var pad = Math.max(width, height) * 0.08 + 6;
    x0 -= pad;
    y0 -= pad;
    width += 2 * pad;
    height += 2 * pad;
    if (width / height > aspect) {
      var taller = width / aspect;
      y0 -= (taller - height) / 2;
      height = taller;
    } else {
      var wider = height * aspect;
      x0 -= (wider - width) / 2;
      width = wider;
    }
    return { x: x0, y: y0, w: width, h: height };
  }

  function cloneBox(box) {
    return { x: box.x, y: box.y, w: box.w, h: box.h };
  }

  function svgUnitsPerScreenPx() {
    var matrix = svg.getScreenCTM();
    if (matrix && matrix.a) return 1 / matrix.a;
    return vb.w / (svg.clientWidth || proj.w);
  }

  function zoomFactor() {
    return fitBox ? fitBox.w / vb.w : 1;
  }

  // Zoom against the whole city, not the filtered pins' fit box. A neighbourhood
  // filter auto-fits at ~8-12x city scale, so streets and subway stops appear on
  // load instead of waiting for the user to zoom past the neighbourhood fit.
  function cityZoom() {
    return proj && vb.w ? proj.w / vb.w : 1;
  }

  function setBox(box, resize) {
    vb = box;
    svg.setAttribute(
      "viewBox",
      vb.x + " " + vb.y + " " + vb.w + " " + vb.h
    );
    vp.classList.toggle("map-zoomed", zoomFactor() > 1.01);
    if (resize) applySizes();
    scheduleChrome();
  }

  function applySizes() {
    var unit = svgUnitsPerScreenPx();
    pins.forEach(function (pin) {
      var radius = pin.multi ? PIN_MULTI_PX : pin.top ? PIN_TOP_PX : PIN_PX;
      pin.body.setAttribute("r", (radius * unit).toFixed(3));
      pin.hit.setAttribute("r", (HIT_PX * unit).toFixed(3));
      if (pin.halo) {
        pin.halo.setAttribute("r", ((radius + HALO_PX) * unit).toFixed(3));
      }
      if (pin.count) {
        pin.count.setAttribute("font-size", (8.5 * unit).toFixed(3));
      }
    });
    labels.forEach(function (label) {
      label.node.setAttribute("x", (label.x + 5 * unit).toFixed(2));
      label.node.setAttribute("y", (label.y - 4 * unit).toFixed(2));
      label.node.setAttribute("font-size", (LABEL_PX * unit).toFixed(3));
    });
    var dotRadius = 2.6 * unit;
    subways.querySelectorAll(".map-subway-dot").forEach(function (dot) {
      dot.setAttribute("r", dotRadius.toFixed(3));
    });
  }

  function scheduleChrome() {
    window.clearTimeout(chromeTimer);
    chromeTimer = window.setTimeout(chrome, 90);
  }

  function chrome() {
    if (!fitBox) return;
    var zoom = cityZoom();
    if (streets) streets.classList.toggle("is-hidden", zoom < STREET_ZOOM);
    if (subways) subways.classList.toggle("is-hidden", zoom < SUBWAY_ZOOM);
    declutterLabels(zoom);
    updateStatus(zoom);
    renderSummary();
  }

  function overlaps(a, b) {
    return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  }

  function declutterLabels(zoom) {
    var unit = svgUnitsPerScreenPx();
    var width = svg.clientWidth || 1;
    var height = svg.clientHeight || 1;
    var taken = [];
    labels.forEach(function (label) {
      if (zoom < LABEL_ZOOM) {
        label.node.classList.add("is-hidden");
        return;
      }
      var sx = (label.x - vb.x) / unit;
      var sy = (label.y - vb.y) / unit;
      if (sx < -30 || sy < -30 || sx > width + 30 || sy > height + 30) {
        label.node.classList.add("is-hidden");
        return;
      }
      var rect = {
        x: sx + 4,
        y: sy - 11,
        w: label.text.length * LABEL_PX * 0.55 + 4,
        h: 12,
      };
      for (var i = 0; i < taken.length; i++) {
        if (overlaps(rect, taken[i])) {
          label.node.classList.add("is-hidden");
          return;
        }
      }
      taken.push(rect);
      label.node.classList.remove("is-hidden");
    });
  }

  function inView(pin) {
    return (
      pin.x >= vb.x &&
      pin.x <= vb.x + vb.w &&
      pin.y >= vb.y &&
      pin.y <= vb.y + vb.h
    );
  }

  function updateStatus(zoom) {
    if (!statusEl) return;
    var count = data.points.length;
    var text = count.toLocaleString("en-US") + (count === 1 ? " deal" : " deals");
    if (data.total && data.total > count) {
      text = count.toLocaleString("en-US") + " of " +
        data.total.toLocaleString("en-US") + " deals";
    }
    statusEl.textContent = text + " · " + zoom.toFixed(1) + "×";
  }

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
    model.textContent = "Middle " + money(deal.mid) + " · 80% " +
      money(deal.lo80) + " to " + money(deal.hi80);
    article.appendChild(model);

    var saving = document.createElement("p");
    saving.className = "map-card-line map-saving";
    if (deal.cs_usd !== null && deal.cs_usd > 0) {
      saving.textContent = "Saves " + money(deal.cs_usd) +
        "/mo below the 80% range";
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
    listed.textContent = deal.dom === null || deal.dom === undefined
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
      .filter(inView)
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
    heading.textContent = pin.deals.length > 1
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

  function showTip(pin, clientX, clientY) {
    if (!tip) return;
    var deal = pin.deals[0];
    var count = pin.deals.length;
    var title = deal.addr || "Listing";
    if (deal.unit) title += " · " + deal.unit;
    var line = money(deal.ask);
    if (count > 1) line = count + " deals · from " + line;
    setChildren(tip, [
      textBlock("div", "tip-title", title),
      textBlock("div", "tip-line", line),
    ]);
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

  function textBlock(tag, className, text) {
    var node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
  }

  function hideTip() {
    if (tip) tip.hidden = true;
  }

  function toSvg(clientX, clientY) {
    var point = svg.createSVGPoint();
    point.x = clientX;
    point.y = clientY;
    var matrix = svg.getScreenCTM();
    if (!matrix) {
      return { x: vb.x + vb.w / 2, y: vb.y + vb.h / 2 };
    }
    return point.matrixTransform(matrix.inverse());
  }

  function clampBox(box) {
    var width = Math.min(fitBox.w, Math.max(fitBox.w / MAX_ZOOM, box.w));
    var height = width / aspect;
    if (width >= fitBox.w - 0.5) return cloneBox(fitBox);
    var centerX = box.x + box.w / 2;
    var centerY = box.y + box.h / 2;
    var x = centerX - width / 2;
    var y = centerY - height / 2;
    x = Math.min(
      Math.max(x, fitBox.x - width * 0.7),
      fitBox.x + fitBox.w - width * 0.3
    );
    y = Math.min(
      Math.max(y, fitBox.y - height * 0.7),
      fitBox.y + fitBox.h - height * 0.3
    );
    return { x: x, y: y, w: width, h: height };
  }

  function zoomAround(x, y, factor) {
    var width = Math.min(
      fitBox.w,
      Math.max(fitBox.w / MAX_ZOOM, vb.w * factor)
    );
    if (width >= fitBox.w - 0.5) {
      setBox(cloneBox(fitBox), true);
      return;
    }
    var scale = width / vb.w;
    setBox(
      clampBox({
        x: x - (x - vb.x) * scale,
        y: y - (y - vb.y) * scale,
        w: width,
        h: width / aspect,
      }),
      true
    );
  }

  function wireControls() {
    svg.addEventListener(
      "wheel",
      function (event) {
        event.preventDefault();
        var at = toSvg(event.clientX, event.clientY);
        var step = event.deltaMode === 1 ? 0.05 : event.deltaMode === 2 ? 0.5 : 0.0016;
        var factor = Math.exp(event.deltaY * step);
        factor = Math.min(1.6, Math.max(0.62, factor));
        zoomAround(at.x, at.y, factor);
      },
      { passive: false }
    );

    vp.querySelectorAll(".map-zoom").forEach(function (button) {
      button.addEventListener("click", function () {
        var kind = button.getAttribute("data-zoom");
        if (kind === "fit") {
          clearSelection();
          setBox(cloneBox(fitBox), true);
        } else {
          zoomAround(
            vb.x + vb.w / 2,
            vb.y + vb.h / 2,
            kind === "in" ? 0.8 : 1.25
          );
        }
      });
    });

    svg.addEventListener("pointerdown", function (event) {
      if (event.button !== undefined && event.button !== 0) return;
      if (zoomFactor() <= 1.01) return;
      drag = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        box: cloneBox(vb),
        moved: false,
      };
    });

    window.addEventListener("pointermove", function (event) {
      if (!drag || event.pointerId !== drag.id) return;
      var dx = event.clientX - drag.x;
      var dy = event.clientY - drag.y;
      if (!drag.moved && Math.sqrt(dx * dx + dy * dy) < 4) return;
      drag.moved = true;
      hideTip();
      var unit = svgUnitsPerScreenPx();
      setBox(
        clampBox({
          x: drag.box.x - dx * unit,
          y: drag.box.y - dy * unit,
          w: drag.box.w,
          h: drag.box.h,
        }),
        false
      );
    });

    function endDrag(event) {
      if (!drag || event.pointerId !== drag.id) return;
      if (drag.moved) {
        suppressClick = true;
        window.setTimeout(function () {
          suppressClick = false;
        }, 60);
      }
      drag = null;
    }
    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);

    pinLayer.addEventListener("click", function (event) {
      if (suppressClick) return;
      var group = closestPin(event.target);
      if (!group) return;
      event.stopPropagation();
      select(group.__pin);
    });

    pinLayer.addEventListener("pointermove", function (event) {
      if (event.pointerType === "touch") return;
      var group = closestPin(event.target);
      if (group) showTip(group.__pin, event.clientX, event.clientY);
      else hideTip();
    });
    pinLayer.addEventListener("pointerleave", hideTip);

    svg.addEventListener("click", function (event) {
      if (suppressClick) return;
      if (!closestPin(event.target)) clearSelection();
    });

    window.addEventListener("resize", function () {
      if (!fitBox) return;
      applySizes();
      scheduleChrome();
    });
  }
})();
