// Chart hover layer for the listings site. Charts are server-rendered SVG;
// each <figure class="chart"> carries its hover data (positions in viewBox
// units, a title and label/value rows) in a JSON block. Line charts snap a
// crosshair to the nearest x; point charts pick the nearest point. The same
// readout follows the keyboard (arrow keys) when the figure has focus, and
// every value is also in the page's tables, so nothing depends on this.
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var HIT = 24; // viewBox units: the nearest point must be this close

  function readout(tip, point) {
    tip.replaceChildren();
    var title = document.createElement("div");
    title.className = "tip-title";
    title.textContent = point.title;
    tip.appendChild(title);
    point.rows.forEach(function (row) {
      var line = document.createElement("div");
      line.className = "tip-row";
      var label = document.createElement("span");
      label.textContent = row[0];
      var value = document.createElement("strong");
      value.textContent = row[1];
      line.appendChild(label);
      line.appendChild(value);
      tip.appendChild(line);
    });
  }

  function setup(figure) {
    var svg = figure.querySelector("svg");
    var tip = figure.querySelector(".chart-tip");
    var block = figure.querySelector("script.chart-data");
    if (!svg || !tip || !block) return;
    var points;
    try {
      points = JSON.parse(block.textContent);
    } catch (error) {
      return;
    }
    if (!points.length) return;
    var kind = figure.getAttribute("data-chart");
    var order = points.slice().sort(function (a, b) { return a.x - b.x; });
    var view = svg.viewBox.baseVal;
    var marker;
    if (kind === "line") {
      marker = document.createElementNS(SVG, "line");
      marker.setAttribute("class", "crosshair");
      marker.setAttribute("y1", 0);
      marker.setAttribute("y2", view.height - 28);
    } else {
      marker = document.createElementNS(SVG, "circle");
      marker.setAttribute("class", "hover-ring");
      marker.setAttribute("r", 7);
    }
    marker.setAttribute("visibility", "hidden");
    svg.appendChild(marker);
    var current = null;

    function show(point) {
      current = point;
      if (kind === "line") {
        marker.setAttribute("x1", point.x);
        marker.setAttribute("x2", point.x);
      } else {
        marker.setAttribute("cx", point.x);
        marker.setAttribute("cy", point.y);
      }
      marker.setAttribute("visibility", "visible");
      readout(tip, point);
      tip.hidden = false;
      // Narrow screens: the card goes under the plot (CSS .below), so a tap
      // never hides the chart. Otherwise it sits beside the point, flipped
      // to the other side near the right or bottom edge, inside the figure.
      var below = figure.clientWidth < 480;
      tip.classList.toggle("below", below);
      if (below) {
        tip.style.left = "";
        tip.style.top = "";
      } else {
        var scale = svg.getBoundingClientRect().width / view.width;
        var px = point.x * scale, py = point.y * scale;
        var left = px + 14;
        if (left + tip.offsetWidth > figure.clientWidth) left = px - tip.offsetWidth - 14;
        var top = py - 10;
        var height = svg.getBoundingClientRect().height;
        if (top + tip.offsetHeight > height) top = py - tip.offsetHeight - 10;
        tip.style.left = Math.max(0, left) + "px";
        tip.style.top = Math.max(0, top) + "px";
      }
      figure.style.cursor = point.href ? "pointer" : "";
    }

    function hide() {
      current = null;
      marker.setAttribute("visibility", "hidden");
      tip.hidden = true;
      figure.style.cursor = "";
    }

    function nearest(event) {
      var matrix = svg.getScreenCTM();
      if (!matrix) return null;
      var p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      var best = null;
      var bestDistance = Infinity;
      points.forEach(function (point) {
        var d = kind === "line" ? Math.abs(point.x - p.x) : Math.hypot(point.x - p.x, point.y - p.y);
        if (d < bestDistance) {
          bestDistance = d;
          best = point;
        }
      });
      return kind === "line" || bestDistance <= HIT ? best : null;
    }

    svg.addEventListener("pointermove", function (event) {
      var point = nearest(event);
      if (point) show(point); else hide();
    });
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("click", function (event) {
      var point = nearest(event);
      if (point && point.href) window.location.href = point.href;
    });
    figure.addEventListener("keydown", function (event) {
      var index = current ? order.indexOf(current) : -1;
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        var step = event.key === "ArrowRight" ? 1 : -1;
        index = index < 0 ? (step > 0 ? 0 : order.length - 1) : Math.min(order.length - 1, Math.max(0, index + step));
        show(order[index]);
      } else if (event.key === "Enter" && current && current.href) {
        window.location.href = current.href;
      } else if (event.key === "Escape") {
        hide();
      }
    });
    figure.addEventListener("blur", hide);
  }

  document.querySelectorAll("figure.chart").forEach(setup);
})();

// A submitted form says it is working, since a filtered list takes a moment
// to come back. The page still works without it. Back/forward restores the
// button, and so does a timer.
(function () {
  "use strict";
  document.querySelectorAll("form[method=get]").forEach(function (form) {
    var button = form.querySelector("button[type=submit]");
    if (!button) return;
    var label = button.textContent;
    var timer;
    function restore() {
      clearTimeout(timer);
      button.textContent = label;
      button.removeAttribute("aria-busy");
      form.removeAttribute("aria-busy");
    }
    form.addEventListener("submit", function () {
      button.textContent = "Working…";
      button.setAttribute("aria-busy", "true");
      form.setAttribute("aria-busy", "true");
      timer = setTimeout(restore, 10000);
    });
    window.addEventListener("pageshow", restore);
  });
})();

// The Deals neighborhood picker: type-to-filter, borough tabs, a live label
// and one-click clear. The plain checkboxes still submit a filtered form
// without this.
(function () {
  "use strict";

  document.querySelectorAll("details.hood-picker").forEach(function (picker) {
    var panel = picker.querySelector(".hood-panel");
    var summary = picker.querySelector("summary");
    if (!panel || !summary) return;
    var search = panel.querySelector(".hood-search");
    var empty = panel.querySelector(".hood-empty");
    var tabs = panel.querySelectorAll(".hood-tab");
    var boroughs = panel.querySelectorAll(".hood-borough");
    var boxes = panel.querySelectorAll('input[name="hood"]');
    var borough = "";

    function term() {
      return search ? search.value.trim().toLowerCase() : "";
    }

    function setTab(value) {
      tabs.forEach(function (tab) {
        var mine = tab.getAttribute("data-borough") || "";
        tab.classList.toggle("active", mine === value);
      });
    }

    function applyFilter() {
      var text = term();
      var any = false;
      boroughs.forEach(function (fieldset) {
        var shown = 0;
        var inTab = !borough || fieldset.getAttribute("data-borough") === borough;
        fieldset.querySelectorAll("label.check").forEach(function (label) {
          var match = inTab && (!text || label.textContent.toLowerCase().indexOf(text) >= 0);
          label.hidden = !match;
          if (match) shown++;
        });
        fieldset.hidden = shown === 0;
        if (shown) any = true;
      });
      if (empty) empty.hidden = any;
    }

    function refreshSummary() {
      var whole = [];
      var areas = [];
      boxes.forEach(function (box) {
        if (!box.checked) return;
        var fieldset = box.closest(".hood-borough");
        var all = fieldset ? fieldset.querySelector(".borough-all input") : null;
        if (all && box === all) {
          whole.push(box.value);
        } else {
          areas.push({
            name: box.value,
            borough: fieldset ? fieldset.getAttribute("data-borough") : "",
          });
        }
      });
      areas = areas.filter(function (area) {
        return whole.indexOf(area.borough) < 0;
      });
      if (!whole.length && !areas.length) {
        summary.textContent = "Any neighborhood";
      } else if (areas.length === 1 && !whole.length) {
        summary.textContent = areas[0].name;
      } else {
        var words = whole.map(function (name) { return "All " + name; });
        if (areas.length) {
          words.push(areas.length + " area" + (areas.length === 1 ? "" : "s"));
        }
        summary.textContent = words.join(" + ");
      }
    }

    function syncBorough(box) {
      if (!box.checked) return;
      var fieldset = box.closest(".hood-borough");
      var all = fieldset ? fieldset.querySelector(".borough-all input") : null;
      if (!all) return;
      if (box === all) {
        fieldset.querySelectorAll('input[name="hood"]').forEach(function (other) {
          if (other !== all) other.checked = false;
        });
      } else {
        all.checked = false;
      }
    }

    boxes.forEach(function (box) {
      box.addEventListener("change", function () {
        syncBorough(box);
        refreshSummary();
      });
    });

    if (search) search.addEventListener("input", applyFilter);

    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        borough = tab.getAttribute("data-borough") || "";
        setTab(borough);
        applyFilter();
      });
    });

    var clear = panel.querySelector(".hood-clear");
    if (clear) {
      clear.addEventListener("click", function () {
        boxes.forEach(function (box) { box.checked = false; });
        if (search) search.value = "";
        borough = "";
        setTab("");
        applyFilter();
        refreshSummary();
      });
    }

    var done = panel.querySelector(".hood-done");
    if (done) done.addEventListener("click", function () { picker.open = false; });

    // Anywhere outside the picker, a click closes it.
    document.addEventListener("click", function (event) {
      if (picker.open && !picker.contains(event.target)) picker.open = false;
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && picker.open) {
        picker.open = false;
        summary.focus();
      }
    });

    // Opening on a desktop focuses the filter; phones keep their keyboard down.
    picker.addEventListener("toggle", function () {
      if (picker.open && window.innerWidth > 640 && search) search.focus();
    });
  });
})();

