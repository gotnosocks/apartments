"use strict";
const $ = (s) => document.querySelector(s),
  all = (s) => Array.from(document.querySelectorAll(s));
const money = (n) => "$" + Math.round(n).toLocaleString("en-US"),
  num = (n) => n.toLocaleString("en-US");
const short = (s) => s.split("/").pop(),
  cap = (s) => s[0].toUpperCase() + s.slice(1);
const names = [
  "Start",
  "City",
  "Blocks",
  "Building",
  "Unit",
  "Time",
  "Offer",
  "Model",
  "Your rent",
];
const labels = [
  "See the city",
  "Zoom in",
  "Step inside",
  "Meet the unit",
  "Rewind time",
  "Follow the ad",
  "Test the model",
  "Check my rent",
  "Start again",
];
const gold = "#ffaf54",
  mint = "#84ead6",
  ink = "#0c1023",
  white = "#fff6e6",
  muted = "#bbc1d2";
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
let page = 0,
  draw,
  stop = 0;
const scene = $("#story");
function head(title, copy) {
  return (
    '<div class="kicker">0' +
    page +
    " &nbsp; / &nbsp; " +
    names[page] +
    " &nbsp; + &nbsp; NYC RENTS</div><h2>" +
    title +
    "</h2><p>" +
    copy +
    "</p>"
  );
}
const plot = (label) =>
  '<canvas role="img" aria-label="' + label + '"></canvas>';
const note = (s) => '<p class="note">' + s + "</p>";
const read = '<div id="read" class="read" aria-live="polite"></div>';
const btns = (arr) =>
  '<div class="switch">' +
  arr.map((s) => "<button>" + s + "</button>").join("") +
  "</div>";
function buttons(fn, init = 0, sel = ".switch button") {
  const items = all(sel);
  items.forEach(
    (b, i) =>
      (b.onclick = () => {
        items.forEach((a, j) => a.setAttribute("aria-pressed", i === j));
        fn(i);
      }),
  );
  items[init].click();
}
function canvas() {
  const c = $("canvas"),
    g = c.getContext("2d"),
    w = c.clientWidth,
    h = c.clientHeight,
    d = Math.min(2, devicePixelRatio);
  c.width = w * d;
  c.height = h * d;
  g.scale(d, d);
  function rect(x, y, a, b, col) {
    g.fillStyle = col;
    g.fillRect(x, y, a, b);
  }
  function poly(pts, col, width) {
    g.beginPath();
    pts.forEach(([x, y]) => g.lineTo(x, y));
    if (width) {
      g.lineWidth = width;
      g.strokeStyle = col;
      g.stroke();
    } else {
      g.fillStyle = col;
      g.fill();
    }
  }
  function text(s, x, y, col = white, size = 12, align = "center") {
    g.fillStyle = col;
    g.font = size + "px Mono,monospace";
    g.textAlign = align;
    g.fillText(s, x, y);
  }
  function dot(x, y, r, col) {
    g.fillStyle = col;
    g.beginPath();
    g.arc(x, y, r, 0, 7);
    g.fill();
  }
  return { c, g, w, h, rect, poly, text, dot };
}
// Use Three.js world coordinates for ground, elevation and picking. Canvas projects
// the visible faces, including in readers without hardware acceleration.
function project(w, h, scale, angle, tilt, cx, cy) {
  const camera = new THREE.OrthographicCamera(
    -w / 2,
    w / 2,
    h / 2,
    -h / 2,
    1,
    20000,
  );
  camera.position.set(
    Math.sin(angle) * 6000,
    6000 * tilt,
    Math.cos(angle) * 6000,
  );
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const v = new THREE.Vector3();
  return (x, y, z) => {
    v.set(x * scale, y * scale, z * scale).project(camera);
    return [cx + (v.x * w) / 2, cy - (v.y * h) / 2, v.z];
  };
}
function map(local) {
  const cells = local
    ? DATA.blocks.map(([ours, x, y, r, n], i) => [
        x,
        -y,
        r,
        n,
        ours ? "Our building" : "Building " + (i + 1),
        ours,
      ])
    : DATA.map;
  let choice = local
      ? cells.findIndex((a) => a[5])
      : cells.findIndex((a) => a[4].includes("Downtown Brooklyn")),
    zoom = 1,
    hits = [];
  scene.innerHTML =
    '<div class="wide"><div>' +
    (local
      ? head(
          "Walk a few <em>blocks.</em>",
          "Downtown Brooklyn’s typical one-bedroom asked <b>$4,350</b> after concessions. In our building the median was <b>$3,581</b>. Walk about 230 meters east and a little south and it was $3,505.",
        )
      : head(
          "One bedroom. <em>Three boroughs.</em>",
          "In Queens, the median one-bedroom asked <b>$2,800</b>. In Brooklyn it was <b>$3,400</b>. In Manhattan, <b>$4,600</b>. That last jump alone adds up to $14,400 a year.",
        )) +
    note(
      local
        ? "Each column is one of 31 buildings with at least eight one-bedroom ads. Height shows the median effective ask. Buildings differ in unit size and amenities."
        : "Height and color show median effective asks in 861 areas. Empty areas have too few ads or fall outside the three boroughs.",
    ) +
    "</div><div>" +
    plot("Interactive map of median one-bedroom asking rents") +
    '<div class="row fine"><span>Lower · <b class="mint">$2k</b> → <em>$5k+</em> · Higher</span><span>Jul–Nov 2026</span></div>' +
    read +
    '<div class="row"><button class="outline" id="zoom">Zoom ×2</button><button class="outline" id="locate">' +
    (local ? "Our building" : "Downtown Brooklyn") +
    '</button></div><label class="fine">Explore by ' +
    (local ? "building" : "area") +
    ' or tap a column<input id="pick" type="range" min="0" max="' +
    (cells.length - 1) +
    '"></label></div></div>';
  function update(i) {
    choice = i;
    const a = cells[i];
    $("#pick").value = i;
    $("#read").textContent =
      short(a[4]) +
      (local ? "" : " grid cell") +
      " · " +
      money(a[2]) +
      " / mo · " +
      a[3] +
      " ads" +
      (local
        ? a[5]
          ? " · featured"
          : " · " + Math.round(Math.hypot(a[0], a[1])) + " m away"
        : " · " + cap(a[4].split("/")[0]));
    draw();
  }
  draw = () => {
    const { g, w, h, poly, text, dot } = canvas(),
      s =
        (local ? Math.min(w / 1340, h / 1550) : Math.min(w / 585, h / 515)) *
        zoom;
    const x0 = zoom > 1 ? cells[choice][0] : local ? 54 : 508,
      z0 = zoom > 1 ? cells[choice][1] : local ? 525 : 350;
    const P = project(
      w,
      h,
      s,
      local ? 0.28 : -0.16,
      local ? 1.16 : 1.05,
      w / 2,
      h * (local ? 0.535 : 0.54),
    );
    const p = (x, z, y = 0) => P(x - x0, y, z - z0);
    if (!local) {
      const [x, y] = p(0, 0),
        u = p(1, 0),
        v = p(0, 1);
      g.save();
      g.transform(u[0] - x, u[1] - y, v[0] - x, v[1] - y, x, y);
      g.fillStyle = "#202c46";
      g.strokeStyle = "#495477";
      g.lineWidth = 0.85;
      DATA.coast.forEach((str) => {
        const path = new Path2D(str);
        g.fill(path);
        g.stroke(path);
      });
      g.restore();
    } else
      for (let j = -1600; j <= 1800; j += 100) {
        poly([p(j, -1600), p(j, 2100)], "#28334d", 0.8);
        poly([p(-1600, j), p(1600, j)], "#28334d", 0.8);
      }
    hits = [];
    let pin;
    const sorted = cells
      .map(([x, z], i) => [p(x, z)[2], i])
      .sort((a, b) => b[0] - a[0]);
    for (const [, i] of sorted) {
      const [x, z, r] = cells[i],
        a = local ? 33 : 3.12,
        H = r * (local ? 0.059 : 0.014);
      const face = (dx, dz, y = 0) => p(x + dx * a, z + dz * a, y);
      const corners = [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
      ];
      const top = corners.map(([u, v]) => face(u, v, H)),
        base = corners.map(([u, v]) => face(u, v));
      const col =
        i === choice
          ? white
          : r < 2700
            ? "#5ed4ce"
            : r < 3400
              ? "#88dfb5"
              : r < 4200
                ? "#ffd173"
                : r < 5000
                  ? "#ff9853"
                  : "#fa6854";
      for (const k of [2, local ? 1 : 3]) {
        let l = (k + 1) % 4;
        const shape = [top[k], top[l], base[l], base[k]];
        poly(shape, col);
        poly(shape, k === 2 ? "#13144255" : "#13144299");
      }
      poly(top, col);
      let [a1, b1] = p(x, z, H);
      hits.push([a1, b1, i, p(x, z)[1]]);
      if (i === choice) pin = [a1, b1, r];
    }
    const [x, y, r] = pin;
    const tx = Math.max(45, Math.min(w - 45, x)),
      ty = Math.max(22, y - 30);
    poly(
      [
        [x, y],
        [tx, ty],
      ],
      white,
      1.5,
    );
    dot(x, y, 4, white);
    g.fillStyle = white;
    g.fillRect(tx - 36, ty - 14, 72, 22);
    text(money(r), tx, ty + 1, ink, 13);
  };
  $("canvas").onclick = (e) => {
    const x = e.offsetX,
      y = e.offsetY;
    let best = Infinity,
      idx = choice;
    for (const [a, b, i, d] of hits) {
      let dist =
        (a - x) ** 2 + Math.max(0, b - y, y - d) ** 2 + 0.04 * (b - y) ** 2;
      if (dist < best) {
        best = dist;
        idx = i;
      }
    }
    update(idx);
  };
  $("#pick").oninput = (e) => update(+e.target.value);
  $("#locate").onclick = () =>
    update(
      cells.findIndex((a) =>
        local ? a[5] : a[4].includes("Downtown Brooklyn"),
      ),
    );
  $("#zoom").onclick = (e) => {
    zoom = zoom === 1 ? 2 : 1;
    e.target.textContent = zoom === 1 ? "Zoom ×2" : "Zoom out";
    draw();
  };
  update(choice);
}
function building() {
  scene.innerHTML =
    "<div>" +
    head(
      "Same building. <em>Different rent.</em>",
      "Seven one-bedroom ads had usable floor labels in August and September. The three on floor 9 alone spanned <b>$564 a month</b>. What can a floor number tell us?",
    ) +
    '<div class="split">' +
    plot("Thirteen floors with the selected ad illuminated") +
    "<div>" +
    DATA.units
      .map(
        ([f, r]) =>
          '<button class="choice"><span>Floor ' +
          f +
          "</span><b>" +
          money(r) +
          "</b></button>",
      )
      .join("") +
    "</div></div>" +
    read +
    note(
      "Select an ad to light its floor. These are inferred floors, and the illustration is schematic. Layout, timing and concessions can all differ.",
    ) +
    "</div>";
  let which = 5;
  draw = () => {
    const { w, h, poly, text } = canvas(),
      s = Math.min(w / 235, h / 295),
      p = project(w, h, s, 0.55, 0.35, w / 2, h * 0.93);
    const f = DATA.units[which][0];
    for (let i = 1; i <= 13; i++) {
      const y = (i - 1) * 18,
        z = 35;
      poly(
        [p(-62, y, z), p(62, y, z), p(62, y + 17, z), p(-62, y + 17, z)],
        i === f ? gold : "#33456a",
      );
      poly(
        [p(62, y, z), p(62, y, -z), p(62, y + 17, -z), p(62, y + 17, z)],
        i === f ? "#bd733c" : "#1f2d4b",
      );
      for (let j = -54; j < 58; j += 15) {
        poly(
          [
            p(j, y + 3, z),
            p(j + 10, y + 3, z),
            p(j + 10, y + 14, z),
            p(j, y + 14, z),
          ],
          i === f ? "#fff4cf" : (i * 53 + j) % 7 === 0 ? "#ac8263" : "#101832",
        );
      }
      for (let j = -30; j < 30; j += 15)
        poly(
          [
            p(62, y + 3, j),
            p(62, y + 3, j + 10),
            p(62, y + 14, j + 10),
            p(62, y + 14, j),
          ],
          "#101832",
        );
    }
    poly(
      [p(-62, 234, 35), p(62, 234, 35), p(62, 234, -35), p(-62, 234, -35)],
      "#667599",
    );
    const [x, y] = p(-62, 18 * f - 9, 35);
    text("F" + f, x - 6, y + 4, gold, 12, "right");
  };
  buttons(
    (i) => {
      which = i;
      let [f, r, a, d] = DATA.units[i];
      $("#read").textContent =
        (i === 5 ? "Our apartment · " : "") +
        d.slice(5).replace("-", "/") +
        " · " +
        (a ? a + " sq ft" : "Size unreported") +
        " · " +
        money(r) +
        " effective";
      draw();
    },
    5,
    ".choice",
  );
}
function bars(arr) {
  const max = Math.max(...arr.map((a) => Math.abs(a[1])));
  return (
    '<div class="bars">' +
    arr
      .map(
        ([s, n, label]) =>
          "<div><span>" +
          s +
          '</span><svg width="50%" height="15" aria-hidden="true"><rect width="' +
          (Math.abs(n) / max) * 100 +
          '%" height="15" fill="' +
          (s === "Final ask" ? gold : mint) +
          '"/></svg><b>' +
          label +
          "</b></div>",
      )
      .join("") +
    "</div>"
  );
}
function unit() {
  scene.innerHTML =
    "<div>" +
    head(
      "What’s a washer <em>worth?</em>",
      "Our 621-square-foot apartment has shared laundry. Suppose the owner puts a washer inside. How much more could they ask?",
    ) +
    btns(["All switches", "Exclude renovation mentions"]) +
    '<div id="laundry"></div>' +
    note(
      "The comparison follows the same apartments between ads and compares them with those that continued to report shared laundry. The 95% intervals account for clustering by area. The ads cannot isolate the effect of installing a machine.",
    ) +
    "</div>";
  buttons((i) => {
    $("#laundry").innerHTML =
      '<div class="figure"><div class="big">' +
      (i ? "+0.38%" : "+1.54%") +
      "</div><small>Extra growth in effective rent · " +
      (i ? "8,102" : "14,509") +
      " reported switches</small></div>" +
      plot("95% interval for additional growth") +
      '<div class="read">' +
      (i
        ? "The range includes zero. We can’t tell how much a washer alone would add."
        : "A washer can arrive alongside a new kitchen or bathroom. Try removing ads that mention renovations.") +
      "</div>";
    draw = () => {
      const { w, rect, text, dot } = canvas(),
        x = (n) => w * (0.1 + ((n + 0.5) * 0.8) / 3),
        [l, m, u] = i ? [-0.25, 0.38, 1.01] : [0.93, 1.54, 2.16];
      for (let n = -0.5; n <= 2.5; n += 0.5) {
        rect(x(n), 16, 1, 54, n === 0 ? white : "#354263");
        text(n + "%", x(n), 87, muted, 11);
      }
      rect(x(l), 42, x(u) - x(l), 4, mint);
      dot(x(m), 44, 8, gold);
      text(l + "%", x(l), 30);
      text(u + "%", x(u), 30);
    };
    draw();
  });
}
function time() {
  scene.innerHTML =
    "<div>" +
    head(
      "The city <em>moves.</em>",
      "Downtown Brooklyn’s one-bedroom median fell from <b>$3,451</b> in 2019 to <b>$2,800</b> in 2020. By 2022 it was <b>$4,065</b>. That’s the same five months each year. What happened across the river?",
    ) +
    btns(["Three boroughs", "Downtown Brooklyn", "Our apartment"]) +
    plot("Time series of one-bedroom effective asks") +
    '<input aria-label="Date" type="range" id="when"><div class="row"><button class="outline" id="play">▶ Play</button><small id="series"></small></div>' +
    read +
    note(
      "The borough series shows monthly medians. The neighborhood series uses July–November. The apartment dots are four separate listings. Gaps tell us nothing about rent paid between them.",
    ) +
    "</div>";
  const range = $("#when");
  let data = [],
    k = 0;
  function pause() {
    clearInterval(stop);
    stop = 0;
    $("#play").textContent = "▶ Play";
  }
  function move(i) {
    range.value = i;
    draw();
  }
  $("#play").onclick = () => {
    if (stop) return pause();
    move(0);
    $("#play").textContent = "Ⅱ Pause";
    stop = setInterval(
      () => {
        move(+range.value + 1);
        if (+range.value === +range.max) pause();
      },
      k === 0 ? 85 : 700,
    );
  };
  range.oninput = () => {
    pause();
    draw();
  };
  $("canvas").onclick = (e) => {
    pause();
    move(
      Math.round(
        ((e.offsetX - 45) / ($("canvas").clientWidth - 65)) * range.max,
      ),
    );
  };
  buttons((i) => {
    pause();
    k = i;
    data =
      i === 0
        ? ["manhattan", "brooklyn", "queens"].map((b, j) => [
            cap(b),
            [gold, mint, "#be9cfe"][j],
            DATA.months.filter((a) => a[0] === b).map((a) => [a[1], a[2]]),
          ])
        : i === 1
          ? [
              [
                "Downtown",
                gold,
                DATA.areas
                  .filter(
                    (a) => a[0] === "brooklyn/Downtown Brooklyn" && a[1] === 1,
                  )
                  .map((a) => [String(a[2]), a[4]]),
              ],
            ]
          : [["Unit", mint, DATA.past]];
    range.max = data[0][2].length - 1;
    range.value = range.max;
    $("#series").textContent = [
      "Monthly · 2018–26",
      "Jul–Nov · 2018–26",
      "Ads · 2023–26",
    ][i];
    draw = () => {
      const { w, h, poly, text, dot, rect } = canvas(),
        t = +range.value,
        N = +range.max,
        X = (j) => 45 + (j * (w - 65)) / N,
        Y = (r) => h - 33 - ((h - 80) * (r - 1500)) / 4000;
      if (i !== 2) {
        let x = X(i ? 2 : 26);
        rect(x, 37, X(i ? 3 : 36) - x, h - 70, "#30344a");
        text("2020", x + 12, 30, muted, 10);
      }
      for (let a = 2; a <= 5; a++) {
        let y = Y(a * 1000);
        rect(45, y, w - 65, 1, "#323855");
        text("$" + a + "k", 34, y + 4, muted, 12, "right");
      }
      for (let j = 0; j <= N; j += i === 2 ? 1 : i ? 2 : 24)
        text(data[0][2][j][0].slice(0, 4), X(j), h - 9, muted, 11);
      rect(X(t), 40, 1, h - 73, white);
      data.forEach(([label, col, series], j) => {
        const pts = series.map((a, n) => [X(n), Y(a[1])]);
        if (i !== 2) {
          poly(pts, col + "55", 2);
          poly(pts.slice(0, t + 1), col, 2.6);
        }
        if (i) pts.forEach(([x, y]) => dot(x, y, 4, col));
        dot(...pts[t], 6, col);
        text(
          label,
          45 + (j * (w - 46)) / 3,
          12,
          col,
          w < 395 ? 11 : 13,
          "left",
        );
        if (i === 2)
          pts.forEach(([x, y], n) =>
            text(money(series[n][1]), x, y - 15, white, 12),
          );
      });
      $("#read").textContent =
        data[0][2][t][0] +
        "  ·  " +
        data.map(([name, , s]) => name + " " + money(s[t][1])).join("  /  ");
    };
    draw();
  });
}
function offer() {
  const days = [...DATA.sale, [30, 4150]];
  scene.innerHTML =
    "<div>" +
    head(
      "27 days. <em>Three cuts.</em>",
      "The ad went live on September 3, 2026 at $4,345. Follow the price until it disappeared, then see what concessions did to the monthly cost.",
    ) +
    plot("September 2026 sticker price changes") +
    '<input id="day" aria-label="September date" type="range" min="3" max="30" value="3"><button class="outline" id="run">▶ Play 27 days</button>' +
    read +
    "<details><summary>How often is free rent offset by a price hike?</summary><p>In 220 observed changes adding free months, 36 also raised the gross price. In 161 cases it stayed put and in 23 it fell. These are separate offers across three boroughs.</p></details></div>";
  const range = $("#day");
  function pause() {
    clearInterval(stop);
    stop = 0;
    $("#run").textContent = "▶ Play 27 days";
  }
  draw = () => {
    const t = +range.value,
      { w, h, poly, text, dot, rect } = canvas(),
      X = (d) => 54 + ((d - 3) * (w - 95)) / 27,
      Y = (r) => 36 + ((h - 85) * (4400 - r)) / 650;
    for (const r of [3800, 4000, 4200]) {
      rect(50, Y(r), w - 75, 1, "#39425c");
      text(money(r), 44, Y(r) + 4, muted, 11, "right");
    }
    const pts = [];
    days.forEach(([d, r], i) => {
      if (i) pts.push([X(d), Y(days[i - 1][1])]);
      pts.push([X(d), Y(r)]);
    });
    poly(pts, "#775c4a", 2);
    const current = days.filter((a) => a[0] <= t).pop()[1];
    poly([...pts.filter((a) => a[0] <= X(t)), [X(t), Y(current)]], gold, 3);
    days.slice(0, 4).forEach(([d, r]) => {
      text("Sep " + d, X(d), h - 13, muted, 11);
      dot(X(d), Y(r), 4, gold);
      text(money(r), X(d), Y(r) - 12, white, 12);
    });
    dot(X(t), Y(current), 7, gold);
    if (t === 30) {
      poly(
        [
          [X(30), Y(4150)],
          [X(30), Y(3804)],
        ],
        mint,
        2,
      );
      dot(X(30), Y(3804), 6, mint);
      text("$3,804 effective", X(30) - 10, Y(3804) - 4, mint, 13, "right");
    }
    $("#read").textContent =
      t === 30
        ? "Sep 30 · Delisted. The final $4,150 sticker price worked out to $3,804 after concessions. We don’t know when the discount began or whether a lease was signed."
        : "Sep " +
          t +
          " · " +
          money(current) +
          " gross · " +
          money(4345 - current) +
          " below opening. The last effective ask was $3,804.";
  };
  range.oninput = () => {
    pause();
    draw();
  };
  $("#run").onclick = () => {
    if (stop) return pause();
    range.value = 3;
    draw();
    $("#run").textContent = "Ⅱ Pause";
    stop = setInterval(() => {
      range.value = +range.value + 1;
      draw();
      if (+range.value === 30) pause();
    }, 150);
  };
  draw();
}
function model() {
  const [lo, m, hi] = DATA.forecast;
  scene.innerHTML =
    "<div>" +
    head(
      "Was $3,804 <em>a bargain?</em>",
      "The final offer looked $546 cheaper than the neighborhood median. But compare it with what the model expected for this apartment and the story flips.",
    ) +
    bars([
      ["Area", 4350, "$4,350"],
      ["Building", 3581, "$3,581"],
      ["Model", m, money(m)],
      ["Final ask", 3804, "$3,804"],
    ]) +
    '<div class="read">The apartment finished <b>' +
    money(3804 - m) +
    " above</b> the model’s midpoint, inside its central 80% range of " +
    money(lo) +
    " to " +
    money(hi) +
    ".</div>" +
    "<p>Our model could draw on 928 earlier building ads and the apartment’s own past. The latest prior offer was $3,583. How much harder is it to predict an unfamiliar place?</p>" +
    btns(["Same apartment", "Building only", "No history"]) +
    '<div id="error"></div>' +
    note(
      "Median absolute percentage error by available history, July–November 2026. The groups differ in other ways, so this comparison cannot isolate the effect of having more data.",
    ) +
    "</div>";
  buttons(
    (i) =>
      ($("#error").innerHTML =
        '<strong class="big">' +
        ["3.62", "4.39", "7.62"][i] +
        "%</strong> &nbsp; typical miss · " +
        ["49,604", "29,535", "1,951"][i] +
        " ads"),
  );
}
function calculator() {
  scene.innerHTML =
    "<div>" +
    head(
      "How does <em>your rent</em> compare?",
      "Start with your effective monthly rent. Change the neighborhood, year or bedrooms to see what other apartments advertised.",
    ) +
    '<div class="control"><label class="area">Neighborhood<select id="area"></select></label><label>Bedrooms<select id="beds"><option value="0">Studio</option><option value="1" selected>1 bed</option><option value="2">2 beds</option><option value="3">3 beds</option></select></label><label>Year<select id="year"></select></label><label>Monthly $<input id="rent" inputmode="decimal" type="number" min="1" max="999999" step="any" value="3804"></label></div>' +
    '<div id="result"></div><div id="alternate"></div>' +
    note(
      "The middle half of ads falls between the two quartiles. A difference can reflect size, condition or building amenities. This is a market comparison, not a valuation of your lease.",
    ) +
    '<div class="switch"><button id="share">Share the story ↗</button><button id="reset">Reset</button><a id="deals" href="/deals?utm_source=why_rent&amp;utm_medium=story">See NYC deals →</a></div><small id="recap" role="status"></small></div>';
  const a = $("#area"),
    b = $("#beds"),
    y = $("#year"),
    r = $("#rent");
  if (!/^https?:$/.test(location.protocol)) $("#deals").hidden = true;
  for (let j = 2026; j >= 2018; j--) y.add(new Option(j, j));
  const options = [...new Set(DATA.areas.map((t) => t[0]))].sort();
  for (let name of options)
    a.add(new Option(short(name) + " · " + cap(name.split("/")[0]), name));
  function update() {
    let row = DATA.areas.find(
      (t) => t[0] === a.value && t[1] === +b.value && t[2] === +y.value,
    );
    const el = $("#result"),
      alt = $("#alternate");
    alt.replaceChildren();
    if (!row) {
      el.textContent =
        "Fewer than 20 matching ads. Select a different year, bedroom count or neighborhood.";
      return;
    }
    if (!r.value || !r.validity.valid) {
      el.textContent = "Enter a positive monthly rent up to $999,999.";
      return;
    }
    let [, , , n, m, l, h] = row,
      d = +r.value - m;
    el.innerHTML =
      '<div class="figure"><small>JUL–NOV ' +
      y.value +
      " &nbsp; / &nbsp; " +
      num(n) +
      ' ADS</small><div class="big">' +
      money(m) +
      "</div>Median effective ask · " +
      short(a.value) +
      "</div>" +
      plot("Middle half of advertised rents and your entered rent") +
      '<div class="read">' +
      (Math.abs(d) < 0.5
        ? "Right at the median."
        : money(Math.abs(d)) +
          " a month " +
          (d > 0 ? "above" : "below") +
          " the median. That’s <b>" +
          money(Math.abs(d) * 12) +
          "</b> over a year.") +
      "</div>";
    if (
      a.value === "brooklyn/Downtown Brooklyn" &&
      +b.value === 1 &&
      +y.value === 2026
    ) {
      const title = document.createElement("label");
      title.className = "fine";
      title.textContent = "Try a different building in this neighborhood";
      const pick = document.createElement("select"),
        message = document.createElement("p");
      DATA.blocks.forEach(([ours, , , price], i) =>
        pick.add(
          new Option(
            (ours ? "Featured building" : "Building " + (i + 1)) +
              " · " +
              money(price),
            i,
            ours,
            ours,
          ),
        ),
      );
      pick.onchange = () => {
        const [, , , price, count] = DATA.blocks[+pick.value],
          gap = +r.value - price;
        message.textContent =
          "Across " +
          count +
          " ads, the building median was " +
          money(price) +
          ". Your figure is " +
          (Math.abs(gap) < 0.5
            ? "the same."
            : money(Math.abs(gap)) + (gap > 0 ? " higher." : " lower."));
      };
      message.className = "note";
      title.append(pick);
      alt.append(title, message);
      pick.onchange();
    }
    const { w, rect, text } = canvas(),
      min = Math.min(+r.value, l) * 0.85,
      max = Math.max(+r.value, h) * 1.13,
      X = (v) => 22 + ((w - 44) * (v - min)) / (max - min);
    rect(22, 42, w - 44, 10, "#333d56");
    rect(X(l), 42, Math.max(1, X(h) - X(l)), 10, mint);
    rect(X(m), 35, 2, 24, white);
    rect(X(+r.value), 25, 3, 33, gold);
    text(
      "You " + money(+r.value),
      Math.min(w - 54, Math.max(56, X(+r.value))),
      16,
      gold,
    );
    text("Middle 50%   " + money(l) + " – " + money(h), w / 2, 82, mint, 13);
  }
  function reset() {
    a.value = "brooklyn/Downtown Brooklyn";
    b.value = 1;
    r.value = 3804;
    y.value = 2026;
    update();
  }
  for (let f of [a, b, y, r]) f.oninput = update;
  $("#reset").onclick = reset;
  $("#share").onclick = share;
  reset();
  draw = update;
}
async function share() {
  const url = location.origin + location.pathname;
  const text =
    "A Brooklyn one-bedroom started at $4,345. Where did it end up? Follow the listing and check your own rent.";
  const local = !/^https?:$/.test(location.protocol);
  try {
    if (navigator.share && !local)
      return await navigator.share({ title: document.title, text, url });
    await navigator.clipboard.writeText(local ? text : text + " " + url);
    $("#recap").textContent = local
      ? "Caption copied. Attach the offline story to share."
      : "Link copied.";
  } catch (e) {
    if (e.name !== "AbortError") $("#recap").textContent = local ? text : url;
  }
}
function intro() {
  scene.innerHTML =
    '<div class="hero"><div><div class="kicker">ONE APARTMENT &nbsp; / &nbsp; 2.7 MILLION ADS</div><h1>What makes <em>the rent?</em></h1><p>A Brooklyn one-bedroom hit the market at $4,345. Follow it through three price cuts, then see how your own rent stacks up.</p></div><figure><img width="1536" height="1024" src="room.webp" alt="Illustrated cutaway of a one-bedroom apartment in warm afternoon light"><div class="price">OPENING ASK<b>$4,345</b></div><figcaption>Downtown Brooklyn · 621 sq ft · Illustrated layout</figcaption></figure></div>';
}
const chapters = [
  intro,
  () => map(false),
  () => map(true),
  building,
  unit,
  time,
  offer,
  model,
  calculator,
];
function go(i) {
  clearInterval(stop);
  stop = 0;
  page = i;
  draw = null;
  all("nav button").forEach((b, k) =>
    b.setAttribute("aria-current", k === i ? "step" : "false"),
  );
  $("#jump").value = i;
  $("#prev").disabled = i === 0;
  $("#next").textContent = labels[i] + " →";
  chapters[i]();
  if (audio?.state === "running")
    tone([60, 64, 67, 71, 74, 72, 67, 64, 60][i], 0.75, 0.045);
  if ($("main").getBoundingClientRect().top < 0)
    $("main").scrollIntoView({
      block: "start",
      behavior: reduce ? "instant" : "smooth",
    });
}
names.forEach((name, i) => {
  const b = document.createElement("button");
  b.textContent = name;
  b.dataset.n = "0" + i;
  b.onclick = () => go(i);
  $("nav").append(b);
  $("#jump").add(new Option("0" + i + " / " + name, i));
});
$("#jump").onchange = (e) => go(+e.target.value);
$("#home").onclick = () => go(0);
$("#mine").onclick = () => go(8);
$("#prev").onclick = () => go(Math.max(0, page - 1));
$("#next").onclick = () => go((page + 1) % chapters.length);
document.addEventListener("keydown", (e) => {
  if (
    e.target.matches("select,input,button,summary") ||
    e.altKey ||
    e.metaKey ||
    e.ctrlKey
  )
    return;
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    e.preventDefault();
    go(Math.max(0, Math.min(8, page + (e.key === "ArrowRight" ? 1 : -1))));
  }
});
window.addEventListener("resize", () => draw?.());
let audio,
  beat = 0,
  loop;
function tone(midi, duration, gain, delay = 0) {
  if (!audio || audio.state !== "running") return;
  const osc = audio.createOscillator(),
    amp = audio.createGain(),
    t = audio.currentTime + delay;
  osc.type = midi < 50 ? "triangle" : "sine";
  osc.frequency.value = 440 * 2 ** ((midi - 69) / 12);
  amp.gain.setValueAtTime(0, t);
  amp.gain.linearRampToValueAtTime(gain, t + 0.018);
  amp.gain.exponentialRampToValueAtTime(0.0001, t + duration);
  osc.connect(amp).connect(audio.destination);
  osc.start(t);
  osc.stop(t + duration + 0.04);
}
function music() {
  const j = beat % 16;
  tone(
    [38, 45, 48, 42, 43, 50, 53, 47, 36, 43, 47, 40, 45, 52, 55, 39][j],
    0.55,
    0.045,
  );
  if (j % 2 === 0)
    [
      [53, 60, 64, 69],
      [53, 59, 64, 69],
      [52, 59, 62, 67],
      [55, 61, 65, 71],
    ][j >> 2].forEach((n, i) =>
      tone(n, 1.35, 0.028, i * 0.027 + (j % 4 ? 0.34 : 0)),
    );
  if (j % 4 === 1) tone([76, 74, 71, 73][j >> 2], 0.55, 0.03, 0.33);
  beat++;
}
async function sound(on) {
  if (on) {
    audio ??= new AudioContext();
    await audio.resume();
    music();
    loop = setInterval(music, 685);
  } else {
    clearInterval(loop);
    await audio.suspend();
  }
  $("#music").textContent = on ? "♫ Sound on" : "♫ Sound off";
  $("#music").setAttribute("aria-pressed", on);
}
$("#music").onclick = () =>
  sound(!audio || audio.state !== "running").catch(
    () => ($("#music").textContent = "Audio unavailable"),
  );
document.addEventListener("visibilitychange", () => {
  if (document.hidden && audio?.state === "running") sound(false);
});
go(0);
document.fonts.ready.then(() => draw?.());
