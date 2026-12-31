"use strict";

const $ = id => document.getElementById(id);
const { width, height, actions, readings, truth, beacons, modes } = data;
const last = actions.length;
let t = Math.min(36, last);
let method = "filter";
let timer = null;
const canvas = $("board");
const ctx = canvas.getContext("2d");
const size = 172;
const left = 54;
const topMargin = 44;
let hovered = -1;

// Fixed offsets keep the texture still when the time slider moves.
let seed = 41;
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}

const dots = Array.from({ length: 4800 }, () => {
  const angle = 2 * Math.PI * random();
  const radius = 0.46 * Math.pow(random(), 0.68);
  return [size * radius * Math.cos(angle), size * radius * Math.sin(angle)];
});

function map(row, best, [tx, ty, heading]) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = canvas.clientWidth < 480 ? "39px Georgia" : "29px Georgia";
  ctx.textAlign = "center";
  ctx.fillStyle = "#5f6256";
  for (let x = 0; x < width; x++) ctx.fillText(x, left + (x + .5) * size, 34);
  for (let y = 0; y < height; y++) ctx.fillText(y, 22, topMargin + (y + .5) * size + 8);
  row.forEach((probability, index) => {
    const x = index % width;
    const y = Math.floor(index / width);
    ctx.save();
    ctx.translate(left + x * size, topMargin + y * size);
    ctx.strokeStyle = "#ccc9bc";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(0, 0, size, size);
    if (index === best || index === hovered) {
      ctx.strokeStyle = index === best ? "#245344" : "#b7781d";
      ctx.lineWidth = index === best ? 5 : 3;
      ctx.strokeRect(3, 3, size - 6, size - 6);
    }
    ctx.save();
    ctx.translate(size / 2, size / 2);
    ctx.rotate(index * 2.4);
    ctx.fillStyle = "#122e26";
    for (let i = 0; i < Math.round(probability * dots.length); i++) {
      const [dx, dy] = dots[i];
      ctx.fillRect(dx, dy, 3.4, 3.4);
    }
    ctx.restore();
    if (beacons.some(([bx, by]) => bx === x && by === y)) {
      ctx.save();
      ctx.translate(24, 24);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#ab7621";
      ctx.fillRect(-10, -10, 20, 20);
      ctx.restore();
    }
    if (tx === x && ty === y) {
      ctx.translate(size / 2, size / 2);
      ctx.rotate(heading * Math.PI / 2);
      ctx.fillStyle = "#b83e14";
      ctx.strokeStyle = "#f5f2e9";
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(0, -31);
      ctx.lineTo(24, 25);
      ctx.lineTo(0, 14);
      ctx.lineTo(-24, 25);
      ctx.closePath();
      ctx.stroke();
      ctx.fill();
    }
    ctx.restore();
  });
  $("inspect").textContent = hovered < 0 ? "Darker cells are more likely." :
    `(${hovered % width}, ${Math.floor(hovered / width)}) · ${percent(row[hovered])}`;
}

canvas.onpointermove = event => {
  const scale = canvas.width / canvas.clientWidth;
  const x = Math.floor((event.offsetX * scale - left) / size);
  const y = Math.floor((event.offsetY * scale - topMargin) / size);
  const next = x >= 0 && x < width && y >= 0 && y < height ? y * width + x : -1;
  if (next !== hovered) {
    hovered = next;
    draw();
  }
};
canvas.onpointerleave = () => { hovered = -1; draw(); };

const pose = ([x, y, d]) => `(${x}, ${y}) ${"NESW"[d]}`;
const bestCell = row => row.indexOf(Math.max(...row));
const percent = p => (100 * p).toFixed(1) + "%";

function draw() {
  const mode = $("mode").value;
  const row = modes[mode][method][t];
  const best = bestCell(row);
  const x = best % width;
  const y = Math.floor(best / width);
  const [tx, ty] = truth[t];
  const distance = Math.abs(x - tx) + Math.abs(y - ty);
  map(row, best, truth[t]);
  const actual = ty * width + tx;
  const other = method === "filter" ? "smooth" : "filter";
  const alternative = modes[mode][other][t][actual];
  const uniform = row.every(p => p === row[0]);
  $("story").textContent = uniform ? "Every square is equally likely." :
    distance === 0 ? "The estimate lands on target." :
    `Off by ${distance} ${distance === 1 ? "square" : "squares"}.`;
  $("method").textContent = uniform ?
    `All ${row.length} cells have probability ${percent(row[0])}. The outline marks the first tied cell in reading order.` :
    `The ${method === "filter" ? "filter" : "smoother"} assigns ${percent(row[best])} to (${x}, ${y}). ` +
    (distance ? `It gives the robot’s actual cell, (${tx}, ${ty}), just ${percent(row[actual])}.` :
      `The remaining ${percent(1 - row[best])} is spread across the rest of the map.`);
  $("prompt").textContent = t === last ?
    "At the last step there are no later readings. Filter and Smooth now agree." :
    method === "filter" ?
      `Try Smooth. Later readings put the probability of the true cell at ${percent(alternative)}.` :
      `What could the robot know at the time? Filter gives the true cell ${percent(alternative)}.`;
  canvas.setAttribute("aria-label", $("method").textContent);
  $("estimate").textContent = `(${x}, ${y})`;
  $("truth").textContent = pose(truth[t]);
  $("path").textContent = pose(modes[mode].path[t]);
  const command = { F: "Forward", R: "Turn right", L: "Turn left", S: "Stay" };
  $("action").textContent = t ? command[actions[t - 1]] : "Initial state";
  const [seen, wall] = readings[t - 1] || [];
  $("beacon").textContent = !t ? "—" : ["wall", "none"].includes(mode) ? "Hidden" :
    seen ? "Detected" : "No signal";
  $("wall").textContent = !t ? "—" : ["beacon", "none"].includes(mode) ? "Hidden" : wall;
  $("counter").textContent = `Step ${t} / ${last}`;
  $("step").value = t;
  $("cursor").style.left = `${100 * t / last}%`;
  $("previous").disabled = t === 0;
  $("next").disabled = t === last;
}

function refresh() {
  const rows = modes[$("mode").value][method];
  for (const name of ["filter", "smooth"]) $(name).setAttribute("aria-pressed", name === method);
  const points = rows.map((row, i) => `${1000 * i / last},${60 * (1 - Math.max(...row))}`).join(" ");
  $("line").setAttribute("points", points);
  $("area").setAttribute("points", "0,60 " + points + " 1000,60");
  const hits = rows.reduce((count, row, i) => {
    const [x, y] = truth[i];
    return count + Number(i > 0 && bestCell(row) === y * width + x);
  }, 0);
  $("summary").textContent = `${hits} / ${last} cells correct`;
  draw();
}

function pause() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}

function seek(step) {
  pause();
  t = Math.max(0, Math.min(last, step));
  draw();
}

function play() {
  if (timer !== null) return pause();
  if (t === last) seek(0);
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    t++;
    draw();
    if (t === last) pause();
  }, Number($("speed").value));
}

$("step").max = last;
$("step").oninput = event => seek(Number(event.target.value));
$("play").onclick = play;
$("previous").onclick = () => seek(t - 1);
$("next").onclick = () => seek(t + 1);
$("mode").onchange = refresh;
$("speed").onchange = () => {
  if (timer !== null) {
    pause();
    play();
  }
};
for (const name of ["filter", "smooth"]) {
  $(name).onclick = () => {
    method = name;
    refresh();
  };
}
document.addEventListener("keydown", event => {
  if (event.target !== document.body || event.altKey || event.ctrlKey || event.metaKey) return;
  if (!["Space", "ArrowLeft", "ArrowRight"].includes(event.code)) return;
  event.preventDefault();
  if (event.code === "Space") play();
  else seek(t + (event.code === "ArrowLeft" ? -1 : 1));
});
$("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
  link.download = `localization-${data.seed}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
$("run").textContent = `Seed ${data.seed} · ${width} × ${height} grid · ${width * height * 4} states`;

window.addEventListener("resize", draw);
refresh();
