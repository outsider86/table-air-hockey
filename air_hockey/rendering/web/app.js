// Air Hockey browser frontend.
//
// Connects to the Python server over WebSocket, draws the table + entities,
// and sends keyboard input as continuous-velocity commands. The server
// chooses whether to use those commands (KeyboardRunner / MixedRunner) or
// ignore them (PolicyDuelRunner).

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const stepEl = document.getElementById("step");
const modeEl = document.getElementById("mode");
const rewardEl = document.getElementById("reward");
const actionEl = document.getElementById("action");
const phasesEl = document.getElementById("phases");
const keysEl = document.getElementById("keys");

// Keep in sync with AirHockeyConfig.max_striker_speed default.
const STRIKER_SPEED = 1.5;
const TRAIL_LEN = 64;

const KEYS_LEFT = ["KeyW", "KeyA", "KeyS", "KeyD"];
const KEYS_RIGHT = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
const TRACKED = new Set([...KEYS_LEFT, ...KEYS_RIGHT]);

const keys = new Set();
const trail = [];
let ws = null;

function worldToScreen(x, y, table, cw, ch) {
  const sx = (cw * (x + table.length / 2)) / table.length;
  const sy = (ch * (table.width / 2 - y)) / table.width;
  return [sx, sy];
}

function fitCanvasToTable(table) {
  const targetW = canvas.width;
  const targetH = (targetW * table.width) / table.length;
  if (Math.abs(canvas.height - targetH) > 1) canvas.height = Math.round(targetH);
}

function drawTarget(ctx, table, cw, ch, x, y, color) {
  const [sx, sy] = worldToScreen(x, y, table, cw, ch);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(sx - 6, sy);
  ctx.lineTo(sx + 6, sy);
  ctx.moveTo(sx, sy - 6);
  ctx.lineTo(sx, sy + 6);
  ctx.stroke();
}

function draw(snapshot) {
  const { table, entities, debug } = snapshot;
  fitCanvasToTable(table);
  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  // Center line + center circle.
  ctx.strokeStyle = "rgba(255,255,255,0.25)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cw / 2, 0);
  ctx.lineTo(cw / 2, ch);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cw / 2, ch / 2, ch * 0.12, 0, Math.PI * 2);
  ctx.stroke();

  // (Forward-limit lines are drawn LAST below, on top of strikers + puck,
  // so they remain visible regardless of where the entities sit.)

  // Goal slots.
  const goalScreenH = (ch * table.goal_width) / table.width;
  ctx.fillStyle = "#222";
  ctx.fillRect(0, (ch - goalScreenH) / 2, 8, goalScreenH);
  ctx.fillRect(cw - 8, (ch - goalScreenH) / 2, 8, goalScreenH);

  // Puck trail.
  ctx.strokeStyle = "rgba(255,235,150,0.5)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < trail.length; i++) {
    const [x, y] = worldToScreen(trail[i][0], trail[i][1], table, cw, ch);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Debug overlay: per-side target + aim markers, when in policy mode.
  if (debug) {
    if (debug.left) {
      drawTarget(ctx, table, cw, ch, debug.left.target[0], debug.left.target[1], "rgba(120,180,255,0.7)");
      drawTarget(ctx, table, cw, ch, debug.left.aim[0], debug.left.aim[1], "rgba(120,180,255,0.4)");
    }
    if (debug.right) {
      drawTarget(ctx, table, cw, ch, debug.right.target[0], debug.right.target[1], "rgba(255,150,150,0.7)");
      drawTarget(ctx, table, cw, ch, debug.right.aim[0], debug.right.aim[1], "rgba(255,150,150,0.4)");
    }
  }

  // Strikers.
  const strikerColors = ["#3da9ff", "#ff5a5a"];
  entities.strikers.forEach((s, i) => {
    const [sx, sy] = worldToScreen(s.pos[0], s.pos[1], table, cw, ch);
    const r = (s.radius / table.length) * cw;
    ctx.fillStyle = strikerColors[i];
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,0.4)";
    ctx.lineWidth = 2;
    ctx.stroke();
  });

  // Puck.
  const [px, py] = worldToScreen(
    entities.puck.pos[0],
    entities.puck.pos[1],
    table,
    cw,
    ch,
  );
  const pr = (entities.puck.radius / table.length) * cw;
  ctx.fillStyle = "#ffd24a";
  ctx.beginPath();
  ctx.arc(px, py, pr, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 1;
  ctx.stroke();

  // Forward-limit lines (drawn LAST so they overlay strikers, puck, and
  // trail). Bold white dashed verticals at x = +-forward_limit_x — the
  // boundary neither striker can cross.
  if (table.forward_limit_x && table.forward_limit_x > 0) {
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.95)";
    ctx.lineWidth = 3;
    ctx.setLineDash([12, 8]);
    for (const sign of [-1, +1]) {
      const [lx] = worldToScreen(sign * table.forward_limit_x, 0, table, cw, ch);
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, ch);
      ctx.stroke();
    }
    ctx.restore();
  }
}

// One-time sanity log so you can confirm the snapshot is carrying
// the forward limit (open DevTools → Console).
let _loggedForwardLimit = false;

function clipToSpeed(x, y, maxSpeed) {
  const m = Math.hypot(x, y);
  if (m < 1e-6) return [0, 0];
  return [(x / m) * maxSpeed, (y / m) * maxSpeed];
}

function readActions() {
  let p1x = 0, p1y = 0;
  if (keys.has("KeyW")) p1y += 1;
  if (keys.has("KeyS")) p1y -= 1;
  if (keys.has("KeyA")) p1x -= 1;
  if (keys.has("KeyD")) p1x += 1;
  let p2x = 0, p2y = 0;
  if (keys.has("ArrowUp")) p2y += 1;
  if (keys.has("ArrowDown")) p2y -= 1;
  if (keys.has("ArrowLeft")) p2x -= 1;
  if (keys.has("ArrowRight")) p2x += 1;
  return {
    type: "action",
    player_1: clipToSpeed(p1x, p1y, STRIKER_SPEED),
    player_2: clipToSpeed(p2x, p2y, STRIKER_SPEED),
  };
}

function fmtVec(v) { return `(${v[0].toFixed(2)}, ${v[1].toFixed(2)})`; }

function updateOverlay(action, snapshot) {
  if (actionEl) actionEl.textContent = `P1=${fmtVec(action.player_1)}  P2=${fmtVec(action.player_2)}`;
  if (keysEl) keysEl.textContent = "Held: " + (keys.size === 0 ? "(none)" : [...keys].join(" + "));
  if (snapshot && phasesEl) {
    const left = snapshot.debug?.left?.phase ?? "-";
    const right = snapshot.debug?.right?.phase ?? "-";
    phasesEl.textContent = `L=${left}  R=${right}`;
  }
}

function sendCurrentAction(snapshot) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const action = readActions();
  try { ws.send(JSON.stringify(action)); } catch (e) {}
  updateOverlay(action, snapshot);
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => { statusEl.textContent = "Connected"; };
  ws.onclose = () => { statusEl.textContent = "Disconnected. Retrying in 2s..."; setTimeout(connect, 2000); };
  ws.onerror = () => { statusEl.textContent = "WebSocket error"; };
  ws.onmessage = (event) => {
    let data;
    try { data = JSON.parse(event.data); } catch (e) { return; }
    if (!_loggedForwardLimit) {
      _loggedForwardLimit = true;
      console.log(
        "[air-hockey] table.forward_limit_x =",
        data.table.forward_limit_x,
        "(white dashed lines should be drawn at x = +-this)"
      );
    }
    trail.push(data.entities.puck.pos);
    if (trail.length > TRAIL_LEN) trail.shift();
    if (data.terminated || data.truncated) trail.length = 0;
    stepEl.textContent = data.step;
    modeEl.textContent = data.mode ?? "-";
    rewardEl.textContent = data.reward.toFixed(2);
    draw(data);
    sendCurrentAction(data);
  };
}

window.addEventListener("keydown", (e) => {
  if (!TRACKED.has(e.code)) return;
  e.preventDefault();
  if (e.repeat) return;
  if (!keys.has(e.code)) { keys.add(e.code); sendCurrentAction(); }
});
window.addEventListener("keyup", (e) => {
  if (!TRACKED.has(e.code)) return;
  e.preventDefault();
  if (keys.delete(e.code)) sendCurrentAction();
});
window.addEventListener("blur", () => {
  if (keys.size > 0) { keys.clear(); sendCurrentAction(); }
});

connect();
