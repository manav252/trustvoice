// TrustVoice web phone: browser-to-browser calls (WebRTC), end-to-end encrypted messages,
// caller ID and spam rules, and the on-device AI-voice check. Everything except signalling and
// message relay stays in this browser.
import { contactMoneyAsk, decide, DELIVERY_TIP, familyAlertAllowed, familyAlertText, matchScam, normalise, series, CATEGORIES, FAMILY, RULES_VERSION } from "./logic.js";
import { Capture16k, LiveVoiceCheck, checkRecording, loadMeta } from "./detector.js";
import { ScamSpeechCheck } from "./speech.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ---- Storage: each tab has its own number; data is kept per number ---------------------------
let me = sessionStorage.getItem("tv:me");
const store = {
  get(k, d) { try { const v = localStorage.getItem(`tv:${me}:${k}`); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { localStorage.setItem(`tv:${me}:${k}`, JSON.stringify(v)); },
};
const DEFAULTS = { autoBlock: false, threshold: 90, blockHidden: false, voice: true, speech: true, autoEnd: false, scam: true,
  familyAlert: true, familyWhen: "20", myName: "", showHeard: false };
const settings = () => ({ ...DEFAULTS, ...store.get("settings", {}) });
const contacts = () => store.get("contacts", []);
const contactName = (n) => (contacts().find((c) => normalise(c.number) === normalise(n)) || {}).name || null;
const blocked = () => store.get("blocked", {});
const reports = () => store.get("reports", {});

function check(number) {
  const s = settings();
  const name = contactName(number);
  const v = decide(
    { number, isContact: !!name, isBlocked: !!blocked()[normalise(number)], userReports: reports()[normalise(number)] || 0 },
    { autoBlock: s.autoBlock, blockHidden: s.blockHidden, blockThreshold: s.threshold / 100 },
  );
  return { number, name, verdict: v };
}

function callerLabel(c) {
  const v = c.verdict;
  if (v.seriesLabel) return { text: v.seriesLabel, cls: "info" };
  if (v.action === "block") return { text: "Blocked: " + v.reasons.join(", "), cls: "warn" };
  if (v.action === "warn") return { text: "Possible spam: " + v.reasons.join(", "), cls: "warn" };
  if (c.name) return { text: "Saved contact", cls: "ok" };
  return { text: "Not in your contacts", cls: "info" };
}

function blockNumber(n, reason) {
  const k = normalise(n);
  if (!k || series(k)) { toast("This number is in a TRAI-registered series (1600 or 140) and cannot be blocked by apps."); return false; }
  const b = blocked(); b[k] = { at: Date.now(), reason }; store.set("blocked", b);
  const r = reports(); r[k] = (r[k] || 0) + 1; store.set("reports", r);
  return true;
}
function unblock(n) { const b = blocked(); delete b[normalise(n)]; store.set("blocked", b); }

let toastTimer;
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 4000);
}
const fmtTime = (ms) => new Date(ms).toLocaleString([], { dateStyle: "short", timeStyle: "short" });
const fmtDur = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// ---- Signalling connection -----------------------------------------------------------------
let ws = null, wsReady = false;
const peerWaiters = new Map();

async function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/api/v1/phone/ws`);
  ws.onopen = async () => {
    ws.send(JSON.stringify({ type: "register", number: me, key: await myPublicKey() }));
  };
  ws.onmessage = (e) => onServer(JSON.parse(e.data));
  ws.onclose = () => { wsReady = false; $("conn").classList.remove("on"); setTimeout(connect, 2000); };
}
const send = (m) => ws && ws.readyState === 1 && ws.send(JSON.stringify(m));

function onServer(m) {
  if (m.type === "registered") { wsReady = true; $("conn").classList.add("on"); $("conn").title = "Connected"; }
  else if (m.type === "error") {
    if (/in use/.test(m.error)) { sessionStorage.removeItem("tv:me"); ws.onclose = null; ws.close(); showOnboard(m.error); }
    else toast(m.error);
  } else if (m.type === "peer") {
    const w = peerWaiters.get(m.number); peerWaiters.delete(m.number); if (w) w(m);
  } else if (m.type === "signal") onSignal(m.from, m.data || {});
  else if (m.type === "msg") onMessage(m);
}
function lookup(number) {
  return new Promise((resolve) => {
    peerWaiters.set(number, resolve);
    send({ type: "lookup", to: number });
    setTimeout(() => { if (peerWaiters.get(number) === resolve) { peerWaiters.delete(number); resolve(null); } }, 4000);
  });
}

// ---- End-to-end encrypted messages (ECDH P-256 -> AES-GCM 256) ------------------------------
const b64 = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf)));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
let keyPair = null;
const aesCache = new Map();

async function myKeys() {
  if (keyPair) return keyPair;
  const saved = store.get("keypair", null);
  if (saved) {
    keyPair = {
      publicJwk: saved.publicJwk,
      privateKey: await crypto.subtle.importKey("jwk", saved.privateJwk, { name: "ECDH", namedCurve: "P-256" }, false, ["deriveKey"]),
    };
  } else {
    const kp = await crypto.subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveKey"]);
    const publicJwk = await crypto.subtle.exportKey("jwk", kp.publicKey);
    const privateJwk = await crypto.subtle.exportKey("jwk", kp.privateKey);
    store.set("keypair", { publicJwk, privateJwk });
    keyPair = { publicJwk, privateKey: kp.privateKey };
  }
  return keyPair;
}
async function myPublicKey() {
  const { publicJwk } = await myKeys();
  return { kty: publicJwk.kty, crv: publicJwk.crv, x: publicJwk.x, y: publicJwk.y };
}
async function aesFor(peerJwk) {
  const id = peerJwk.x + peerJwk.y;
  if (aesCache.has(id)) return aesCache.get(id);
  const pub = await crypto.subtle.importKey("jwk", peerJwk, { name: "ECDH", namedCurve: "P-256" }, false, []);
  const key = await crypto.subtle.deriveKey({ name: "ECDH", public: pub }, (await myKeys()).privateKey,
    { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
  aesCache.set(id, key);
  return key;
}
async function safetyNumber(peerJwk) {
  const mine = await myPublicKey();
  const parts = [mine.x + mine.y, peerJwk.x + peerJwk.y].sort().join("|");
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(parts)));
  const hex = [...h.slice(0, 10)].map((b) => b.toString(16).padStart(2, "0")).join("");
  return hex.match(/.{4}/g).join(" ");
}
// Trust on first use: remember each peer's key and warn if it changes.
function rememberKey(number, jwk) {
  const known = store.get("peerKeys", {});
  const id = jwk.x + jwk.y;
  const changed = known[number] && known[number] !== id;
  known[number] = id; store.set("peerKeys", known);
  return changed;
}

const threads = () => store.get("threads", {});
function addMessage(number, msg) {
  const t = threads(); (t[number] ||= []).push(msg); store.set("threads", t);
}

async function sendMessage(to, text, kind = "text") {
  const peer = await lookup(to);
  if (!peer || !peer.key) { toast("That number has not opened the web phone yet, so there is no key to encrypt to."); return false; }
  const changed = rememberKey(to, peer.key);
  const key = await aesFor(peer.key);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, new TextEncoder().encode(JSON.stringify({ t: text, k: kind })));
  const id = crypto.randomUUID();
  send({ type: "msg", to, id, iv: b64(iv), ct: b64(ct), at: Date.now() });
  addMessage(to, { dir: "out", text, at: Date.now(), keyChanged: changed, kind });
  return true;
}

async function onMessage(m) {
  if (!m.key) return;
  let text;
  try {
    const key = await aesFor(m.key);
    const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: unb64(m.iv) }, key, unb64(m.ct));
    text = new TextDecoder().decode(pt);
  } catch { text = null; }
  let kind = "text";
  try { const o = JSON.parse(text); if (o && typeof o.t === "string") { text = o.t; kind = o.k === "alert" ? "alert" : "text"; } } catch {}
  if (text == null) return;
  const from = m.from;
  if (blocked()[normalise(from)]) return;  // blocked senders are dropped silently
  const changed = rememberKey(from, m.key);
  const s = settings();
  const scam = kind === "text" && s.scam && !contactName(from) ? matchScam(text) : null;
  addMessage(from, { dir: "in", text, at: m.at || Date.now(), keyChanged: changed, unread: true, kind });
  const who = contactName(from) || from;
  if (kind === "alert") { toast(`FAMILY ALERT from ${who}: possible scam call. Open Messages.`); if (openThread === from) renderThread(); }
  else if (openThread === from) renderThread(); else {
    toast(scam && scam.level === "high" ? `Possible scam message from ${who}` : `New message from ${who}`);
  }
  renderThreads();
}

// Scam check of a received message with the current rules. Run when the message is shown, not
// stored with it, so rule updates apply to older messages too.
// Messages from unknown numbers get a warning for any scam sign. Messages from saved contacts
// are trusted unless the sign is strong (asks for an OTP, PIN or money...): their account may
// have been hacked, so the warning says to call them and check, not that they are a scammer.
function messageScam(from, m) {
  if (m.dir !== "in" || m.kind === "alert" || !settings().scam) return null;
  const r = matchScam(m.text);
  const name = contactName(from);
  if (!name) return r.level === "none" ? null : r;
  if (r.level === "high") return { ...r, contact: name };
  return contactMoneyAsk(m.text) ? { level: "high", categories: ["URGENT_MONEY"], contact: name } : null;
}

// ---- Calls (WebRTC, peer to peer) -------------------------------------------------------------
let call = null;

async function voiceStream() {
  if ($("voiceSource").value === "file") {
    const f = $("voiceFile").files[0];
    if (!f) { toast("Choose an audio file first."); return null; }
    const ctx = new AudioContext();
    const buf = await ctx.decodeAudioData(await f.arrayBuffer());
    const dest = ctx.createMediaStreamDestination();
    return { stream: dest.stream, play: () => { const s = ctx.createBufferSource(); s.buffer = buf; s.connect(dest); s.start(); }, close: () => ctx.close() };
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    return { stream, play: () => {}, close: () => stream.getTracks().forEach((t) => t.stop()) };
  } catch (e) {
    toast("No microphone (blocked or unavailable). The call will only receive audio.");
    return { stream: null, play: () => {}, close: () => {} };
  }
}

function iceDone(pc) {
  return new Promise((resolve) => {
    if (pc.iceGatheringState === "complete") return resolve();
    const t = setTimeout(resolve, 2500);
    pc.addEventListener("icegatheringstatechange", () => {
      if (pc.iceGatheringState === "complete") { clearTimeout(t); resolve(); }
    });
  });
}

async function startChecks(stream) {
  const c = call;
  $("scamHeard").hidden = true;
  c.capture = new Capture16k();
  try { await c.capture.start(stream); } catch (e) { setVoice({ state: "error", error: e.message }); return; }
  if (call !== c) { c.capture.stop(); return; }
  if (settings().voice) { c.check = new LiveVoiceCheck(onVoice); c.check.start(c.capture); }
  if (settings().speech) {
    c.speech = new ScamSpeechCheck(onScam, { callerIsContact: !!c.info.name, callerSeries: c.info.verdict.seriesLabel });
    if (settings().showHeard) {
      const heard = {};
      $("scamHeard").hidden = false; $("scamHeard").textContent = "Heard: (nothing yet)";
      c.speech.onHeard = (lang, text) => {
        if (call !== c) return;
        heard[lang] = text;
        $("scamHeard").textContent = "Heard: " + Object.entries(heard).map(([l, t]) => `[${l}] ${t || "…"}`).join("  ");
      };
    }
    c.speech.start(c.capture);
  }
}

function newPc() {
  // No STUN/TURN servers: calls work between tabs on one computer or devices on one network,
  // and no third party learns that a call happened.
  const pc = new RTCPeerConnection({ iceServers: [] });
  pc.ontrack = (e) => {
    const stream = e.streams[0] || new MediaStream([e.track]);
    $("remoteAudio").srcObject = stream;
    if (call && !call.capture && (settings().voice || settings().speech)) startChecks(stream);
  };
  pc.onconnectionstatechange = () => {
    if (!call || call.pc !== pc) return;
    if (pc.connectionState === "connected" && !call.startedAt) {
      call.startedAt = Date.now();
      call.voice && call.voice.play();
      setCallState("On call");
      call.timer = setInterval(() => { $("callTimer").textContent = fmtDur((Date.now() - call.startedAt) / 1000); }, 500);
    } else if (pc.connectionState === "failed") endCall("failed", true);
  };
  return pc;
}

async function startCall(number) {
  number = normalise(number) || number;
  if (!NUMBER_RE.test(number)) { toast("Enter a 10-digit number."); return; }
  if (number === me) { toast("That is this tab's own number. Open another tab to call it."); return; }
  if (call) return;
  if (!wsReady) { toast("Not connected to the server yet."); return; }
  const voice = await voiceStream();
  if (!voice) return;
  const pc = newPc();
  call = { peer: number, dir: "out", pc, voice, info: check(number) };
  if (voice.stream) voice.stream.getTracks().forEach((t) => pc.addTrack(t, voice.stream));
  else pc.addTransceiver("audio", { direction: "recvonly" });
  showCall("Calling…");
  await pc.setLocalDescription(await pc.createOffer());
  await iceDone(pc);
  if (!call || call.pc !== pc) return;
  send({ type: "signal", to: number, data: { kind: "offer", sdp: pc.localDescription.sdp } });
  call.ringTimer = setTimeout(() => call && !call.startedAt && hangUp("no answer"), 40000);
}

function onSignal(from, d) {
  if (d.kind === "offer") {
    if (call) { send({ type: "signal", to: from, data: { kind: "busy" } }); logCall({ number: from, dir: "in", outcome: "missed (busy)" }); return; }
    const info = check(from);
    if (info.verdict.action === "block") {
      send({ type: "signal", to: from, data: { kind: "decline" } });
      logCall({ number: from, dir: "in", outcome: "blocked" });
      return;
    }
    call = { peer: from, dir: "in", offer: d.sdp, info, ringing: true };
    showCall("Incoming call");
    call.ringTimer = setTimeout(() => { if (call && call.ringing) { send({ type: "signal", to: from, data: { kind: "hangup" } }); endCall("missed"); } }, 40000);
    return;
  }
  if (!call || call.peer !== from) return;
  if (d.kind === "answer") { call.pc.setRemoteDescription({ type: "answer", sdp: d.sdp }); setCallState("Connecting…"); clearTimeout(call.ringTimer); }
  else if (d.kind === "decline") endCall("declined", true, "Call declined");
  else if (d.kind === "busy") endCall("busy", true, "Busy on another call");
  else if (d.kind === "unavailable") endCall("unavailable", true, "That number is not online");
  else if (d.kind === "hangup") endCall(call.ringing ? "missed" : "answered");
}

async function answer() {
  if (!call || !call.ringing) return;
  call.ringing = false; clearTimeout(call.ringTimer);
  $("btnAnswer").hidden = true;
  setCallState("Connecting…");
  const voice = await voiceStream();
  if (!call) { voice && voice.close(); return; }
  call.voice = voice;
  const pc = newPc(); call.pc = pc;
  await pc.setRemoteDescription({ type: "offer", sdp: call.offer });
  if (voice && voice.stream) voice.stream.getTracks().forEach((t) => pc.addTrack(t, voice.stream));
  await pc.setLocalDescription(await pc.createAnswer());
  await iceDone(pc);
  if (!call || call.pc !== pc) return;
  send({ type: "signal", to: call.peer, data: { kind: "answer", sdp: pc.localDescription.sdp } });
}

function hangUp(outcome) {
  if (!call) return;
  send({ type: "signal", to: call.peer, data: { kind: call.ringing && call.dir === "in" ? "decline" : "hangup" } });
  endCall(outcome || (call.ringing && call.dir === "in" ? "declined" : call.startedAt ? "answered" : "cancelled"));
}

function endCall(outcome, quiet, message) {
  if (!call) return;
  const c = call; call = null;
  clearTimeout(c.ringTimer); clearInterval(c.timer); clearTimeout(c.familyTimer);
  if (c.familyTimer && !(c.alerted || []).length) toast("The call ended before the alert was due, so your favourites were not alerted.");
  c.check && c.check.stop();
  c.speech && c.speech.stop();
  c.capture && c.capture.stop();
  c.pc && c.pc.close();
  c.voice && c.voice.close();
  $("remoteAudio").srcObject = null;
  const dur = c.startedAt ? (Date.now() - c.startedAt) / 1000 : 0;
  logCall({ number: c.peer, dir: c.dir, outcome, dur, voice: c.lastVoice || null, scam: c.scam || null, alerted: c.alerted || [] });
  $("call").hidden = true;
  if (message) toast(message);
  renderCalls();
}

function logCall(entry) {
  const list = store.get("calls", []);
  list.unshift({ at: Date.now(), dur: 0, ...entry });
  store.set("calls", list.slice(0, 300));
  renderCalls();
}

// ---- Call screen ----------------------------------------------------------------------------
function setCallState(s) { $("callState").textContent = s; }

function showCall(state) {
  const c = call.info;
  $("call").hidden = false;
  setCallState(state);
  $("callName").textContent = c.name || call.peer;
  const lab = callerLabel(c);
  $("callLabel").textContent = lab.text;
  $("callLabel").style.color = lab.cls === "warn" ? "var(--warn)" : "var(--muted)";
  $("callTimer").textContent = "";
  $("btnAnswer").hidden = call.dir !== "in";
  $("btnBlock").hidden = !!(c.name || c.verdict.seriesLabel);
  $("callAdd").hidden = !!c.name;
  $("btnMute").setAttribute("aria-pressed", "false");
  $("alertBox").hidden = true;
  const on = settings().voice;
  $("voiceCard").hidden = false;
  setVoice(on ? { state: "idle" } : { state: "off" });
  setScam(settings().speech ? { state: "idle" } : { state: "off" });
}

function setScam(u) {
  const badge = $("scamBadge"), text = $("scamText");
  badge.className = "badge info";
  if (u.state === "off") { badge.textContent = "Off"; text.textContent = "Turned off in Settings."; return; }
  if (u.state === "idle") { badge.textContent = "Ready"; text.textContent = "Listens for scam phrases in Hindi, Hinglish and English once the call connects."; return; }
  if (u.state === "loading") { badge.textContent = "Loading"; text.textContent = "Loading the Hindi and English speech models on this device…"; return; }
  if (u.state === "error") { badge.textContent = "Unavailable"; text.textContent = u.error; return; }
  if (u.state === "listening") {
    badge.textContent = "Listening";
    text.textContent = `No scam phrases heard (${(u.languages || []).join(" and ")}). Words are not stored or shown.`;
    return;
  }
  const high = u.level === "high";
  badge.textContent = high ? "Possible scam" : "Be careful"; badge.className = "badge " + (high ? "warn" : "unsure");
  text.textContent = u.categories.map((c) => CATEGORIES[c]).join(", ") + (u.reasons.length ? ". " + u.reasons.join(". ") + "." : "");
}

// The warning text plus notes about family alerts; notes survive when the warning is updated.
function renderAlert() {
  if (!call || !call.alertText) return;
  $("alertBox").hidden = false;
  $("alertBox").textContent = [call.alertText, ...(call.alertNotes || [])].join(" ");
}
function showAlert(msg) { if (!call) return; call.alertText = msg; renderAlert(); }
function addAlertNote(msg, replace) {
  if (!call) return;
  call.alertNotes = [...(call.alertNotes || []).filter((n) => !replace || !n.startsWith(replace)), msg];
  renderAlert();
}

function onScam(u) {
  if (!call) return;
  setScam(u);
  if (u.state !== "match") return;
  call.scam = { level: u.level, categories: u.categories, reasons: u.reasons };
  evaluateCall();
}

// What the call adds up to. An AI voice alone is not a scam: companies use automated calls for
// deliveries and bills, so it only gets a calm label on the voice card. Scam words get the warning,
// the family alert and (if turned on) auto-end; an AI voice plus any scam sign is the worst case.
function evaluateCall() {
  if (!call || !call.scam) return;
  const s = call.scam;
  const ai = !!(call.lastVoice && call.lastVoice.vote === "synthetic");
  if (!(s.level === "high" || ai)) return;
  const cats = s.categories.map((c) => CATEGORIES[c]).join(", ");
  const auth = s.categories.includes("AUTHORITY")
    ? " Real police and government agencies do not arrest people or ask for money over a phone call." : "";
  const delivery = (s.reasons || []).includes(DELIVERY_TIP) ? ` ${DELIVERY_TIP}.` : "";
  showAlert((ai ? `Warning: an AI voice is making scam claims (${cats}). This is how AI scam calls work.`
    : `Warning: this sounds like a scam call (${cats}).`) + auth + delivery +
    " Do not share OTPs or send money. Hang up and call back on a number you already know." +
    " If you already shared an OTP or sent money, call 1930 now.");
  scheduleFamily((ai ? "AI-generated voice, " : "") + cats);
  if (call && settings().autoEnd && !call.info.name && !call.autoEnding) {
    call.autoEnding = true;
    toast(ai ? "Call ended: AI voice making scam claims." : "Call ended: scam detected with high confidence.");
    hangUp(ai ? "ended: AI voice" : "ended: scam");
  }
}


// Family alerts (see FAMILY in logic.js): once per call, by default only if the person is still on
// the call FAMILY.delayMs after the warning, at most once per scam number per day and a few a day.
// Favourites to alert about this call: never yourself, and never the caller (in a two-tab test
// the caller is often your only favourite).
const familyFor = (c) => contacts().filter((x) => x.fav && ![me, normalise(c.peer)].includes(normalise(x.number)));

// "now", "10" or "20" seconds after the warning ("stay" is the old name for 20).
function familyDelayMs() {
  const w = settings().familyWhen;
  if (w === "now") return 0;
  if (w === "10") return 10000;
  return FAMILY.delayMs;
}

function scheduleFamily(what) {
  const c = call;
  if (!c || c.familyScheduled) return;
  c.familyScheduled = true;
  const NOTE = "Your favourites";
  if (!settings().familyAlert) { addAlertNote("Your favourites are not alerted: family alerts are off in Settings.", NOTE); return; }
  if (!familyFor(c).length) {
    const callerIsFav = contacts().some((x) => x.fav && normalise(x.number) === normalise(c.peer));
    addAlertNote(callerIsFav
      ? "Your favourites are not alerted: the caller is your only favourite. Star another contact to test family alerts."
      : "Your favourites are not alerted: you have no favourites. Star a contact in Contacts.", NOTE);
    return;
  }
  const allowed = familyAlertAllowed(store.get("familyLog", []), normalise(c.peer), Date.now());
  if (!allowed.ok) { addAlertNote(`Your favourites are not alerted: ${allowed.reason}.`, NOTE); return; }
  const delay = familyDelayMs();
  if (!delay) { alertFamily(c, what, false); return; }
  addAlertNote(`Your favourites will be alerted if you stay on the call for ${delay / 1000} more seconds.`, NOTE);
  c.familyTimer = setTimeout(() => { if (call === c) alertFamily(c, what, true); }, delay);
}

async function alertFamily(c, what, stayed) {
  const favs = familyFor(c);
  if (!favs.length) return;
  const log = store.get("familyLog", []);
  const allowed = familyAlertAllowed(log, normalise(c.peer), Date.now());
  if (!allowed.ok) { if (call === c) addAlertNote(`Your favourites are not alerted: ${allowed.reason}.`, "Your favourites"); return; }
  c.alerted ||= [];
  const who = settings().myName ? `${settings().myName} (${me})` : me;
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const text = familyAlertText({ who, caller: c.peer, callerName: c.info.name, what, time, stayed });
  for (const f of favs) {
    const n = normalise(f.number);
    if (c.alerted.includes(n)) continue;
    c.alerted.push(n);
    if (!(await sendMessage(n, text, "alert"))) c.alerted.splice(c.alerted.indexOf(n), 1);
  }
  const sent = c.alerted.length;
  if (sent) {
    store.set("familyLog", [...log.filter((e) => Date.now() - e.at < FAMILY.perCallerMs), { peer: normalise(c.peer), at: Date.now() }]);
    toast(`Alert sent to ${sent} favourite${sent > 1 ? "s" : ""}.`);
    renderFamilyStatus();
    if (call === c) addAlertNote(`Your favourites were alerted (${sent}).`, "Your favourites");
  }
}

const VOTES = {
  genuine: { badge: "Sounds human", cls: "ok", color: "var(--ok)" },
  inconclusive: { badge: "Not sure", cls: "unsure", color: "var(--unsure)" },
  synthetic: { badge: "AI voice", cls: "unsure", color: "var(--unsure)" },
};

function setVoice(u) {
  const badge = $("voiceBadge"), text = $("voiceText"), meta = $("voiceMeta"), meter = $("voiceMeter");
  badge.className = "badge info"; meter.style.width = "0"; meta.textContent = "";
  if (u.state === "off") { badge.textContent = "Off"; text.textContent = "Turned off in Settings."; return; }
  if (u.state === "idle") { badge.textContent = "Ready"; text.textContent = "Starts when the other person's audio arrives."; return; }
  if (u.state === "error") { badge.textContent = "Unavailable"; text.textContent = u.error; return; }
  if (u.state === "listening" || (u.state === "waiting" && !u.windows)) {
    badge.textContent = "Listening";
    text.textContent = u.state === "waiting" ? "Waiting for the other person to speak…" : "First result after about 4 seconds of speech.";
    return;
  }
  const v = VOTES[u.vote];
  badge.textContent = v.badge; badge.className = "badge " + v.cls;
  meter.style.width = `${Math.round(u.chanceReal * 100)}%`; meter.style.background = v.color;
  text.textContent = u.vote === "synthetic"
    ? (call && call.info.verdict.seriesLabel
      ? "Automated call from a registered business line (TRAI series). Companies use these for delivery, bill and booking updates."
      : "Probably an automated (AI) voice. Many companies use these for delivery and bill updates. Hang up if it asks for an OTP, PIN, payment, a link or an app install.")
    : u.vote === "genuine" ? "No sign of AI-generated speech so far." : "The model cannot tell yet; it keeps listening.";
  meta.textContent = `Chance human ${Math.round(u.chanceReal * 100)}% · ${u.windows} window${u.windows > 1 ? "s" : ""} after ${u.seconds.toFixed(1)} s · ${u.ms ? Math.round(u.ms) + " ms per window on this device" : ""}`;
}

function onVoice(u) {
  if (!call) return;
  setVoice(u);
  if (u.state !== "result") return;
  call.lastVoice = { vote: u.vote, chanceReal: u.chanceReal, windows: u.windows };
  call.synthStreak = u.vote === "synthetic" ? (call.synthStreak || 0) + 1 : 0;
  // An AI voice alone only changes the voice card (see evaluateCall).
  if (u.vote === "synthetic") evaluateCall();
}

// ---- Rendering --------------------------------------------------------------------------------
const OUTCOME_LABEL = { answered: "", missed: "Missed", declined: "Declined", blocked: "Blocked", cancelled: "Cancelled", "no answer": "No answer", busy: "Busy", unavailable: "Not online", failed: "Failed" };

// Save an unknown number as a contact from the call screen, a chat, the call log or the keypad.
function addContactPrompt(number, after) {
  const n = normalise(number);
  if (!/^\d{10}$/.test(n) || contactName(n)) return;
  const name = (prompt(`Save ${n} as:`) || "").trim();
  if (!name) return;
  store.set("contacts", [...contacts().filter((c) => normalise(c.number) !== n), { name, number: n, fav: false }]);
  toast(`${name} saved to contacts.`);
  renderContacts(); renderCalls(); renderThreads(); updateDialInfo();
  if (after) after(name);
}

function renderCalls() {
  const list = $("callList"); list.replaceChildren();
  const calls = store.get("calls", []);
  $("callEmpty").hidden = calls.length > 0;
  for (const c of calls) {
    const info = check(c.number);
    const li = el("li", "click");
    const g = el("div", "grow");
    g.append(el("div", "t", info.name || c.number));
    const kind = c.dir === "in" ? "Incoming" : "Outgoing";
    const out = OUTCOME_LABEL[c.outcome] ?? c.outcome;
    g.append(el("div", "s", [kind, out, c.dur ? fmtDur(c.dur) : "", fmtTime(c.at)].filter(Boolean).join(" · ")));
    li.append(g);
    if (c.voice && c.voice.vote) { const v = VOTES[c.voice.vote]; li.append(el("span", "badge " + v.cls, v.badge)); }
    if (c.scam) li.append(el("span", "badge " + (c.scam.level === "high" ? "warn" : "unsure"), c.scam.level === "high" ? "Scam phrases" : "Be careful"));
    const lab = callerLabel(info);
    if (lab.cls === "warn" || info.verdict.seriesLabel) li.append(el("span", "badge " + lab.cls, info.verdict.action === "block" ? "Blocked" : info.verdict.seriesLabel ? "TRAI series" : "Possible spam"));
    if (!info.name && /^\d{10}$/.test(normalise(c.number))) {
      const add = el("button", "ghost small", "Add contact");
      add.onclick = (e) => { e.stopPropagation(); addContactPrompt(c.number); };
      li.append(add);
    }
    li.onclick = () => { $("dialNumber").value = c.number; showTab("keypad"); updateDialInfo(); };
    list.append(li);
  }
}

function renderThreads() {
  const list = $("threadList"); list.replaceChildren();
  const t = threads();
  const rows = Object.entries(t).map(([n, msgs]) => ({ n, last: msgs[msgs.length - 1], msgs })).sort((a, b) => b.last.at - a.last.at);
  $("threadEmpty").hidden = rows.length > 0;
  for (const r of rows) {
    const li = el("li", "click");
    const g = el("div", "grow");
    const unread = r.msgs.filter((m) => m.unread).length;
    g.append(el("div", "t", (contactName(r.n) || r.n) + (unread ? ` (${unread})` : "")));
    g.append(el("div", "s", r.last.text));
    li.append(g);
    if (r.msgs.some((m) => m.kind === "alert" && m.dir === "in")) li.append(el("span", "badge warn", "Family alert"));
    else {
      const hits = r.msgs.map((m) => messageScam(r.n, m)).filter((x) => x && x.level === "high");
      if (hits.some((x) => !x.contact)) li.append(el("span", "badge warn", "Possible scam"));
      else if (hits.length) li.append(el("span", "badge unsure", "Unusual: check"));
    }
    li.onclick = () => openThreadFor(r.n);
    list.append(li);
  }
}

let openThread = null;
async function openThreadFor(n) {
  openThread = n;
  $("thread").hidden = false;
  $("threadTitle").textContent = contactName(n) || n;
  $("threadAdd").hidden = !!contactName(n);
  $("threadSafety").textContent = "";
  renderThread();
  const peer = await lookup(n);
  if (openThread === n && peer && peer.key) {
    $("threadSafety").textContent = `End-to-end encrypted · safety number ${await safetyNumber(peer.key)}`;
  } else if (openThread === n) {
    $("threadSafety").textContent = "End-to-end encrypted once the other number has opened the web phone";
  }
  $("msgInput").focus();
}

function renderThread() {
  const t = threads();
  const msgs = t[openThread] || [];
  let changed = false;
  for (const m of msgs) if (m.unread) { m.unread = false; changed = true; }
  if (changed) { store.set("threads", t); renderThreads(); }
  const list = $("msgList"); list.replaceChildren();
  for (const m of msgs) {
    const li = el("li", m.dir);
    if (m.keyChanged) li.append(el("span", "badge unsure", "Security key changed"), el("br"));
    if (m.kind === "alert") { li.classList.add("family"); li.append(el("span", "badge warn", m.dir === "in" ? "Family alert" : "Alert sent"), el("br")); }
    const scam = messageScam(openThread, m);
    if (scam && scam.contact) {
      const what = scam.categories.map((c) => CATEGORIES[c]).join(", ");
      li.append(el("span", "badge unsure", `Unusual for ${scam.contact}: ${what}`), el("br"));
      li.append(el("div", "note", `Call ${scam.contact} on their number to confirm before you share an OTP or send money. Their account may have been hacked.`));
    } else if (scam) {
      const prefix = scam.level === "high" ? "Possible scam: " : "Be careful: ";
      li.append(el("span", "badge warn", prefix + scam.categories.map((c) => CATEGORIES[c]).join(", ")), el("br"));
      if ((scam.reasons || []).includes(DELIVERY_TIP)) li.append(el("div", "note", DELIVERY_TIP + "."));
    }
    li.append(document.createTextNode(m.text));
    const meta = el("div", "meta", fmtTime(m.at));
    const del = el("button", "msgdel", "Delete");
    del.type = "button";
    del.setAttribute("aria-label", "Delete this message");
    del.onclick = () => deleteMessage(openThread, m.at, m.text);
    meta.append(del);
    li.append(meta);
    list.append(li);
  }
  list.scrollTop = list.scrollHeight;
}

// Deleting removes the message from this browser only. The other phone keeps its copy,
// as with SMS: the server never stored it.
function deleteMessage(n, at, text) {
  if (!confirm("Delete this message from this phone?")) return;
  const t = threads();
  const msgs = t[n] || [];
  const i = msgs.findIndex((m) => m.at === at && m.text === text);
  if (i < 0) return;
  msgs.splice(i, 1);
  if (msgs.length) t[n] = msgs; else delete t[n];
  store.set("threads", t);
  renderThread(); renderThreads();
}

function deleteThread(n) {
  if (!n || !confirm(`Delete the whole conversation with ${contactName(n) || n} from this phone?`)) return;
  const t = threads(); delete t[n]; store.set("threads", t);
  $("thread").hidden = true; openThread = null;
  renderThreads();
}

function renderContacts() {
  const list = $("contactList"); list.replaceChildren();
  const cs = contacts();
  $("contactEmpty").hidden = cs.length > 0;
  cs.forEach((c, i) => {
    const li = el("li");
    const g = el("div", "grow"); g.append(el("div", "t", (c.fav ? "★ " : "") + c.name), el("div", "s", c.number + (c.fav ? " · favourite, gets scam alerts" : "")));
    const star = el("button", "ghost star", c.fav ? "★" : "☆");
    star.setAttribute("aria-label", c.fav ? `Remove ${c.name} from favourites` : `Add ${c.name} to favourites`);
    star.setAttribute("aria-pressed", String(!!c.fav));
    star.onclick = () => { const a = contacts(); a[i] = { ...a[i], fav: !a[i].fav }; store.set("contacts", a); renderContacts(); };
    const call = el("button", "ghost", "Call"); call.onclick = () => startCall(c.number);
    const msg = el("button", "ghost", "Message"); msg.onclick = () => openThreadFor(normalise(c.number) || c.number);
    const del = el("button", "ghost", "Delete");
    del.onclick = () => { const a = contacts(); a.splice(i, 1); store.set("contacts", a); renderContacts(); renderCalls(); };
    li.append(star, g, call, msg, del);
    list.append(li);
  });
}

function renderFamilyStatus() {
  const now = Date.now();
  const recent = store.get("familyLog", []).filter((e) => now - e.at < FAMILY.perCallerMs);
  const p = $("familyStatus"); if (!p) return;
  p.textContent = `Alerts in the last 24 hours: ${recent.length} of ${FAMILY.dailyMax}` +
    (recent.length ? ` (about ${recent.map((e) => `${e.peer} at ${new Date(e.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`).join(", ")})` : "") + ".";
}

function renderSettings() {
  const s = settings();
  renderFamilyStatus();
  $("setAutoBlock").checked = s.autoBlock; $("setThreshold").value = s.threshold; $("thrOut").textContent = ` ${s.threshold}%`;
  $("setThreshold").disabled = !s.autoBlock; $("setBlockHidden").checked = s.blockHidden;
  $("setVoice").checked = s.voice; $("setSpeech").checked = s.speech; $("setShowHeard").checked = s.showHeard; $("setAutoEnd").checked = s.autoEnd;
  $("setAutoEnd").disabled = !s.voice && !s.speech; $("setScam").checked = s.scam;
  $("setFamily").checked = s.familyAlert; $("setFamilyWhen").value = s.familyWhen === "stay" ? "20" : s.familyWhen; $("setFamilyWhen").disabled = !s.familyAlert; if (document.activeElement !== $("setMyName")) $("setMyName").value = s.myName;
  const favs = contacts().filter((c) => c.fav);
  $("favSummary").textContent = favs.length ? `Favourites: ${favs.map((c) => c.name).join(", ")}` : "No favourites yet. Star a contact in Contacts.";
  const list = $("blockedList"); list.replaceChildren();
  const b = blocked();
  if (!Object.keys(b).length) list.append(el("li", "muted", "None"));
  for (const [n, v] of Object.entries(b)) {
    const li = el("li"); const g = el("div", "grow"); g.append(el("div", "t", n), el("div", "s", fmtTime(v.at)));
    const u = el("button", "ghost", "Unblock"); u.onclick = () => { unblock(n); renderSettings(); renderCalls(); };
    li.append(g, u); list.append(li);
  }
}

function updateDialInfo() {
  const n = $("dialNumber").value;
  $("dialInfo").textContent = n.length === 10 ? callerLabel(check(n)).text : n.length ? `${n.length} of 10 digits` : "";
  $("dialAdd").hidden = !(n.length === 10 && !contactName(n) && n !== me);
}

// The computer keyboard works on the keypad: digits, Backspace deletes, Enter calls,
// Escape clears. A digit typed on another tab opens the keypad. Never while a text box
// someone can see has the focus, or on the call and message screens.
// Indian numbers: 10 digits. Pasting +91 98765 43210 or 098765 43210 keeps the 10 digits.
const NUMBER_RE = /^\d{10}$/;
function tenDigits(raw) {
  let d = String(raw).replace(/\D/g, "");
  if (d.length > 10 && d.startsWith("91")) d = d.slice(2);
  else if (d.length > 10 && d.startsWith("0")) d = d.slice(1);
  return d.slice(0, 10);
}
function dialPress(k) {
  const i = $("dialNumber");
  flashKey(k);
  if (i.value.length >= 10) { toast("Numbers have 10 digits."); return; }
  i.value += k; updateDialInfo();
}
function dialDelete() { $("dialNumber").value = $("dialNumber").value.slice(0, -1); flashKey("del"); updateDialInfo(); }
function flashKey(k) {
  const b = k === "del" ? $("dialDel") : document.querySelector(`#keys button[data-key="${k}"]`);
  if (!b) return;
  b.classList.add("pressed"); setTimeout(() => b.classList.remove("pressed"), 120);
}
function keypadKeys(e) {
  if ($("main").hidden || !$("call").hidden || !$("thread").hidden) return;
  if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
  const t = e.target;
  if (t === $("dialNumber")) return;
  // A text box only counts if it can be seen: Safari keeps the focus in a box on a hidden tab.
  if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) && t.getClientRects().length) return;
  const k = e.key;
  if ($("tab-keypad").hidden) {
    // Typing a number on any other tab opens the keypad with it.
    if (!/^[0-9]$/.test(k)) return;
    showTab("keypad"); $("dialNumber").value = "";
  }
  if (/^[0-9]$/.test(k)) dialPress(k);
  else if (k === "Backspace" || k === "Delete") dialDelete();
  else if (k === "Enter") $("dialCall").click();
  else if (k === "Escape") { $("dialNumber").value = ""; updateDialInfo(); }
  else return;
  e.preventDefault();
}

// ---- Tabs and wiring -------------------------------------------------------------------------
const TITLES = { calls: "Calls", keypad: "Keypad", messages: "Messages", contacts: "Contacts", check: "Check a recording", settings: "Settings" };
function showTab(name) {
  for (const b of document.querySelectorAll(".tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const t of document.querySelectorAll(".tab")) t.hidden = t.id !== `tab-${name}`;
  $("tabTitle").textContent = TITLES[name];
  if (name === "settings") renderSettings();
  // On a computer, put the cursor in the number box so typing goes straight there.
  // Not on touch screens, where it would pop up the on-screen keyboard.
  if (name === "keypad" && matchMedia("(hover: hover) and (pointer: fine)").matches) $("dialNumber").focus();
}

function wire() {
  for (const b of document.querySelectorAll(".tabs button")) b.onclick = () => showTab(b.dataset.tab);
  const keys = $("keys");
  for (const k of ["1", "2", "3", "4", "5", "6", "7", "8", "9", "", "0", ""]) {
    if (!k) { keys.append(el("span")); continue; }
    const b = el("button", null, k); b.dataset.key = k; b.onclick = () => dialPress(k); keys.append(b);
  }
  $("dialNumber").oninput = () => {
    const i = $("dialNumber"); const v = tenDigits(i.value);
    if (v !== i.value) i.value = v;
    updateDialInfo();
  };
  $("dialNumber").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); $("dialCall").click(); } };
  $("dialDel").onclick = dialDelete;
  document.addEventListener("keydown", keypadKeys);
  $("dialCall").onclick = () => startCall($("dialNumber").value);
  $("dialMsg").onclick = () => {
    const n = normalise($("dialNumber").value);
    if (!NUMBER_RE.test(n)) toast("Enter a 10-digit number.");
    else if (n !== me) openThreadFor(n);
  };
  $("voiceSource").onchange = () => { if ($("voiceSource").value === "file") $("voiceFile").click(); };
  $("voiceFile").onchange = () => { const f = $("voiceFile").files[0]; $("voiceFileName").textContent = f ? `File: ${f.name}` : ""; };

  $("btnAnswer").onclick = answer;
  $("btnHang").onclick = () => hangUp();
  $("btnMute").onclick = () => {
    if (!call || !call.voice || !call.voice.stream) return;
    const on = $("btnMute").getAttribute("aria-pressed") !== "true";
    call.voice.stream.getAudioTracks().forEach((t) => (t.enabled = !on));
    $("btnMute").setAttribute("aria-pressed", String(on));
  };
  $("btnBlock").onclick = () => { if (call && blockNumber(call.peer, "Reported from call screen")) { hangUp(); toast("Number blocked and reported."); } };

  $("threadBack").onclick = () => { openThread = null; $("thread").hidden = true; renderThreads(); };
  $("threadCall").onclick = () => openThread && startCall(openThread);
  $("threadDelete").onclick = () => deleteThread(openThread);
  $("threadAdd").onclick = () => addContactPrompt(openThread, (name) => { $("threadTitle").textContent = name; $("threadAdd").hidden = true; renderThread(); });
  $("dialAdd").onclick = () => addContactPrompt($("dialNumber").value);
  $("callAdd").onclick = () => call && addContactPrompt(call.peer, (name) => { call.info.name = name; $("callName").textContent = name; $("callAdd").hidden = true; });
  $("msgForm").onsubmit = async (e) => {
    e.preventDefault();
    const text = $("msgInput").value.trim();
    if (!text || !openThread) return;
    if (await sendMessage(openThread, text)) { $("msgInput").value = ""; renderThread(); renderThreads(); }
  };

  $("contactForm").onsubmit = (e) => {
    e.preventDefault();
    const name = $("contactName").value.trim(), number = normalise($("contactNumber").value);
    if (!name) return;
    if (!NUMBER_RE.test(number)) { toast("Enter a 10-digit number."); return; }
    const prev = contacts().find((c) => normalise(c.number) === number);
    store.set("contacts", [...contacts().filter((c) => normalise(c.number) !== number), { name, number, fav: prev ? !!prev.fav : false }]);
    $("contactName").value = ""; $("contactNumber").value = "";
    renderContacts(); renderCalls();
  };

  const saveSetting = (k, v) => { store.set("settings", { ...settings(), [k]: v }); renderSettings(); };
  $("setAutoBlock").onchange = (e) => saveSetting("autoBlock", e.target.checked);
  $("setThreshold").oninput = (e) => saveSetting("threshold", Number(e.target.value));
  $("setBlockHidden").onchange = (e) => saveSetting("blockHidden", e.target.checked);
  $("setVoice").onchange = (e) => saveSetting("voice", e.target.checked);
  $("setAutoEnd").onchange = (e) => saveSetting("autoEnd", e.target.checked);
  $("setScam").onchange = (e) => saveSetting("scam", e.target.checked);
  $("setSpeech").onchange = (e) => saveSetting("speech", e.target.checked);
  $("setShowHeard").onchange = (e) => saveSetting("showHeard", e.target.checked);
  $("rulesVersion").textContent = `Scam rules version ${RULES_VERSION}`;
  $("setFamily").onchange = (e) => saveSetting("familyAlert", e.target.checked);
  $("familyReset").onclick = () => { if (confirm("Clear the family alert history? Use this to test again.")) { store.set("familyLog", []); renderFamilyStatus(); } };
  $("setFamilyWhen").onchange = (e) => saveSetting("familyWhen", e.target.value);
  $("setMyName").oninput = (e) => saveSetting("myName", e.target.value.trim().slice(0, 40));
  $("resetAll").onclick = () => {
    if (!confirm("Erase the call log, messages, contacts, block list and keys stored in this browser for this number?")) return;
    Object.keys(localStorage).filter((k) => k.startsWith(`tv:${me}:`)).forEach((k) => localStorage.removeItem(k));
    sessionStorage.removeItem("tv:me"); location.reload();
  };

  $("recFile").onchange = async () => {
    const f = $("recFile").files[0];
    if (!f) return;
    const prog = $("recProgress"), bar = prog.querySelector("span"), out = $("recResult");
    out.replaceChildren(el("p", "muted", "Analysing in this browser…"));
    prog.hidden = false; bar.style.width = "0";
    try {
      const r = await checkRecording(await f.arrayBuffer(), (p) => (bar.style.width = `${Math.round(p * 100)}%`));
      const v = VOTES[r.vote];
      out.replaceChildren(
        el("p", null, ""),
        Object.assign(el("span", "badge " + v.cls, v.badge)),
        el("p", null, r.vote === "synthetic" ? "This recording has patterns typical of AI-generated speech."
          : r.vote === "genuine" ? "No sign of AI-generated speech." : "The model cannot tell."),
        el("p", "muted small", `Chance human ${Math.round(r.chanceReal * 100)}% · ${r.seconds.toFixed(1)} s · ${r.windows.length} window${r.windows.length > 1 ? "s" : ""} · median score ${r.score.toFixed(4)} · log-likelihood ratio ${r.llr.toFixed(3)}`),
        el("p", "muted small", "Wideband calibration. Phone-quality recordings, noise suppression and newer voice generators reduce accuracy."),
      );
    } catch (e) {
      out.replaceChildren(el("p", "error", e.message));
    }
    prog.hidden = true;
  };

  loadMeta().then((m) => {
    $("modelInfo").textContent = `AI-voice model: aasist5, ${m.num_params.toLocaleString()} parameters, ${(m.parity.float32.bytes / 1e6).toFixed(1)} MB, runs in this browser (ONNX Runtime Web).`;
  }).catch((e) => ($("modelInfo").textContent = e.message));
}

// ---- Start ------------------------------------------------------------------------------------
function showOnboard(err) {
  $("main").hidden = true; $("onboard").hidden = false;
  $("onboardErr").textContent = err || "";
  $("myNumber").focus();
}

function start() {
  $("onboard").hidden = true; $("main").hidden = false;
  $("me").textContent = me;
  renderCalls(); renderThreads(); renderContacts();
  connect();
}

wire();
$("onboardGo").onclick = () => {
  const n = normalise($("myNumber").value);
  if (!NUMBER_RE.test(n)) { $("onboardErr").textContent = "Enter your 10-digit number."; return; }
  me = n; sessionStorage.setItem("tv:me", me); start();
};
$("myNumber").onkeydown = (e) => { if (e.key === "Enter") $("onboardGo").click(); };
if (me) start(); else showOnboard();

// Exposed for automated tests only.
window.__tv = { get call() { return call; }, settings, store: () => store };
