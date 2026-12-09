// Spam and scam logic shared by the web phone. Same rules as the Android app
// (android/app/src/main/java/com/trustvoice/app/spam/ and scam/); keep the two in step.

// --- Number rules (TRAI series) ---------------------------------------------------------------
// TRAI reserves the 1600 series for service and transactional calls from banks, insurers and
// government, and the 140 series for promotional calls. TRAI has said apps must not tag, filter or
// block 1600-series calls; promotional calls are controlled through the DND registry. So neither
// series is ever blocked or labelled as spam here.

export function normalise(raw) {
  if (raw == null) return "";
  const d = String(raw).replace(/\D/g, "");
  if (d.length === 12 && d.startsWith("91")) return d.slice(2);
  if (d.length === 11 && d.startsWith("0")) return d.slice(1);
  return d;
}

export function series(raw) {
  const n = normalise(raw);
  if (n.length !== 10) return null;
  if (n.startsWith("160")) return "Registered service number (TRAI 1600 series)";
  if (n.startsWith("140")) return "Promotional number (TRAI 140 series)";
  return null;
}

// --- Spam decision ------------------------------------------------------------------------------
// Local signals only: the user's block list and reports, contacts and withheld numbers. Weights are
// product defaults, not measured values.
export const HIDDEN_SCORE = 0.6, FIRST_REPORT_SCORE = 0.6, EXTRA_REPORT_SCORE = 0.15;

export function decide({ number, isContact, isBlocked, userReports, communityScore = null },
                       { autoBlock = false, blockHidden = false, blockThreshold = 0.9, warnThreshold = 0.5 } = {}) {
  const s = series(number);
  if (s) return { action: "allow", score: 0, reasons: [], seriesLabel: s };
  if (isContact && !isBlocked) return { action: "allow", score: 0, reasons: ["Saved contact"], seriesLabel: null };
  const reasons = [];
  let score = 0;
  const hidden = normalise(number) === "";
  if (isBlocked) { score = 1; reasons.push("On your block list"); }
  if (userReports > 0) {
    score = Math.max(score, Math.min(1, FIRST_REPORT_SCORE + EXTRA_REPORT_SCORE * (userReports - 1)));
    reasons.push(userReports === 1 ? "You reported this number" : `You reported this number ${userReports} times`);
  }
  if (hidden) { score = Math.max(score, HIDDEN_SCORE); reasons.push("Number withheld"); }
  if (communityScore != null) {
    score = Math.max(score, Math.min(1, Math.max(0, communityScore)));
    if (communityScore >= warnThreshold) reasons.push("Reported by other users");
  }
  score = Math.round(score * 1e4) / 1e4;  // 0.6 + 2 * 0.15 must equal 0.9, as in the Kotlin version
  let action = "allow";
  if (isBlocked) action = "block";
  else if (hidden && blockHidden) action = "block";
  else if (autoBlock && score >= blockThreshold) action = "block";
  else if (score >= warnThreshold) action = "warn";
  return { action, score, reasons, seriesLabel: null };
}

// --- Scam phrases ---------------------------------------------------------------------------------
// Fixed phrase lists in English, Hinglish and Hindi. Written for this project, not taken from a
// labelled dataset; measure before relying on them. Nothing is stored or sent.
export const CATEGORIES = {
  LOTTERY_PRIZE: "Lottery or prize",
  INVESTMENT: "Investment or quick money",
  AUTHORITY: "Police, court or government impersonation",
  KYC_OTP: "Bank KYC, OTP or blocked account",
  URGENT_MONEY: "Urgent money request",
  GOLD_TREASURE: "Gold or treasure find",
  REMOTE_ACCESS: "Remote-access app",
};

export const PHRASES = {
  LOTTERY_PRIZE: ["lottery", "you have won", "you won", "lucky draw", "lucky winner", "jackpot", "prize money",
    "claim your prize", "kbc", "inaam", "lottery lagi", "लॉटरी", "इनाम", "लकी ड्रा"],
  INVESTMENT: ["guaranteed returns", "guaranteed profit", "double your money", "high returns", "stock tips",
    "trading group", "crypto", "task based job", "work from home earn", "paisa double", "paise double",
    "निवेश", "मुनाफा", "पैसा डबल"],
  AUTHORITY: ["digital arrest", "arrest warrant", "cbi", "narcotics", "customs", "court notice", "police case",
    "income tax notice", "your sim will be blocked", "trai", "fedex parcel", "drugs in your parcel",
    "गिरफ्तार", "पुलिस", "डिजिटल अरेस्ट"],
  KYC_OTP: ["otp", "kyc", "account blocked", "account will be blocked", "card blocked", "pan update",
    "verification code", "share the code", "update your kyc", "ओटीपी", "केवाईसी", "खाता बंद"],
  URGENT_MONEY: ["send money", "transfer money", "transfer the money", "urgent", "immediately", "right now",
    "upi", "gpay", "phonepe", "paise bhejo", "paisa bhejo", "jaldi bhejo", "turant", "abhi bhejo",
    "पैसे भेजो", "तुरंत", "जल्दी"],
  GOLD_TREASURE: ["found gold", "gold coins", "gold in my farm", "treasure", "buried gold", "sona mila", "khajana",
    "सोना मिला", "खजाना", "सोने के सिक्के"],
  REMOTE_ACCESS: ["anydesk", "teamviewer", "quicksupport", "screen share", "install this app", "download this app"],
};

const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const COMPILED = Object.entries(PHRASES).flatMap(([cat, list]) => list.map((p) => {
  const body = p.split(" ").map(esc).join("\\s+");
  const latin = /[a-z]/.test(p);
  return { cat, phrase: p, re: new RegExp(latin ? `(?<![a-z0-9])${body}(?![a-z0-9])` : body, "u") };
}));

export function normaliseText(t) {
  return t.toLowerCase().replace(/[^\p{L}\p{M}\p{N}]+/gu, " ").trim();
}

export function matchScam(text) {
  if (!text || !text.trim()) return { level: "none", matches: [], categories: [] };
  const t = normaliseText(text);
  const matches = COMPILED.filter((c) => c.re.test(t)).map((c) => ({ category: c.cat, phrase: c.phrase }));
  const categories = [...new Set(matches.map((m) => m.category))];
  const level = categories.length === 0 ? "none" : categories.length >= 2 ? "high" : "low";
  return { level, matches, categories };
}

// --- AI-voice calibration -------------------------------------------------------------------------
// Same maths as research/inference/analyze.py: llr = a * score + b; genuine at or above
// genuine_above_llr, synthetic below synthetic_below_llr, inconclusive between.
export function voiceVote(cal, score) {
  const llr = cal.a * score + cal.b;
  const vote = llr >= cal.genuine_above_llr ? "genuine" : llr < cal.synthetic_below_llr ? "synthetic" : "inconclusive";
  return { llr, vote, chanceReal: 1 / (1 + Math.exp(-llr)) };
}

// Window bounds for a whole recording (research/inference/analyze.py: analysis_windows).
export function analysisWindows(n, win, hop) {
  if (n <= win) return [[0, n]];
  const b = [];
  for (let s = 0; s + win <= n; s += hop) b.push([s, s + win]);
  if (b[b.length - 1][1] < n) b.push([n - win, n]);
  return b;
}

// Official AASIST evaluation padding: first `len` samples, or tiled if shorter.
export function padWindow(x, len) {
  if (x.length >= len) return x.subarray(0, len);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = x[i % x.length];
  return out;
}

export const median = (a) => {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
