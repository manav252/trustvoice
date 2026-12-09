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
// Fixed phrase lists in English, Hinglish (typed) and Devanagari (what the Hindi speech recogniser
// outputs). Written for this project, not taken from a labelled dataset; measure before relying
// on them. Nothing is stored or sent.
// "strong" phrases are complete scam claims and are high risk on their own; "weak" ones only
// count as high risk together with a second category.
export const CATEGORIES = {
  LOTTERY_PRIZE: "Lottery or prize",
  INVESTMENT: "Investment or quick money",
  AUTHORITY: "Police, court or government impersonation",
  BANK_ACCOUNT: "Bank account, KYC or OTP",
  URGENT_MONEY: "Urgent money request",
  GOLD_TREASURE: "Gold or treasure find",
  REMOTE_ACCESS: "Remote-access app",
  SERVICE_CUT: "Electricity or mobile service cut-off",
};

export const PHRASES = {
  LOTTERY_PRIZE: {
    strong: ["you have won", "claim your prize", "lucky draw winner", "lottery jeet", "lottery lagi", "lottery laga",
      "inaam jeeta", "jeeta hai inaam", "लॉटरी जीत", "लॉटरी लगी", "लॉटरी लगा", "लाटरी जीत", "लाटरी लगी", "इनाम जीता",
      "इनाम जीते", "लकी ड्रा में", "केबीसी लॉटरी"],
    weak: ["lottery", "lucky draw", "jackpot", "prize money", "kbc", "inaam", "लॉटरी", "लाटरी", "इनाम", "लकी ड्रा", "केबीसी", "करोड़पति"],
  },
  INVESTMENT: {
    strong: ["double your money", "guaranteed returns", "guaranteed profit", "paisa double", "paise double",
      "पैसा डबल", "पैसे डबल", "डबल हो जाएगा", "गारंटी से मुनाफा"],
    weak: ["high returns", "stock tips", "trading group", "crypto", "task based job", "work from home earn",
      "निवेश", "मुनाफा", "गारंटी", "ट्रेडिंग", "क्रिप्टो"],
  },
  AUTHORITY: {
    strong: ["digital arrest", "arrest warrant", "cyber police", "cyber cell", "cbi officer", "crime branch",
      "drugs in your parcel", "your sim will be blocked", "डिजिटल अरेस्ट", "साइबर पुलिस", "साइबर सेल", "सीबीआई ऑफिसर",
      "सीबीआई से", "क्राइम ब्रांच", "गिरफ्तारी का वारंट", "अरेस्ट वारंट", "पार्सल में ड्रग्स", "money laundering",
      "seized by customs", "case registered against you", "मनी लॉन्ड्रिंग"],
    weak: ["cbi", "narcotics", "customs", "court notice", "police case", "income tax notice", "trai", "fedex parcel",
      "police", "arrest", "warrant", "court", "seized", "aadhaar", "income tax",
      "पुलिस", "सीबीआई", "गिरफ्तार", "गिरफ्तारी", "वारंट", "नारकोटिक्स", "कस्टम", "कोर्ट", "इनकम टैक्स"],
  },
  BANK_ACCOUNT: {
    strong: ["account hack", "account hacked", "account will be blocked", "account blocked", "share the otp", "share otp",
      "otp batao", "otp bataiye", "otp bata do", "update your kyc", "khata band", "account band ho jayega",
      "अकाउंट हैक", "खाता हैक", "खाता बंद हो जाएगा", "अकाउंट बंद हो जाएगा", "अकाउंट ब्लॉक", "ओटीपी बताइए", "ओटीपी बताओ",
      "ओटीपी बता दो", "ओटीपी बताएं", "केवाईसी अपडेट"],
    weak: ["otp", "kyc", "card blocked", "pan update", "verification code", "share the code", "bank account",
      "ओटीपी", "केवाईसी", "खाता बंद", "बैंक अकाउंट", "बैंक खाता", "एटीएम कार्ड", "पैन कार्ड"],
  },
  URGENT_MONEY: {
    strong: [],
    weak: ["send money", "transfer money", "transfer the money", "urgent", "immediately", "right now", "upi", "gpay",
      "phonepe", "paise bhejo", "paisa bhejo", "jaldi bhejo", "turant", "abhi bhejo", "पैसे भेजो", "पैसे भेजिए",
      "पैसा भेजो", "जल्दी पैसे", "तुरंत", "ट्रांसफर", "यूपीआई", "फोनपे", "गूगल पे"],
  },
  GOLD_TREASURE: {
    strong: ["found gold", "gold coins", "gold in my farm", "buried gold", "sona mila", "khudai mein sona",
      "सोना मिला", "खुदाई में सोना", "सोने के सिक्के", "सस्ते में सोना"],
    weak: ["treasure", "khajana", "खजाना", "सोना"],
  },
  REMOTE_ACCESS: {
    strong: ["anydesk", "any desk", "teamviewer", "team viewer", "quicksupport", "quick support", "एनीडेस्क", "एनी डेस्क",
      "टीमव्यूअर"],
    weak: ["screen share", "install this app", "download this app", "स्क्रीन शेयर", "ऐप डाउनलोड"],
  },
  SERVICE_CUT: {
    strong: ["will be disconnected", "will be cut tonight", "connection will be cut", "bijli kat jayegi", "bijli kat jaegi",
      "connection kat jayega", "number band ho jayega", "बिजली कट जाएगी", "कनेक्शन कट जाएगा", "बिजली का कनेक्शन कट",
      "नंबर बंद हो जाएगा", "नंबर बंद कर दिया जाएगा"],
    weak: ["electricity bill", "bijli bill", "बिजली बिल", "बिजली का बिल", "disconnected"],
  },
};

const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// Start of a phrase must be a word start in any script; Latin phrases must also end at a word end
// ("otp" not in "hotpot"), while Devanagari phrases may take a suffix (पुलिस -> पुलिसवाले).
const COMPILED = Object.entries(PHRASES).flatMap(([cat, { strong, weak }]) =>
  [...strong.map((p) => [p, true]), ...weak.map((p) => [p, false])].map(([p, isStrong]) => {
    const body = p.split(" ").map(esc).join("\\s+");
    const latin = /[a-z]/.test(p);
    const re = new RegExp(`(?<![\\p{L}\\p{M}\\p{N}])${body}${latin ? "(?![\\p{L}\\p{M}\\p{N}])" : ""}`, "u");
    return { cat, phrase: p, strong: isStrong, re };
  }));

export function normaliseText(t) {
  // Lower-case, drop punctuation, fold common Devanagari spelling variants the recogniser
  // produces (chandrabindu/anusvara: हूँ/हूं, पाँच/पांच), and join letters the English recogniser
  // spells out ("o t p" -> "otp", "k y c" -> "kyc").
  return t.toLowerCase().replace(/ँ/g, "ं").replace(/[^\p{L}\p{M}\p{N}]+/gu, " ").trim()
    .replace(/(?<![\p{L}\p{M}\p{N}])[a-z](?: [a-z])+(?![\p{L}\p{M}\p{N}])/gu, (m) => m.replace(/ /g, ""));
}

// Word combinations for claims said in many ways ("aapka account band / freeze / suspend ho gaya
// hai", "aapke khate se paise kat gaye", "your account has been blocked"). A word from `a` within
// `gap` words of a word from `b`, in either order, is a weak sign; with a "you/your" word just
// before or between them, it is a strong claim. Words match whole tokens of the normalised text.
export const YOU_WORDS = ["aap", "aapka", "aapki", "aapke", "apka", "apke", "apki", "tumhara", "tumhare", "your", "you",
  "आप", "आपका", "आपकी", "आपके", "तुम्हारा", "तुम्हारे", "तेरा"];
export const COMBOS = [
  { category: "BANK_ACCOUNT", gap: 4,
    a: ["account", "accounts", "khata", "khate", "khaata", "khaate", "card", "atm", "kyc", "upi", "netbanking", "passbook",
      "अकाउंट", "एकाउंट", "खाता", "खाते", "कार्ड", "एटीएम", "केवाईसी", "यूपीआई", "पासबुक"],
    b: ["hack", "hacked", "block", "blocked", "band", "bandh", "freeze", "frozen", "suspend", "suspended", "compromise",
      "compromised", "fraud", "expire", "expired", "deactivate", "deactivated", "kat", "kate", "debit", "debited", "close",
      "closed", "seal", "हैक", "ब्लॉक", "बंद", "फ्रीज", "फ्रीज़", "सस्पेंड", "फ्रॉड", "एक्सपायर", "डीएक्टिवेट", "कट", "कटे", "कटेंगे",
      "डेबिट", "सील"] },
  { category: "SERVICE_CUT", gap: 4,
    a: ["number", "mobile", "connection", "electricity", "bijli", "meter", "नंबर", "मोबाइल", "कनेक्शन", "बिजली", "मीटर"],
    b: ["disconnect", "disconnected", "cut", "kat", "katega", "kategi", "कट", "कटेगा", "कटेगी"] },
  { category: "AUTHORITY", gap: 4,
    a: ["sim", "सिम"],
    b: ["band", "bandh", "block", "blocked", "deactivate", "deactivated", "suspend", "suspended", "बंद", "ब्लॉक", "डीएक्टिवेट", "सस्पेंड"] },
];

function comboMatches(tokens) {
  const out = [];
  for (const c of COMBOS) {
    const ai = [], bi = [];
    tokens.forEach((w, i) => { if (c.a.includes(w)) ai.push(i); if (c.b.includes(w)) bi.push(i); });
    let best = null;
    for (const i of ai) for (const j of bi) {
      if (Math.abs(i - j) > c.gap) continue;
      const start = Math.min(i, j), end = Math.max(i, j);
      const strong = tokens.slice(Math.max(0, start - 3), end).some((w) => YOU_WORDS.includes(w));
      if (!best || (strong && !best.strong)) best = { category: c.category, phrase: `${tokens[i]} … ${tokens[j]}`, strong };
    }
    if (best) out.push(best);
  }
  return out;
}

// context (calls): {isCall, callerIsContact, callerSeries}. A police or government claim from an
// ordinary number that is not a saved contact is high risk: real agencies do not arrest people or
// demand money over a phone call.
export function matchScam(text, context = {}) {
  if (!text || !text.trim()) return { level: "none", matches: [], categories: [], reasons: [] };
  const t = normaliseText(text);
  const matches = COMPILED.filter((c) => c.re.test(t)).map((c) => ({ category: c.cat, phrase: c.phrase, strong: c.strong }));
  matches.push(...comboMatches(t.split(" ")));
  const categories = [...new Set(matches.map((m) => m.category))];
  const reasons = [];
  let level = categories.length === 0 ? "none" : "low";
  if (matches.some((m) => m.strong)) { level = "high"; reasons.push("Typical scam claim"); }
  if (categories.length >= 2) { level = "high"; reasons.push("Several scam signs together"); }
  if (context.isCall && categories.includes("AUTHORITY") && !context.callerIsContact && !context.callerSeries) {
    level = "high";
    reasons.push("Claims to be police or government from an unknown number");
  }
  return { level, matches, categories, reasons };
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
