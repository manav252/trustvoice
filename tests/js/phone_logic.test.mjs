// Same cases as the Android unit tests (android/app/src/test/...), run with: node --test tests/js/*.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { normalise, series, decide, matchScam, contactMoneyAsk, voiceVote, analysisWindows, padWindow, median }
  from "../../backend/app/static/phone/logic.js";

test("normalises Indian formats", () => {
  assert.equal(normalise("+91 98765 43210"), "9876543210");
  assert.equal(normalise("09876543210"), "9876543210");
  assert.equal(normalise(null), "");
});

test("TRAI series", () => {
  assert.match(series("1600123456"), /1600/);
  assert.match(series("+91 1601 234 567"), /1600/);
  assert.match(series("1401234567"), /140/);
  assert.equal(series("9876543210"), null);
});

const stranger = { number: "9876543210", isContact: false, isBlocked: false, userReports: 0 };
test("spam decisions", () => {
  assert.equal(decide(stranger).action, "allow");
  assert.equal(decide({ ...stranger, isBlocked: true }).action, "block");
  assert.equal(decide({ ...stranger, userReports: 3 }).action, "warn");
  assert.equal(decide({ ...stranger, userReports: 3 }, { autoBlock: true, blockThreshold: 0.9 }).action, "block");
  assert.equal(decide({ ...stranger, number: null }).action, "warn");
  assert.equal(decide({ ...stranger, number: null }, { blockHidden: true }).action, "block");
  assert.equal(decide({ ...stranger, isContact: true, userReports: 5 }, { autoBlock: true }).action, "allow");
  const bank = decide({ number: "1600123456", isContact: false, isBlocked: true, userReports: 9, communityScore: 1 },
    { autoBlock: true, blockThreshold: 0.5 });
  assert.equal(bank.action, "allow");
  assert.equal(bank.reasons.length, 0);
});

test("scam phrases", () => {
  assert.equal(matchScam("See you at 6 near the station, bring the charger").level, "none");
  const kyc = matchScam("Dear customer your account will be blocked today. Update your KYC immediately and share the OTP.");
  assert.equal(kyc.level, "high");
  assert.ok(kyc.categories.includes("BANK_ACCOUNT") && kyc.categories.includes("URGENT_MONEY"));
  assert.ok(matchScam("Beta jaldi bhejo 10000, paise bhejo abhi").categories.includes("URGENT_MONEY"));
  assert.ok(matchScam("खेत में खुदाई में सोना मिला है").categories.includes("GOLD_TREASURE"));
  assert.ok(matchScam("आपके खिलाफ डिजिटल अरेस्ट वारंट है").categories.includes("AUTHORITY"));
  assert.equal(matchScam("The hotpot place and cupid cafe").level, "none");
});

test("voice calibration matches research/inference/analyze.py", () => {
  const cal = { a: 0.5298569885006649, b: -3.7852444761597455, genuine_above_llr: 2.7301, synthetic_below_llr: -0.6218 };
  assert.equal(voiceVote(cal, 13).vote, "genuine");      // llr 3.10
  assert.equal(voiceVote(cal, 6).vote, "inconclusive");   // llr -0.61
  assert.equal(voiceVote(cal, 5).vote, "synthetic");      // llr -1.14
  assert.ok(Math.abs(voiceVote(cal, 0).chanceReal - 1 / (1 + Math.exp(3.7852444761597455))) < 1e-12);
});

test("windows and padding match the research analyser", () => {
  assert.deepEqual(analysisWindows(1000, 64600, 32000), [[0, 1000]]);
  assert.deepEqual(analysisWindows(100000, 64600, 32000), [[0, 64600], [32000, 96600], [35400, 100000]]);
  assert.deepEqual(analysisWindows(130000, 64600, 32000), [[0, 64600], [32000, 96600], [64000, 128600], [65400, 130000]]);
  assert.deepEqual([...padWindow(Float32Array.from([1, 2, 3]), 7)], [1, 2, 3, 1, 2, 3, 1]);
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 2, 3]), 2.5);
});

test("spoken scam claims (Hinglish typed and Devanagari as the recogniser writes them)", () => {
  const call = { isCall: true, callerIsContact: false, callerSeries: null };
  for (const t of ["aap lottery jeet gaye ho", "aapka bank account hack ho gaya hai", "main cyber police se baat kar raha hoon",
    "आप लॉटरी जीत गए हो", "आपका बैंक अकाउंट हैक हो गया है", "मैं साइबर पुलिस से बात कर रहा हूं",
    "आपके नाम पर गिरफ्तारी का वारंट है", "खेत में खुदाई में सोना मिला है", "पैसा डबल हो जाएगा गारंटी है"]) {
    assert.equal(matchScam(t, call).level, "high", t);
  }
  for (const t of ["कल शाम को मिलते हैं खाना खा लिया क्या", "मैं ऑफिस से बात कर रहा हूँ मीटिंग पाँच बजे है",
    "बेटा घर कब आओगे मम्मी याद कर रही है", "आज बारिश बहुत हो रही है छाता लेकर जाना"]) {
    assert.equal(matchScam(t, call).level, "none", t);
  }
});

test("police claim: high from an unknown number, not from a saved contact", () => {
  assert.equal(matchScam("पुलिस स्टेशन से बोल रहा हूं", { isCall: true, callerIsContact: false }).level, "high");
  assert.equal(matchScam("पुलिस स्टेशन से बोल रहा हूं", { isCall: true, callerIsContact: true }).level, "low");
  assert.equal(matchScam("जल्दी पैसे भेजो", { isCall: true }).level, "low");
});

test("Android phrase list is generated from logic.js and up to date", async () => {
  const { readFileSync } = await import("node:fs");
  const { kotlinSource, KOTLIN_PATH } = await import("../../scripts/export_scam_phrases.mjs");
  assert.equal(readFileSync(KOTLIN_PATH, "utf8"), kotlinSource(), "run node scripts/export_scam_phrases.mjs");
});

test("shared scam sentences (tests/scam_sentences.tsv), also run by the Android tests", async () => {
  const { readFileSync } = await import("node:fs");
  const rows = readFileSync(new URL("../scam_sentences.tsv", import.meta.url), "utf8").split("\n")
    .filter((l) => l && !l.startsWith("#")).map((l) => l.split("\t"));
  assert.ok(rows.length >= 50);
  const call = { isCall: true, callerIsContact: false, callerSeries: null };
  for (const [level, text] of rows) assert.equal(matchScam(text, call).level, level, text);
});

test("family alerts stay rare: one per scam number per day, at most 3 a day", async () => {
  const { familyAlertAllowed, familyAlertText, FAMILY } = await import("../../backend/app/static/phone/logic.js");
  const now = Date.UTC(2026, 11, 9, 10), h = 3600_000;
  assert.equal(familyAlertAllowed([], "9876500001", now).ok, true);
  assert.equal(familyAlertAllowed([{ peer: "9876500001", at: now - 2 * h }], "9876500001", now).ok, false);
  assert.equal(familyAlertAllowed([{ peer: "9876500001", at: now - 25 * h }], "9876500001", now).ok, true);
  const three = [1, 2, 3].map((i) => ({ peer: `900000000${i}`, at: now - i * h }));
  assert.equal(familyAlertAllowed(three, "9876500001", now).ok, false);
  assert.equal(FAMILY.dailyMax, 3);
  const t = familyAlertText({ who: "Manav (9000000002)", caller: "9876500001", what: "Lottery or prize", time: "10:00", stayed: true });
  assert.match(t, /Caller: 9876500001/);
  assert.match(t, /warned and stayed on the call/);
  assert.match(t, /1930/);
});

test("contact asking for money: flagged only when urgent or to a new number", () => {
  for (const t of ["mujhe 5000 rupaye bhej do abhi", "paise bhej do jaldi", "please send 5000 urgently",
    "is number pe 2000 transfer kar do", "mera phone kho gaya, is number pe paise bhejo",
    "hospital mein hoon 10000 bhejo", "जल्दी 5000 रुपये भेज दो"]) assert.ok(contactMoneyAsk(t), t);
  for (const t of ["beta paise bhej dena kal", "pizza ke paise bhej de", "abhi paise bhej deta hoon",
    "maine 5000 bhej diye", "kal 500 de dena", "hi beta", "abhi aa raha hoon"]) assert.ok(!contactMoneyAsk(t), t);
});

test("OTP request about a delivery: still a scam warning, plus the delivery tip", () => {
  const r = matchScam("aapka parcel aaya hai, otp share kijiye");
  assert.equal(r.level, "high");
  assert.ok(r.reasons.some((x) => /delivery OTP to the agent at your door/.test(x)));
  assert.ok(!matchScam("otp bataiye").reasons.some((x) => /delivery/.test(x)));
});
