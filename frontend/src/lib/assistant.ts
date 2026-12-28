export type Assistant =
  "symptoms" | "meals" | "weekly" | "booking" | "manage" | "help";

// Check before switching tools, including when the symptom API is offline.
// Mirrors backend/agents/intake.py and backend/tools/red_flag_checker.py.
const warnings = [
  /chest (pain|pressure|tightness)|breathless(ness)?|short(ness)? of breath/,
  /(trouble|difficulty|problems?) breathing|hard to breathe|can( not|not|t) (breathe|catch my breath)/,
  /weakness of one body side|passed out|blu(e|ish) lips|slurred speech|facial drooping|stroke/,
  /kill myself|hurt myself|self harm|suicid(e|al)|overdose|coughing up blood/,
  /loss of consciousness|unconscious|severe bleeding|throat swelling|anaphylaxis/,
];
function normalize(text: string) {
  return text
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}
export function urgent(text: string) {
  const normalized = normalize(text);
  return warnings.some((rule) => rule.test(normalized));
}

export function needsDietReview(text: string) {
  return /\b(allerg\w*|intoleran\w*|anaphyla\w*|pregnan\w*|breastfeeding|kidney|dialysis|renal|ckd|heart failure|fluid (limit|restriction)\w*|insulin|medication\w*|eating disorder\w*|diabet\w*|hypertension|metformin|amlodipine)\b/.test(
    normalize(text),
  );
}

export function routeMessage(
  text: string,
  current: Assistant,
  pending = false,
): Assistant | "urgent" {
  if (urgent(text)) return "urgent";
  const q = normalize(text);
  if (/^(hi+|hey|hello|help|what can you do)$/.test(q)) return "help";
  if (pending && /^(yes|no|mild|high|skip)$/.test(q) && current === "symptoms")
    return "symptoms";
  if (
    /\b(cancel|reschedule|my appointments|my visits|share|send report)\b/.test(
      q,
    )
  )
    return "manage";
  if (
    /\b(appointments?|book|booking|slots?|find a specialist|see a specialist|schedule|doctors?|clinicians?|consultation|availability)\b/.test(
      q,
    )
  )
    return "booking";
  if (
    needsDietReview(q) &&
    (current === "weekly" ||
      current === "meals" ||
      /\b(diet|food|meals?|eat|lunch|breakfast|dinner)\b/.test(q))
  )
    return "weekly";
  if (
    (/\b(7 days?|seven days?|weekly|week|personal|portions?|quantity|quantities)\b/.test(
      q,
    ) &&
      /\b(meals?|diet|food|eat|menu|chart|plan|lunch|breakfast|dinner)\b/.test(
        q,
      )) ||
    /\b(portion sizes?|how much (food|to eat|should i eat)|diet chart|food chart|personal diet|diet plan)\b/.test(
      q,
    )
  )
    return "weekly";
  if (
    /\b(meals?|diet|food|eat|breakfast|lunch|dinner|snacks?|groceries|shopping list|plan my day|swap|recipes?)\b/.test(
      q,
    )
  )
    return current === "weekly" ? "weekly" : "meals";
  if (
    /\b(symptoms?|fever|cough|pain|headache|rash|sick|hurts?|nausea|vomiting|dizzy|sore|chills|itching)\b/.test(
      q,
    )
  )
    return "symptoms";
  if (/^(yes|no|confirm|ok|okay)$/.test(q))
    return current === "booking" ? "booking" : "help";
  return current === "meals" || current === "weekly" ? current : "symptoms";
}

// Only look up servings in a reviewed chart. Never infer a new portion from free text.
export function mealReply(question: string, rows?: string[][]) {
  if (!rows)
    return "Check your details below for a seven-day menu with example portions.";
  const q = normalize(question);
  const request = q.match(
    /^(?:(?:what should i eat|what can i eat|how much should i eat|show me|what is|whats) (?:for )?)?(?:day ([1-7]) )?(breakfast|lunch|dinner|mid morning snack|evening snack|early morning)(?: (?:on |for )?day ([1-7]))?$/,
  );
  if (!request || (request[1] && request[3]))
    return "For an example serving, ask “Day 3 lunch”. If your health needs have changed, edit your details before using this chart.";
  const day = request[1] || request[3];
  if (!day) return "Which day? Try “Day 2 " + request[2] + "”.";
  const index = [
    "",
    "early morning",
    "breakfast",
    "mid morning snack",
    "lunch",
    "evening snack",
    "dinner",
  ].indexOf(request[2]);
  return (
    "Day " +
    day +
    " " +
    request[2] +
    " · Example serving — " +
    rows[Number(day) - 1][index] +
    ". Follow your clinician’s portion guidance."
  );
}
