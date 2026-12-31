export const languages = {
  English: {
    locale: "en-IN",
    warning:
      "This could be an emergency. Call local emergency services now. Do not wait for an appointment.",
    hello: "Hi, I’m Sam. How can I help you today?",
    help: "I can explore symptoms, suggest meals or help request an appointment. Choose a tool or type a question.",
  },
  Hindi: {
    locale: "hi-IN",
    warning:
      "यह आपात स्थिति हो सकती है। अभी स्थानीय आपातकालीन सेवाओं को कॉल करें। अपॉइंटमेंट का इंतज़ार न करें।",
    hello: "नमस्ते, मैं सैम हूँ। आज मैं आपकी कैसे मदद कर सकती हूँ?",
    help: "मैं लक्षण समझने, भोजन की योजना बनाने या डॉक्टर से मिलने का समय लेने में मदद कर सकती हूँ। आप मुझसे कोई सवाल पूछ सकते हैं।",
  },
  Urdu: {
    locale: "ur-IN",
    warning:
      "یہ ہنگامی صورت حال ہو سکتی ہے۔ فوراً مقامی ایمرجنسی سروسز کو فون کریں۔ اپائنٹمنٹ کا انتظار نہ کریں۔",
    hello: "السلام علیکم، میں سیم ہوں۔ آج میں آپ کی کیا مدد کر سکتی ہوں؟",
    help: "میں علامات سمجھنے، کھانے کی منصوبہ بندی کرنے یا ڈاکٹر سے ملنے کا وقت لینے میں آپ کی مدد کر سکتی ہوں۔ آپ مجھ سے کوئی سوال پوچھ سکتے ہیں۔",
  },
  Tamil: {
    locale: "ta-IN",
    warning:
      "இது அவசர நிலையாக இருக்கலாம். உள்ளூர் அவசர சேவையை உடனே அழைக்கவும். மருத்துவரைச் சந்திக்கும் நேரம் வரை காத்திருக்க வேண்டாம்.",
    hello: "வணக்கம், நான் சாம். இன்று உங்களுக்கு எப்படி உதவலாம்?",
    help: "அறிகுறிகளைப் புரிந்துகொள்ளவும், உணவைத் திட்டமிடவும், மருத்துவரைச் சந்திக்க நேரம் பெறவும் நான் உதவ முடியும். என்னிடம் கேள்வி கேளுங்கள்.",
  },
};
export type Language = keyof typeof languages;

const phrases = new Map([
  ["السلام علیکم", "hello"],
  ["سلام", "hello"],
  ["جی ہاں", "yes"],
  ["ہاں", "yes"],
  ["نہیں", "no"],
  ["ڈاکٹر تلاش کریں", "Find a doctor"],
  ["سات دن کا غذائی چارٹ", "7-day food chart"],
  ["नमस्ते", "hello"],
  ["வணக்கம்", "hello"],
  ["हैलो", "hello"],
  ["हाँ", "yes"],
  ["हां", "yes"],
  ["नहीं", "no"],
  ["ஆம்", "yes"],
  ["இல்லை", "no"],
  ["डॉक्टर ढूँढें", "Find a doctor"],
  ["மருத்துவரைத் தேடு", "Find a doctor"],
  ["सात दिन का भोजन चार्ट", "7-day food chart"],
  ["ஏழு நாள் உணவுத் திட்டம்", "7-day food chart"],
]);

export async function translate(text: string, language: Language) {
  if (language === "English") {
    const phrase = phrases.get(text.replace(/[.!?۔؟।]+$/, ""));
    if (phrase) return phrase;
  } else if (text === languages.English.help) return languages[language].help;
  const response = await fetch("/api/sam", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "translate", language, text }),
  });
  if (!response.ok) throw Error();
  return (await response.json()).translation as string;
}
