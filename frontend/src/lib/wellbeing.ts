export type WellbeingCategory =
  | "fever"
  | "respiratory"
  | "digestive"
  | "skin"
  | "neuro"
  | "cardio"
  | "metabolic"
  | "joint"
  | "urinary"
  | "general";

export interface CarePlan {
  key: string;
  title: string;
  category: WellbeingCategory;
  summary: string;
  hydrationGoalGlasses: number;
  specialistHint: string;
  dietFocus: string;
  doNow: string[];
  avoid: string[];
  eatAndDrink: string[];
  redFlags: string[];
  doctorQuestions: string[];
}

export interface DailyCheckIn {
  id: string;
  date: string; // YYYY-MM-DD
  createdAt: string;
  discomfort: number; // 0 (none) - 10 (severe)
  energy: number; // 0 (exhausted) - 10 (great)
  hydrationGlasses: number;
  sleepHours: number;
  temperatureF?: string;
  note: string;
}

export interface RecoveryTrend {
  status: "improving" | "steady" | "worsening" | "insufficient";
  label: string;
  message: string;
  delta: number;
}

function normalizeConditionKey(raw: string): string {
  return raw.trim().toLowerCase().replace(/\s+/g, " ");
}

export const GENERAL_WELLNESS_PLAN: CarePlan = {
  key: "general",
  title: "Daily Well-Being & Prevention",
  category: "general",
  summary:
    "Supportive daily habits to stay hydrated, rested, and prepared before any future doctor visit.",
  hydrationGoalGlasses: 8,
  specialistHint: "General Physician",
  dietFocus: "Balanced home-cooked meals with vegetables, whole grains, and protein.",
  doNow: [
    "Aim for steady hydration throughout the day rather than all at once.",
    "Keep a consistent 7–8 hour sleep schedule and short screen breaks.",
    "Log any new or recurring symptoms early so you can share accurate timelines.",
    "Practice regular handwashing and mosquito protection during seasonal fever months.",
  ],
  avoid: [
    "Self-medicating with leftover antibiotics or unprescribed painkillers.",
    "Ignoring persistent symptoms lasting more than 2–3 days.",
    "Skipping meals when fatigued or recovering from illness.",
  ],
  eatAndDrink: [
    "Warm water, soups, buttermilk, or unsweetened herbal teas.",
    "Seasonal fruits, cooked vegetables, lentils, and whole grains.",
    "Keep a simple grocery list via Personal Diet for balanced weekly prep.",
  ],
  redFlags: [
    "Chest pain, severe shortness of breath, or fainting.",
    "Sudden facial drooping, slurred speech, or one-sided weakness.",
    "Uncontrolled bleeding, high fever with confusion, or severe allergic swelling.",
  ],
  doctorQuestions: [
    "Which preventive screenings or vaccinations are due for my age group?",
    "Are my current diet, sleep, and activity levels well suited to my health history?",
  ],
};

const PLANS: Record<string, Omit<CarePlan, "key">> = {
  dengue: {
    title: "Dengue",
    category: "fever",
    summary:
      "Supportive comfort care while arranging medical evaluation and blood-count monitoring.",
    hydrationGoalGlasses: 10,
    specialistHint: "General Physician / Infectious Disease Specialist",
    dietFocus: "High-fluid, light, easy-to-digest recovery meals.",
    doNow: [
      "Rest strictly and drink steady fluids (water, ORS, tender coconut water, clear soups).",
      "Use a cool damp cloth on the forehead for fever comfort and track temperature twice daily.",
      "Use mosquito nets/repellents while ill to help prevent spreading dengue to family.",
      "Arrange a clinical visit for fever lasting more than 48 hours.",
    ],
    avoid: [
      "Do NOT take NSAIDs like ibuprofen, aspirin, or diclofenac unless a doctor explicitly approves—they increase bleeding risk.",
      "Avoid strenuous exercise, alcohol, and caffeinated drinks that worsen dehydration.",
    ],
    eatAndDrink: [
      "ORS, coconut water, warm dal broth, and diluted rice kanji.",
      "Soft fruits (papaya, banana, orange) and plain khichdi or steamed vegetables.",
    ],
    redFlags: [
      "Severe abdominal pain or persistent vomiting.",
      "Bleeding gums, nosebleeds, bruising, or blood in stool/vomit.",
      "Cold clammy skin, dizziness, or unusual drowsiness.",
    ],
    doctorQuestions: [
      "Should I get an NS1/IgM dengue test and repeat CBC platelet checks?",
      "How much daily fluid should I aim for based on my weight and age?",
      "Which warning signs mean I should return to emergency care immediately?",
    ],
  },
  malaria: {
    title: "Malaria",
    category: "fever",
    summary:
      "Supportive hydration and rest while getting prompt diagnostic blood testing.",
    hydrationGoalGlasses: 10,
    specialistHint: "Infectious Disease Specialist / General Physician",
    dietFocus: "Warm fluids and light energy-dense foods.",
    doNow: [
      "Seek timely medical testing (rapid antigen / blood smear) for cyclical fever and chills.",
      "Keep hydrated with ORS, water, and warm soups during fever and sweating episodes.",
      "Rest in a well-ventilated room and sleep under a mosquito net.",
    ],
    avoid: [
      "Do not take leftover antimalarials or antibiotics without a confirmed test and prescription.",
      "Avoid heavy, greasy meals during active fever episodes.",
    ],
    eatAndDrink: [
      "Warm vegetable soup, dal water, ORS, and soft rice or oats.",
      "Small frequent meals rather than large portions when appetite is low.",
    ],
    redFlags: [
      "Confusion, extreme drowsiness, or seizures.",
      "Yellowing of eyes/skin, dark urine, or trouble breathing.",
      "Inability to keep fluids down.",
    ],
    doctorQuestions: [
      "Do I need a malaria smear/rapid test today?",
      "If positive, how should I take the prescribed course and when should I follow up?",
    ],
  },
  typhoid: {
    title: "Typhoid",
    category: "fever",
    summary:
      "Gentle hydration, strict food hygiene, and prompt evaluation for persistent fever.",
    hydrationGoalGlasses: 9,
    specialistHint: "General Physician / Infectious Disease Specialist",
    dietFocus: "Soft, low-fiber, well-cooked hygienic foods.",
    doNow: [
      "Drink only boiled/filtered safe water and oral rehydration fluids.",
      "Wash hands thoroughly with soap before eating and after using the restroom.",
      "Record morning and evening temperatures to share with your doctor.",
    ],
    avoid: [
      "Avoid raw salads, street food, unpasteurized dairy, and spicy or fried dishes.",
      "Never stop prescribed antibiotics early if your doctor starts a course.",
    ],
    eatAndDrink: [
      "Well-cooked soft rice, khichdi, curd rice (if tolerated), boiled potatoes, and soups.",
      "Coconut water, ORS, and ripe bananas.",
    ],
    redFlags: [
      "Worsening severe abdominal pain or rigidity.",
      "Persistent vomiting, bloody stools, or marked confusion.",
      "High fever that does not improve after starting medical care.",
    ],
    doctorQuestions: [
      "Should I get a blood culture or typhoid test before taking antibiotics?",
      "How long should I avoid preparing food for others?",
    ],
  },
  "common cold": {
    title: "Common Cold",
    category: "respiratory",
    summary:
      "Comfort-focused rest, warm fluids, and gentle airway relief while recovering.",
    hydrationGoalGlasses: 9,
    specialistHint: "General Physician",
    dietFocus: "Warm broths, soothing teas, and vitamin-rich soft meals.",
    doNow: [
      "Rest and sip warm liquids (water, clear soup, ginger-tulsi tea or warm lemon water).",
      "Try gentle steam inhalation or saline nasal spray for congestion relief.",
      "Cover coughs/sneezes and wash hands frequently to protect others.",
    ],
    avoid: [
      "Avoid smoking, vaping, and dusty or cold drafty environments.",
      "Do not request antibiotics for a typical uncomplicated viral cold.",
    ],
    eatAndDrink: [
      "Warm vegetable/dal soup, rasam, khichdi, and herbal tea.",
      "Honey in warm water (only for adults and children over 1 year old).",
    ],
    redFlags: [
      "Shortness of breath, wheezing, or chest pain.",
      "High fever lasting more than 3–4 days or worsening sinus/ear pain.",
      "Symptoms that suddenly worsen after starting to improve.",
    ],
    doctorQuestions: [
      "Are my symptoms consistent with a simple viral cold or could this be sinusitis/flu?",
      "Which over-the-counter options are safe with my existing conditions?",
    ],
  },
  allergy: {
    title: "Allergy",
    category: "respiratory",
    summary:
      "Trigger-reduction and soothing care while checking for underlying allergens.",
    hydrationGoalGlasses: 8,
    specialistHint: "General Physician / Pulmonologist",
    dietFocus: "Anti-inflammatory whole foods while avoiding any personal food triggers.",
    doNow: [
      "Rinse your face and nose with cool water or saline spray after outdoor exposure.",
      "Note what you ate, touched, or were around just before symptoms started.",
      "Keep windows closed during high-pollen or dusty hours.",
    ],
    avoid: [
      "Avoid known allergens, strong perfumes, incense smoke, and harsh soaps.",
      "Do not scratch irritated eyes or skin rashes aggressively.",
    ],
    eatAndDrink: [
      "Cool water, fresh fruits (unless a trigger), and home-cooked whole meals.",
      "Avoid suspected trigger foods until reviewed with a clinician.",
    ],
    redFlags: [
      "Swelling of the lips, tongue, face, or throat.",
      "Difficulty breathing, wheezing, dizziness, or fainting (possible anaphylaxis).",
    ],
    doctorQuestions: [
      "Would allergy testing or keeping a trigger diary help narrow the cause?",
      "Do I need an emergency action plan if reactions worsen?",
    ],
  },
  "bronchial asthma": {
    title: "Bronchial Asthma",
    category: "respiratory",
    summary:
      "Airway-friendly calm routines while following your doctor's asthma action plan.",
    hydrationGoalGlasses: 8,
    specialistHint: "Pulmonologist",
    dietFocus: "Light, balanced meals avoiding known sulfite or food triggers.",
    doNow: [
      "Sit upright, stay calm, and use slow steady breathing.",
      "Keep your doctor-prescribed reliever inhaler accessible and follow your written action plan.",
      "Reduce indoor triggers: dust, smoke, pet dander, and damp mold.",
    ],
    avoid: [
      "Avoid smoke, incense, aerosol sprays, and sudden cold-air exertion.",
      "Do not delay emergency care if wheezing persists after using a reliever.",
    ],
    eatAndDrink: [
      "Warm water, soups, fruits, vegetables, and omega-3 rich foods.",
      "Avoid foods that trigger acid reflux late at night.",
    ],
    redFlags: [
      "Difficulty speaking in full sentences or gasping for air.",
      "Bluish lips/fingernails or chest pulling inward with breaths.",
      "Symptoms not improving after using a prescribed rescue inhaler.",
    ],
    doctorQuestions: [
      "Should we update my written asthma action plan or check inhaler technique?",
      "Could allergies or reflux be contributing to flare-ups?",
    ],
  },
  pneumonia: {
    title: "Pneumonia",
    category: "respiratory",
    summary:
      "Rest and close monitoring while arranging prompt clinician evaluation.",
    hydrationGoalGlasses: 9,
    specialistHint: "Pulmonologist / General Physician",
    dietFocus: "Warm, protein-rich easy-to-swallow soups and fluids.",
    doNow: [
      "See a doctor promptly for chest listening, oxygen check, and possible chest X-ray.",
      "Rest upright with extra pillows if lying flat increases coughing.",
      "Sip warm water or broth regularly to keep mucus thinner.",
    ],
    avoid: [
      "Avoid smoking and secondhand smoke completely.",
      "Do not suppress a productive cough aggressively without clinician guidance.",
    ],
    eatAndDrink: [
      "Warm soups, dal, porridge, soft eggs/tofu, and warm water.",
      "Small frequent meals to keep up strength without tiring breathing.",
    ],
    redFlags: [
      "Shortness of breath at rest, rapid breathing, or bluish lips.",
      "Sharp chest pain, coughing blood, or confusion.",
      "High fever that worsens or oxygen saturation dropping below 94%.",
    ],
    doctorQuestions: [
      "Do I need a chest X-ray or oxygen monitoring?",
      "How soon should I start seeing fever and breathing improvement?",
    ],
  },
  tuberculosis: {
    title: "Tuberculosis",
    category: "respiratory",
    summary:
      "Prompt medical testing, respiratory hygiene, and strong nutrition support.",
    hydrationGoalGlasses: 8,
    specialistHint: "Pulmonologist / Infectious Disease Specialist",
    dietFocus: "Calorie- and protein-rich home-cooked meals to support recovery.",
    doNow: [
      "Book prompt clinical evaluation and sputum/imaging testing if cough lasts over 2 weeks.",
      "Cover your mouth/nose when coughing and keep living areas well ventilated with sunlight.",
      "Track weight, appetite, and fever patterns for your doctor.",
    ],
    avoid: [
      "Avoid alcohol and tobacco, which stress the liver and lungs during recovery.",
      "Never interrupt or skip doses if a doctor starts TB treatment.",
    ],
    eatAndDrink: [
      "Protein-rich dals, paneer/tofu, eggs, nuts, milk/curd, and colorful vegetables.",
      "Frequent nutrient-dense snacks if appetite is reduced.",
    ],
    redFlags: [
      "Coughing up blood or severe chest pain.",
      "Trouble breathing or sudden severe weakness.",
      "Yellowing of skin/eyes or persistent vomiting during treatment.",
    ],
    doctorQuestions: [
      "Which tests confirm or rule out TB, and should household contacts be screened?",
      "What side effects should I monitor once treatment begins?",
    ],
  },
  gastroenteritis: {
    title: "Gastroenteritis",
    category: "digestive",
    summary:
      "Rehydration-first gentle care to replace lost fluids and soothe the stomach.",
    hydrationGoalGlasses: 10,
    specialistHint: "Gastroenterologist / General Physician",
    dietFocus: "Bland, low-fat, low-spice foods while rehydrating steadily.",
    doNow: [
      "Sip ORS (oral rehydration solution) in small sips every few minutes, especially after vomiting or loose stools.",
      "Rest and monitor urine color/frequency as a simple hydration check.",
      "Wash hands carefully to protect family members.",
    ],
    avoid: [
      "Avoid dairy (milk), greasy/fried food, spicy curries, caffeine, and sugary sodas until settled.",
      "Do not take anti-diarrheal medicine if you have high fever or bloody stools without medical advice.",
    ],
    eatAndDrink: [
      "Bananas, plain rice, toast, boiled potato, clear soup, and ORS/coconut water.",
      "Ease back into regular meals gradually over 24–48 hours.",
    ],
    redFlags: [
      "Unable to keep liquids down for more than 12 hours.",
      "Bloody stools, severe belly pain, or high fever.",
      "Dizziness on standing, very dark/no urine, or sunken eyes.",
    ],
    doctorQuestions: [
      "Do I need stool testing or IV rehydration?",
      "When is it safe to return to work/school and normal meals?",
    ],
  },
  gerd: {
    title: "GERD",
    category: "digestive",
    summary:
      "Gentle meal timing and posture habits to ease acid reflux discomfort.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist",
    dietFocus: "Small, non-spicy, low-acid meals finished 3 hours before bed.",
    doNow: [
      "Eat smaller, slower meals and stay upright for at least 2–3 hours after eating.",
      "Elevate the head of your bed slightly or sleep on your left side at night.",
      "Keep a quick trigger log (coffee, citrus, spicy or late dinners).",
    ],
    avoid: [
      "Avoid lying down right after meals, tight waistbands, smoking, and alcohol.",
      "Limit fried foods, tomatoes, chocolate, mint, and strong coffee during flare-ups.",
    ],
    eatAndDrink: [
      "Oats, idli/steamed rice, bananas, melons, cooked greens, and plain curd (if tolerated).",
      "Sip plain water rather than carbonated or citrus drinks.",
    ],
    redFlags: [
      "Chest pain radiating to arm/jaw, sweating, or shortness of breath (treat as emergency).",
      "Difficulty or pain when swallowing, persistent vomiting, or black tarry stools.",
      "Unexplained weight loss.",
    ],
    doctorQuestions: [
      "Could my symptoms need testing for H. pylori or an endoscopy?",
      "How long should I try lifestyle adjustments before reviewing long-term options?",
    ],
  },
  "peptic ulcer diseae": {
    title: "Peptic Ulcer Disease",
    category: "digestive",
    summary:
      "Stomach-soothing habits and medication safety while getting clinician evaluation.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist",
    dietFocus: "Soft, non-irritating frequent meals; skip harsh spices and acids.",
    doNow: [
      "Eat small regular meals so the stomach is neither overly full nor empty for long stretches.",
      "Note whether pain worsens before or after meals to tell your doctor.",
      "Manage stress and prioritize regular sleep.",
    ],
    avoid: [
      "Avoid NSAID painkillers (ibuprofen, aspirin, diclofenac) unless your doctor instructs otherwise.",
      "Avoid alcohol, smoking, strong coffee, and very spicy or acidic foods.",
    ],
    eatAndDrink: [
      "Soft cooked rice, oats, steamed vegetables, dal, bananas, and plain yogurt.",
      "Cool or room-temperature water and mild herbal teas.",
    ],
    redFlags: [
      "Sudden severe sharp abdominal pain.",
      "Vomiting blood/coffee-ground material or black tarry stools.",
      "Faintness, weakness, or rapid heartbeat.",
    ],
    doctorQuestions: [
      "Should I be tested for H. pylori infection?",
      "Which pain relievers are safe for my stomach?",
    ],
  },
  jaundice: {
    title: "Jaundice",
    category: "digestive",
    summary:
      "Liver-friendly hydration and rest while getting urgent liver-function tests.",
    hydrationGoalGlasses: 9,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Light, low-fat, carbohydrate-rich home-cooked meals.",
    doNow: [
      "Schedule prompt medical evaluation with liver-function blood tests.",
      "Drink clean boiled/filtered water and rest well.",
      "Check with your doctor before taking any pill, supplement, or herbal remedy.",
    ],
    avoid: [
      "Strictly avoid alcohol, oily/fried foods, and unverified herbal or traditional liver concoctions.",
      "Do not take extra acetaminophen/paracetamol without checking safe limits with your doctor.",
    ],
    eatAndDrink: [
      "Freshly prepared soft rice, dal water, steamed vegetables, and fruits.",
      "ORS, coconut water, and light soups.",
    ],
    redFlags: [
      "Confusion, extreme sleepiness, or personality changes.",
      "Severe abdominal pain, persistent vomiting, or easy bruising/bleeding.",
      "Rapidly deepening yellow color in eyes/skin.",
    ],
    doctorQuestions: [
      "What blood tests or ultrasound are needed to find the exact cause of jaundice?",
      "Are any of my current medications affecting my liver?",
    ],
  },
  "chronic cholestasis": {
    title: "Chronic Cholestasis",
    category: "digestive",
    summary:
      "Supportive liver care and skin-itch relief alongside gastroenterology follow-up.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Low-fat, balanced meals rich in water-soluble vitamins.",
    doNow: [
      "Track itching, stool/urine color changes, and fatigue patterns for your doctor.",
      "Use cool showers and fragrance-free moisturizers to soothe dry itchy skin.",
    ],
    avoid: [
      "Avoid alcohol, greasy heavy meals, and unapproved herbal supplements.",
    ],
    eatAndDrink: [
      "Lean proteins, steamed vegetables, rice/oats, and fruits.",
      "Small frequent meals with steady water intake.",
    ],
    redFlags: [
      "High fever with chills and right-upper belly pain.",
      "Confusion, severe bleeding, or persistent vomiting.",
    ],
    doctorQuestions: [
      "Do I need updated liver enzyme tests or bile-duct imaging?",
      "Should my vitamin levels (A, D, E, K) be checked?",
    ],
  },
  "alcoholic hepatitis": {
    title: "Alcoholic Hepatitis",
    category: "digestive",
    summary:
      "Immediate medical evaluation and complete alcohol cessation support.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Protein- and nutrient-rich low-fat small meals.",
    doNow: [
      "Arrange prompt clinician evaluation—liver inflammation needs medical supervision.",
      "Prioritize steady fluids, rest, and regular nourishing meals.",
    ],
    avoid: [
      "Stop alcohol completely—even small amounts can worsen liver injury.",
      "Avoid unprescribed painkillers or herbal supplements.",
    ],
    eatAndDrink: [
      "Soft protein foods (dal, eggs, curd, tofu), whole grains, soups, and fresh fruit.",
    ],
    redFlags: [
      "Confusion, drowsiness, vomiting blood, or black stools.",
      "Rapidly swelling abdomen, fever, or severe weakness.",
    ],
    doctorQuestions: [
      "What liver-support and alcohol-cessation resources are recommended?",
      "How closely should my blood tests be monitored?",
    ],
  },
  migraine: {
    title: "Migraine",
    category: "neuro",
    summary:
      "Quiet dark-room rest, hydration, and trigger tracking to ease migraine episodes.",
    hydrationGoalGlasses: 9,
    specialistHint: "Neurologist",
    dietFocus: "Consistent meal timing with steady water intake.",
    doNow: [
      "Rest in a dark, quiet, cool room and place a cold compress on your forehead or neck.",
      "Sip water calmly—mild dehydration commonly worsens headaches.",
      "Log sleep hours, skipped meals, screens, or foods to spot triggers.",
    ],
    avoid: [
      "Avoid bright screens, loud noise, strong smells, skipped meals, and sudden caffeine withdrawal.",
      "Avoid overusing painkillers more than 2–3 days a week without medical guidance.",
    ],
    eatAndDrink: [
      "Plain water, mild ginger tea (helps nausea), oats, bananas, and simple balanced meals.",
    ],
    redFlags: [
      "Sudden 'thunderclap' worst headache of your life.",
      "Headache with fever, stiff neck, confusion, vision loss, or one-sided weakness.",
      "Headache following a head injury.",
    ],
    doctorQuestions: [
      "Do my symptoms fit migraine, and should I keep a headache diary?",
      "When would preventive strategies or neuroimaging be appropriate?",
    ],
  },
  "(vertigo) paroymsal positional vertigo": {
    title: "Positional Vertigo (BPPV)",
    category: "neuro",
    summary:
      "Fall-prevention and slow position changes while arranging evaluation.",
    hydrationGoalGlasses: 8,
    specialistHint: "Neurologist / ENT Specialist",
    dietFocus: "Regular low-sodium balanced meals and steady hydration.",
    doNow: [
      "Rise slowly from bed or chairs; sit on the edge for 30 seconds before standing.",
      "Keep hallways clear, well lit, and use support rails when dizzy.",
      "Focus on a fixed point in front of you when spinning occurs.",
    ],
    avoid: [
      "Do not drive, climb ladders, or operate machinery during dizzy episodes.",
      "Avoid sudden head tilts or rapid bending over.",
    ],
    eatAndDrink: [
      "Steady plain water, light regular meals, and avoid excess salt or alcohol.",
    ],
    redFlags: [
      "Double vision, slurred speech, facial drooping, or limb weakness.",
      "Severe headache, fainting, or inability to walk straight.",
    ],
    doctorQuestions: [
      "Could a clinician-guided repositioning maneuver (like Epley) help my vertigo?",
      "Should we rule out inner-ear or blood-pressure causes?",
    ],
  },
  "paralysis (brain hemorrhage)": {
    title: "Possible Stroke / Paralysis Warning",
    category: "neuro",
    summary:
      "Time-critical neurological emergency — do NOT wait at home for this condition.",
    hydrationGoalGlasses: 8,
    specialistHint: "Emergency / Neurologist",
    dietFocus: "Do not give food or drink by mouth if swallowing or speech is impaired.",
    doNow: [
      "Call 911 (US/Canada) or 108 / 112 (India) immediately.",
      "Note the exact time symptoms started—doctors rely on this for urgent care.",
      "Keep the person safe, lying calmly on their side if drowsy.",
    ],
    avoid: [
      "Do NOT give food, water, aspirin, or home remedies before emergency evaluation.",
      "Do NOT drive yourself to the hospital.",
    ],
    eatAndDrink: [
      "Follow hospital guidance only until swallowing safety is confirmed.",
    ],
    redFlags: [
      "Facial drooping, arm weakness, slurred speech, sudden vision loss, or severe headache.",
    ],
    doctorQuestions: [
      "What urgent rehab, blood-pressure control, and secondary-prevention plan is needed?",
    ],
  },
  "heart attack": {
    title: "Possible Heart Attack Warning",
    category: "cardio",
    summary:
      "Life-threatening emergency — call emergency services immediately instead of self-treating.",
    hydrationGoalGlasses: 8,
    specialistHint: "Emergency / Cardiologist",
    dietFocus: "Emergency care first; heart-healthy diet guidance comes after stabilization.",
    doNow: [
      "Call 911 (US/Canada) or 108 / 112 (India) immediately.",
      "Sit or rest calmly in a comfortable position while waiting for emergency responders.",
      "Keep a list of current medications and allergies ready for paramedics.",
    ],
    avoid: [
      "Do NOT ignore chest pressure, jaw/arm discomfort, sweating, or breathlessness.",
      "Do NOT drive yourself to the hospital.",
    ],
    eatAndDrink: [
      "Nothing to eat or drink while awaiting emergency medical care.",
    ],
    redFlags: [
      "Chest pain/pressure, sweating, nausea, shortness of breath, dizziness, or pain spreading to arm/back/jaw.",
    ],
    doctorQuestions: [
      "What follow-up tests, cardiac rehab, and lifestyle targets should I follow after stabilization?",
    ],
  },
  hypertension: {
    title: "Hypertension (High Blood Pressure)",
    category: "cardio",
    summary:
      "Calm heart-friendly habits and blood-pressure tracking between doctor visits.",
    hydrationGoalGlasses: 8,
    specialistHint: "Cardiologist / General Physician",
    dietFocus: "Low-sodium, potassium-rich DASH-style whole meals.",
    doNow: [
      "Measure blood pressure after resting quietly for 5 minutes; keep a written log.",
      "Practice slow deep breathing (5 minutes daily), gentle walking, and regular sleep.",
      "Take any doctor-prescribed blood-pressure medicine consistently.",
    ],
    avoid: [
      "Avoid excessive salt, pickles/papads, packaged snacks, smoking, and excess alcohol.",
      "Never stop prescribed BP medications abruptly just because readings look normal.",
    ],
    eatAndDrink: [
      "Fresh vegetables, fruits, dals, oats, nuts (unsalted), and home-cooked low-salt meals.",
      "Limit excess caffeine and high-sodium sauces.",
    ],
    redFlags: [
      "Very high BP (≥180/120) with chest pain, breathlessness, vision change, headache, or numbness.",
    ],
    doctorQuestions: [
      "What is my personal target blood-pressure range?",
      "Should I monitor at home with an upper-arm cuff?",
    ],
  },
  "varicose veins": {
    title: "Varicose Veins",
    category: "cardio",
    summary:
      "Circulation-friendly movement and leg elevation for everyday vein comfort.",
    hydrationGoalGlasses: 8,
    specialistHint: "Vascular Surgeon",
    dietFocus: "High-fiber, low-salt whole foods to reduce swelling.",
    doNow: [
      "Elevate your legs above heart level for 15–20 minutes after long standing.",
      "Take brief walking or ankle-flex breaks every 45–60 minutes.",
      "Ask your doctor whether graduated compression stockings are appropriate.",
    ],
    avoid: [
      "Avoid standing/sitting completely still for long hours or wearing very tight waistbands.",
    ],
    eatAndDrink: [
      "Fiber-rich vegetables, whole grains, berries/fruits, and plenty of water.",
      "Go easy on salty foods that worsen ankle swelling.",
    ],
    redFlags: [
      "Sudden painful swelling, warmth, or redness in one calf (possible blood clot).",
      "Bleeding from a vein or non-healing ankle ulcers.",
    ],
    doctorQuestions: [
      "Would a Doppler ultrasound check help assess vein flow?",
      "Which compression grade and exercise plan fit me best?",
    ],
  },
  diabetes: {
    title: "Diabetes",
    category: "metabolic",
    summary:
      "Steady meal timing, hydration, and blood-sugar monitoring alongside your physician.",
    hydrationGoalGlasses: 8,
    specialistHint: "Endocrinologist / Diabetologist",
    dietFocus: "High-fiber, balanced-plate meals with steady complex carbs.",
    doNow: [
      "Track fasting/post-meal readings if you use a glucometer and note patterns.",
      "Walk gently for 10–15 minutes after main meals to support steady glucose.",
      "Inspect your feet daily for small cuts, redness, or numbness.",
    ],
    avoid: [
      "Avoid sugary drinks, skipped meals, and extreme fad diets without medical guidance.",
      "Do not adjust insulin or diabetes medications on your own.",
    ],
    eatAndDrink: [
      "Non-starchy vegetables, dals/legumes, whole grains (millets, oats, brown rice), and lean proteins.",
      "Plain water, unsweetened buttermilk, or herbal teas.",
    ],
    redFlags: [
      "Very low sugar signs (shakiness, sweating, confusion) or very high sugar with vomiting/fruity breath.",
      "Slow-healing foot sores or sudden vision changes.",
    ],
    doctorQuestions: [
      "What are my target HbA1c and daily glucose ranges?",
      "How often should I schedule eye, kidney, and foot checks?",
    ],
  },
  hypoglycemia: {
    title: "Hypoglycemia (Low Blood Sugar)",
    category: "metabolic",
    summary:
      "Immediate safe sugar awareness and steady meal spacing to prevent dips.",
    hydrationGoalGlasses: 8,
    specialistHint: "Endocrinologist / General Physician",
    dietFocus: "Regular balanced meals combining complex carbs and protein.",
    doNow: [
      "If awake and able to swallow safely, follow the 15–15 rule for confirmed low sugar (15g fast-acting carb, recheck in 15 min).",
      "Follow recovery with a balanced snack containing complex carbs and protein.",
      "Record timing relative to meals, exercise, and medications for your doctor.",
    ],
    avoid: [
      "Never give food or drink to someone who is drowsy or unable to swallow safely.",
      "Avoid skipping meals or exercising hard without checking sugar if on diabetes meds.",
    ],
    eatAndDrink: [
      "Regular small meals: whole-grain toast with peanut butter, dal/roti, or curd with fruit.",
    ],
    redFlags: [
      "Confusion, slurred speech, seizures, or fainting (call emergency services immediately).",
    ],
    doctorQuestions: [
      "Could any of my medications or meal gaps be causing low blood sugar?",
      "Should I carry emergency glucose tablets or a rescue kit?",
    ],
  },
  hyperthyroidism: {
    title: "Hyperthyroidism",
    category: "metabolic",
    summary:
      "Restful pacing and symptom tracking while awaiting thyroid hormone evaluation.",
    hydrationGoalGlasses: 9,
    specialistHint: "Endocrinologist",
    dietFocus: "Nutrient-dense balanced meals with adequate calcium and protein.",
    doNow: [
      "Log resting heart rate, weight changes, sleep, and heat sensitivity for your doctor.",
      "Keep cool, rest when fatigued, and practice calm breathing for jitteriness.",
    ],
    avoid: [
      "Limit excess caffeine, energy drinks, and iodine-heavy supplements unless advised.",
    ],
    eatAndDrink: [
      "Balanced home meals with protein, leafy greens, calcium sources, and steady fluids.",
    ],
    redFlags: [
      "Very fast/irregular heartbeat, high fever, severe agitation, or confusion.",
      "Chest pain or severe eye pain/vision changes.",
    ],
    doctorQuestions: [
      "Do I need TSH, free T3/T4, or thyroid antibody tests?",
      "What level of exercise is safe until my heart rate stabilizes?",
    ],
  },
  hypothyroidism: {
    title: "Hypothyroidism",
    category: "metabolic",
    summary:
      "Consistent routines, gentle movement, and thyroid lab follow-up.",
    hydrationGoalGlasses: 8,
    specialistHint: "Endocrinologist",
    dietFocus: "Fiber-rich whole meals, adequate protein, and consistent timing.",
    doNow: [
      "Track fatigue, cold sensitivity, mood, and bowel habits for your doctor.",
      "Build gentle daily movement (walking, stretching) and regular sleep hours.",
    ],
    avoid: [
      "If prescribed thyroid medicine, avoid taking iron/calcium supplements at the exact same hour.",
      "Do not take unprescribed iodine or kelp pills.",
    ],
    eatAndDrink: [
      "Whole grains, vegetables, fruits, lentils, nuts/seeds, and lean proteins.",
    ],
    redFlags: [
      "Extreme drowsiness, severe confusion, very slow pulse, or swelling around face/throat.",
    ],
    doctorQuestions: [
      "How soon should we recheck TSH levels?",
      "Could vitamin D, B12, or iron also be contributing to my fatigue?",
    ],
  },
  "urinary tract infection": {
    title: "Urinary Tract Infection (UTI)",
    category: "urinary",
    summary:
      "Comfort-focused hydration and timely urine testing with a clinician.",
    hydrationGoalGlasses: 10,
    specialistHint: "Urologist / General Physician",
    dietFocus: "High plain-water intake; skip bladder-irritating drinks temporarily.",
    doNow: [
      "Drink plenty of plain water throughout the day to help flush the urinary tract.",
      "Empty your bladder fully and do not hold urine for long periods.",
      "Arrange a urine routine/culture test promptly rather than guessing antibiotics.",
    ],
    avoid: [
      "Avoid caffeine, alcohol, carbonated sodas, and very spicy foods during discomfort.",
      "Avoid leftover antibiotics or stopping a prescribed course early.",
    ],
    eatAndDrink: [
      "Plain water, coconut water, mild soups, and gentle home-cooked meals.",
    ],
    redFlags: [
      "Fever, chills, nausea/vomiting, or pain in the side/lower back (possible kidney infection).",
      "Blood in urine or inability to pass urine.",
    ],
    doctorQuestions: [
      "Should we send a urine culture to pick the right targeted treatment?",
      "What steps can help prevent repeat UTIs?",
    ],
  },
  "dimorphic hemmorhoids(piles)": {
    title: "Hemorrhoids (Piles)",
    category: "digestive",
    summary:
      "High-fiber comfort, steady water, and gentle bowel habits.",
    hydrationGoalGlasses: 10,
    specialistHint: "Gastroenterologist / General Surgeon",
    dietFocus: "High-fiber softening foods with generous water.",
    doNow: [
      "Try a warm sitz bath for 10–15 minutes to soothe swelling and discomfort.",
      "Avoid straining on the toilet and respond promptly when you feel the urge.",
      "Increase fiber gradually alongside extra water.",
    ],
    avoid: [
      "Avoid sitting on the toilet for long stretches with phones/reading.",
      "Avoid very spicy, low-fiber processed meals during flare-ups.",
    ],
    eatAndDrink: [
      "Oats, whole fruits (papaya, pear, banana), leafy greens, dals, and plain water.",
    ],
    redFlags: [
      "Heavy or persistent rectal bleeding, severe pain, fever, or dizziness.",
      "New bleeding in adults over 40 should always be evaluated by a doctor.",
    ],
    doctorQuestions: [
      "Could another cause explain rectal bleeding and need evaluation?",
      "Which soothing topical or fiber plan is safest for me?",
    ],
  },
  arthritis: {
    title: "Arthritis",
    category: "joint",
    summary:
      "Joint-gentle movement, warmth/cool packs, and steady mobility support.",
    hydrationGoalGlasses: 8,
    specialistHint: "Orthopedist / Rheumatologist",
    dietFocus: "Anti-inflammatory whole foods rich in vegetables and omega-3s.",
    doNow: [
      "Use warm compresses for morning stiffness or cool packs for warm swollen joints.",
      "Keep joints gently moving with low-impact walking, stretching, or swimming.",
      "Track which joints swell and how long morning stiffness lasts.",
    ],
    avoid: [
      "Avoid high-impact jumping during flare-ups and long-term unmonitored painkiller use.",
    ],
    eatAndDrink: [
      "Vegetables, berries/fruits, turmeric-spiced home foods, nuts/seeds, and whole grains.",
    ],
    redFlags: [
      "A single hot, red, severely swollen joint with fever.",
      "Sudden inability to bear weight.",
    ],
    doctorQuestions: [
      "Do my symptoms suggest inflammatory vs wear-and-tear arthritis?",
      "Which gentle physical-therapy exercises will protect my joints?",
    ],
  },
  osteoarthristis: {
    title: "Osteoarthritis",
    category: "joint",
    summary:
      "Everyday joint protection, gentle strengthening, and stiffness relief.",
    hydrationGoalGlasses: 8,
    specialistHint: "Orthopedist",
    dietFocus: "Balanced whole foods supporting healthy weight and joint comfort.",
    doNow: [
      "Alternate gentle mobility exercises with short rest periods.",
      "Use supportive cushioned footwear and warm packs before activity.",
    ],
    avoid: [
      "Avoid deep squatting/kneeling strain and unmonitored daily NSAID painkillers.",
    ],
    eatAndDrink: [
      "Protein-rich dals, calcium-rich foods, leafy greens, fruits, and omega-3 sources.",
    ],
    redFlags: [
      "Hot red joint with fever, sudden locking/giving way, or severe swelling after a fall.",
    ],
    doctorQuestions: [
      "Would a guided physiotherapy program help strengthen supporting muscles?",
      "Are X-rays or topical options appropriate right now?",
    ],
  },
  "cervical spondylosis": {
    title: "Cervical Spondylosis",
    category: "joint",
    summary:
      "Neck posture resets, ergonomic breaks, and gentle warmth for stiffness.",
    hydrationGoalGlasses: 8,
    specialistHint: "Orthopedist / Neurologist",
    dietFocus: "Balanced calcium, vitamin D, and anti-inflammatory whole foods.",
    doNow: [
      "Take 2-minute screen-posture breaks every 30–40 minutes; keep screens at eye level.",
      "Apply a warm pack to tight shoulder/neck muscles and use a supportive single pillow.",
    ],
    avoid: [
      "Avoid cradling a phone between ear and shoulder, heavy overhead lifting, or rough neck cracking.",
    ],
    eatAndDrink: [
      "Balanced home meals with leafy greens, calcium sources, dal/protein, and water.",
    ],
    redFlags: [
      "Numbness, weakness, or shooting pain down both arms/hands.",
      "Trouble walking/balance or bladder/bowel control changes.",
    ],
    doctorQuestions: [
      "Which gentle neck-mobility exercises are safe for me?",
      "Do my symptoms require imaging or physiotherapy?",
    ],
  },
  "fungal infection": {
    title: "Fungal Skin Infection",
    category: "skin",
    summary:
      "Cool, dry skin hygiene to limit spread while arranging proper diagnosis.",
    hydrationGoalGlasses: 8,
    specialistHint: "Dermatologist",
    dietFocus: "Balanced whole foods and steady hydration.",
    doNow: [
      "Keep the affected skin clean and completely dry—pat dry gently after bathing.",
      "Wear loose, breathable cotton clothes and wash towels/linens separately.",
    ],
    avoid: [
      "Avoid strong over-the-counter steroid creams on itchy rashes—they can worsen fungal infections.",
      "Do not share towels, combs, or tight damp clothing.",
    ],
    eatAndDrink: [
      "Plain water, fresh vegetables, probiotic curd/yogurt, and balanced home meals.",
    ],
    redFlags: [
      "Rapidly spreading redness, severe pain, pus/oozing, or fever.",
    ],
    doctorQuestions: [
      "Which targeted antifungal cream and duration should I use?",
      "How do I stop this infection from recurring or spreading at home?",
    ],
  },
  psoriasis: {
    title: "Psoriasis",
    category: "skin",
    summary:
      "Barrier-soothing skin care and trigger awareness with dermatology support.",
    hydrationGoalGlasses: 8,
    specialistHint: "Dermatologist",
    dietFocus: "Whole-food anti-inflammatory meals; track personal flare triggers.",
    doNow: [
      "Apply thick fragrance-free moisturizer right after short lukewarm baths.",
      "Track stress, skin injuries, weather shifts, or illnesses that trigger flares.",
    ],
    avoid: [
      "Avoid picking/scratching scales, harsh fragranced soaps, and very hot showers.",
    ],
    eatAndDrink: [
      "Vegetables, fruits, nuts/seeds, omega-3 sources, and plenty of water.",
    ],
    redFlags: [
      "Widespread fiery red peeling skin, fever, chills, or painful swollen joints.",
    ],
    doctorQuestions: [
      "Could joint pain be linked to psoriatic arthritis?",
      "Which gentle daily skin routine fits my flare pattern?",
    ],
  },
  acne: {
    title: "Acne",
    category: "skin",
    summary:
      "Gentle non-stripping skincare and patience while tracking triggers.",
    hydrationGoalGlasses: 8,
    specialistHint: "Dermatologist",
    dietFocus: "Balanced low-glycemic whole foods and steady water.",
    doNow: [
      "Wash gently twice daily with a mild fragrance-free cleanser and lukewarm water.",
      "Change pillowcases regularly and choose non-comedogenic products.",
    ],
    avoid: [
      "Avoid squeezing/picking pimples, harsh scrubs, and heavy oily hair/face products.",
    ],
    eatAndDrink: [
      "Water, vegetables, fruits, whole grains, and note if excess sugary drinks worsen breakouts.",
    ],
    redFlags: [
      "Deep painful cysts leaving scars, spreading facial redness/fever, or sudden severe flare.",
    ],
    doctorQuestions: [
      "Would targeted prescription-strength topical care prevent scarring?",
      "Could hormonal factors be contributing?",
    ],
  },
  impetigo: {
    title: "Impetigo",
    category: "skin",
    summary:
      "Clean, gentle care to prevent spreading contagious skin sores.",
    hydrationGoalGlasses: 8,
    specialistHint: "Dermatologist / General Physician",
    dietFocus: "Hydrating balanced whole foods to support skin healing.",
    doNow: [
      "Wash hands frequently with soap and keep sores loosely covered as advised.",
      "Wash towels, clothes, and bedding separately in hot water.",
    ],
    avoid: [
      "Do not scratch or pick honey-colored crusts—this spreads infection easily.",
      "Avoid close skin contact or sharing personal items until cleared by a doctor.",
    ],
    eatAndDrink: [
      "Balanced protein, fruits/vegetables, and steady water.",
    ],
    redFlags: [
      "Fever, rapidly spreading redness/warmth, swelling, or worsening pain.",
    ],
    doctorQuestions: [
      "Do I need topical or oral antibiotics?",
      "When is it safe to return to school, work, or sports?",
    ],
  },
  "chicken pox": {
    title: "Chickenpox",
    category: "skin",
    summary:
      "Soothing itch relief, cool hydration, and home isolation until spots crust over.",
    hydrationGoalGlasses: 9,
    specialistHint: "General Physician / Dermatologist",
    dietFocus: "Cool, soft, soothing meals if mouth sores make eating tender.",
    doNow: [
      "Isolate at home until every blister has crusted over (especially away from pregnant or immunocompromised people).",
      "Keep fingernails trimmed and try cool/lukewarm soothing baths for itching.",
      "Drink plenty of cool fluids.",
    ],
    avoid: [
      "Do NOT use aspirin (risk of Reye's syndrome) or ibuprofen in chickenpox without a doctor's advice.",
      "Avoid scratching blisters to reduce scarring and bacterial infection.",
    ],
    eatAndDrink: [
      "Cool water, coconut water, soft curd rice, mashed banana, oats, and mild soups.",
    ],
    redFlags: [
      "Trouble breathing, severe cough, confusion, stiff neck, or repeated vomiting.",
      "Blisters becoming very red, hot, swollen, or oozing pus.",
    ],
    doctorQuestions: [
      "Do I qualify for antiviral treatment based on age or health risks?",
      "When am I no longer contagious?",
    ],
  },
  "drug reaction": {
    title: "Possible Drug Reaction",
    category: "skin",
    summary:
      "Stop unprescribed triggers safely and consult your doctor promptly with the exact medicine name.",
    hydrationGoalGlasses: 8,
    specialistHint: "General Physician / Dermatologist",
    dietFocus: "Simple hydrating meals until reviewed by a clinician.",
    doNow: [
      "Write down the exact name, dose, and time of any new medicine, supplement, or topical cream.",
      "Contact the prescribing doctor promptly before taking the next dose.",
      "Take clear photos of any rash to show your clinician.",
    ],
    avoid: [
      "Never ignore new hives, mucosal sores, or swelling after a medication.",
    ],
    eatAndDrink: [
      "Plain water and mild familiar foods (avoid introducing new foods right now).",
    ],
    redFlags: [
      "Swollen lips/tongue/throat, breathing difficulty, dizziness, or blistering inside mouth/eyes.",
    ],
    doctorQuestions: [
      "Should this medication be recorded permanently as an allergy in my profile?",
      "What safe alternative can I use instead?",
    ],
  },
  "hepatitis a": {
    title: "Hepatitis A",
    category: "digestive",
    summary:
      "Liver-friendly rest, safe water, and hygiene while recovering under medical care.",
    hydrationGoalGlasses: 9,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Light, low-fat, clean home-cooked meals.",
    doNow: [
      "Rest generously, drink boiled/filtered water, and maintain strict handwashing.",
      "Avoid preparing food for others while actively ill.",
    ],
    avoid: [
      "Strictly avoid alcohol, oily foods, and unprescribed painkillers/herbal remedies.",
    ],
    eatAndDrink: [
      "Soft rice, dal water, steamed veggies, bananas, coconut water, and soups.",
    ],
    redFlags: [
      "Extreme drowsiness, confusion, persistent vomiting, or bleeding/bruising.",
    ],
    doctorQuestions: [
      "How should I monitor recovery liver tests, and should household contacts be vaccinated?",
    ],
  },
  "hepatitis b": {
    title: "Hepatitis B",
    category: "digestive",
    summary:
      "Hepatology follow-up, liver protection, and protecting close contacts.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Balanced low-fat whole foods with clean hydration.",
    doNow: [
      "Keep regular medical checkups and liver-function monitoring.",
      "Avoid sharing razors, toothbrushes, or sharp personal tools.",
    ],
    avoid: [
      "Avoid alcohol, smoking, and unverified herbal supplements.",
    ],
    eatAndDrink: [
      "Home-cooked vegetables, dals, whole grains, fruits, and lean proteins.",
    ],
    redFlags: [
      "Deepening jaundice, confusion, vomiting blood, or severe belly swelling/pain.",
    ],
    doctorQuestions: [
      "What viral-load/liver-monitoring schedule do I need?",
      "Should family members check vaccination status?",
    ],
  },
  "hepatitis c": {
    title: "Hepatitis C",
    category: "digestive",
    summary:
      "Prompt specialist evaluation—modern treatments can cure most Hepatitis C infections.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Whole-food liver-friendly diet with steady water.",
    doNow: [
      "Schedule follow-up with a liver specialist to review confirmatory RNA tests.",
      "Avoid sharing personal sharp items like razors or nail clippers.",
    ],
    avoid: [
      "Avoid alcohol and unprescribed supplements that add liver strain.",
    ],
    eatAndDrink: [
      "Fruits, vegetables, lean proteins, whole grains, and plain water.",
    ],
    redFlags: [
      "Jaundice, confusion, dark urine, severe fatigue, or belly swelling.",
    ],
    doctorQuestions: [
      "Am I a candidate for short-course direct-acting antiviral treatment?",
    ],
  },
  "hepatitis d": {
    title: "Hepatitis D",
    category: "digestive",
    summary:
      "Specialist hepatology monitoring and careful liver protection.",
    hydrationGoalGlasses: 8,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Light, nourishing low-fat home meals.",
    doNow: [
      "Follow up promptly with a hepatologist for combined HBV/HDV monitoring.",
      "Prioritize rest and safe hygiene habits.",
    ],
    avoid: [
      "Avoid alcohol and unapproved medications or herbal remedies.",
    ],
    eatAndDrink: [
      "Balanced whole grains, dals, vegetables, fruits, and clean water.",
    ],
    redFlags: [
      "Worsening jaundice, confusion, vomiting blood, or severe abdominal pain.",
    ],
    doctorQuestions: [
      "How closely should my liver health and specialist treatment options be tracked?",
    ],
  },
  "hepatitis e": {
    title: "Hepatitis E",
    category: "digestive",
    summary:
      "Safe water, liver-gentle meals, and medical supervision (especially critical in pregnancy).",
    hydrationGoalGlasses: 9,
    specialistHint: "Gastroenterologist / Hepatologist",
    dietFocus: "Low-fat, hygienically prepared soft foods and safe fluids.",
    doNow: [
      "Drink only boiled/filtered safe water and rest well.",
      "Seek urgent obstetric/medical review if pregnant.",
    ],
    avoid: [
      "Avoid alcohol, greasy foods, street food, and self-prescribed liver remedies.",
    ],
    eatAndDrink: [
      "Soft rice, dal water, soups, steamed veggies, ORS, and fresh fruit.",
    ],
    redFlags: [
      "Pregnancy with jaundice/fever, confusion, vomiting, or bleeding.",
    ],
    doctorQuestions: [
      "What repeat liver tests should I schedule during recovery?",
    ],
  },
  aids: {
    title: "HIV / AIDS Support",
    category: "general",
    summary:
      "Confidential clinical care, nutrition support, and infection prevention.",
    hydrationGoalGlasses: 8,
    specialistHint: "Infectious Disease Specialist",
    dietFocus: "Clean, well-cooked, protein- and vitamin-rich balanced meals.",
    doNow: [
      "Connect confidentially with a licensed infectious-disease doctor for confirmatory testing and care.",
      "Keep food hygienically prepared and maintain consistent medical follow-up.",
    ],
    avoid: [
      "Avoid raw/undercooked meats, unpasteurized dairy, and skipping prescribed therapy.",
    ],
    eatAndDrink: [
      "Well-cooked dals, lean proteins, whole grains, washed fruits, and safe filtered water.",
    ],
    redFlags: [
      "High fever, trouble breathing, persistent diarrhea/weight loss, or sudden vision/neurological changes.",
    ],
    doctorQuestions: [
      "What confirmatory testing, CD4/viral load checks, and confidential support services are available?",
    ],
  },
};

export function getCarePlanForCondition(condition?: string | null): CarePlan {
  if (!condition) return GENERAL_WELLNESS_PLAN;
  const key = normalizeConditionKey(condition);
  const direct = PLANS[key];
  if (direct) return { key, ...direct };
  // Loose partial match fallback
  const found = Object.entries(PLANS).find(
    ([k]) => key.includes(k) || k.includes(key)
  );
  if (found) return { key: found[0], ...found[1] };
  return {
    ...GENERAL_WELLNESS_PLAN,
    key,
    title: condition.trim(),
    summary: `General supportive home-care reminders while arranging evaluation with a licensed doctor for ${condition.trim()}.`,
  };
}

export function getAllCoveredConditions(): string[] {
  return Object.values(PLANS).map((p) => p.title);
}

export function calculateAge(dateOfBirth?: string | null): number | null {
  if (!dateOfBirth) return null;
  const dob = new Date(dateOfBirth);
  if (Number.isNaN(dob.getTime())) return null;
  const now = new Date();
  let age = now.getFullYear() - dob.getFullYear();
  const m = now.getMonth() - dob.getMonth();
  if (m < 0 || (m === 0 && now.getDate() < dob.getDate())) age -= 1;
  return age >= 0 && age <= 125 ? age : null;
}

export function getProfileCautions(
  plan: CarePlan,
  profile: {
    dateOfBirth?: string | null;
    preExistingConditions?: string[];
    allergies?: string[];
  }
): string[] {
  const cautions: string[] = [];
  const age = calculateAge(profile.dateOfBirth);
  const conditions = (profile.preExistingConditions ?? []).map((c) =>
    c.toLowerCase()
  );
  const allergies = profile.allergies ?? [];

  if (age !== null && age >= 65) {
    cautions.push(
      `Age ${age}: Fevers, dehydration, and mild infections can escalate faster—consider checking in with a doctor earlier.`
    );
  } else if (age !== null && age < 18) {
    cautions.push(
      `Age ${age}: Please involve a parent/guardian and pediatrician before giving any medication (never give aspirin to minors during viral illness).`
    );
  }

  if (allergies.length > 0) {
    cautions.push(
      `Recorded allergies (${allergies.join(", ")}): Double-check food labels in Personal Diet and inform every clinician before starting treatment.`
    );
  }

  if (
    conditions.some((c) => c.includes("diabetes") || c.includes("sugar")) &&
    (plan.category === "fever" || plan.category === "digestive")
  ) {
    cautions.push(
      "Diabetes on file: Illness can shift blood sugar unexpectedly—monitor readings closely and choose unsweetened ORS/hydration options as advised by your doctor."
    );
  }

  if (
    conditions.some((c) => c.includes("hypertension") || c.includes("bp") || c.includes("heart")) &&
    plan.category === "fever"
  ) {
    cautions.push(
      "Heart/BP history on file: Check with a clinician before using decongestants or NSAIDs, and avoid excess salt in broths."
    );
  }

  if (
    conditions.some((c) => c.includes("asthma") || c.includes("copd")) &&
    plan.category === "respiratory"
  ) {
    cautions.push(
      "Respiratory condition on file: Keep your prescribed reliever inhaler handy and seek care sooner if breathing tightens."
    );
  }

  if (
    conditions.some((c) => c.includes("kidney") || c.includes("renal")) &&
    plan.hydrationGoalGlasses >= 9
  ) {
    cautions.push(
      "Kidney condition on file: Always follow your nephrologist's specific daily fluid limit rather than generic hydration targets."
    );
  }

  return cautions;
}

export function computeRecoveryTrend(checkIns: DailyCheckIn[]): RecoveryTrend {
  if (checkIns.length < 2) {
    return {
      status: "insufficient",
      label: "Log 2+ days for trend",
      message:
        "Add a quick daily check-in today and tomorrow to track whether you are improving, steady, or worsening.",
      delta: 0,
    };
  }
  const sorted = [...checkIns].sort((a, b) =>
    a.createdAt.localeCompare(b.createdAt)
  );
  const latest = sorted[sorted.length - 1];
  const earlier = sorted.slice(Math.max(0, sorted.length - 4), -1);
  const avgEarlier =
    earlier.reduce((sum, item) => sum + item.discomfort, 0) / earlier.length;
  const delta = Number((latest.discomfort - avgEarlier).toFixed(1));

  if (delta >= 1.5 || (latest.discomfort >= 8 && delta >= 0)) {
    return {
      status: "worsening",
      label: "Worsening trend",
      message:
        "Your discomfort score is trending up. Consider booking a doctor consultation or tele-visit soon—seek emergency care for red-flag symptoms.",
      delta,
    };
  }
  if (delta <= -1.2) {
    return {
      status: "improving",
      label: "Improving trend",
      message:
        "Your discomfort score is trending down. Keep up rest, hydration, and gentle meals while finishing your doctor's advice.",
      delta,
    };
  }
  return {
    status: "steady",
    label: "Steady",
    message:
      "Symptoms look relatively steady. If discomfort persists beyond 2–3 days without improvement, arrange a medical check-in.",
    delta,
  };
}

export function getClientFollowUpQuestions(
  predictions: { disease: string; probability: number }[],
  recognizedSymptoms: string[]
): string[] {
  const hints: Record<string, string[]> = {
    dengue: ["pain behind the eyes", "joint pain", "skin rash"],
    malaria: ["chills or shivering", "heavy sweating after fever"],
    typhoid: ["persistent belly pain", "constipation or loss of appetite"],
    "common cold": ["continuous sneezing", "runny nose or sinus pressure"],
    allergy: ["watery itchy eyes", "trigger exposure (dust/pollen/food)"],
    pneumonia: ["sharp chest pain when breathing", "rusty or thick phlegm"],
    "bronchial asthma": ["wheezing sound", "night-time chest tightness"],
    migraine: ["light/sound sensitivity", "visual aura before headache"],
    gerd: ["sour acid taste", "burning feeling after lying down"],
    gastroenteritis: ["watery loose stools", "signs of dry mouth/dizziness"],
    "urinary tract infection": ["burning while urinating", "frequent small urges"],
  };
  const used = new Set(recognizedSymptoms.map((s) => s.toLowerCase()));
  const out: string[] = [];
  for (const pred of predictions.slice(0, 2)) {
    const key = normalizeConditionKey(pred.disease);
    for (const q of hints[key] ?? []) {
      if (used.has(q)) continue;
      out.push(`Are you also noticing ${q}? (helps differentiate ${pred.disease})`);
      if (out.length >= 3) return out;
    }
  }
  if (out.length === 0 && recognizedSymptoms.length <= 2) {
    out.push("How many days have these symptoms lasted, and are they getting worse?");
  }
  return out;
}

export function buildPreVisitBrief(params: {
  patientName: string;
  plan: CarePlan;
  latestSymptoms?: string[];
  latestSeverity?: string;
  checkIns: DailyCheckIn[];
  cautions: string[];
}): string {
  const lines = [
    `MED-PREDICT PRE-VISIT WELL-BEING BRIEF (Educational Summary)`,
    `Patient: ${params.patientName}`,
    `Focus Area: ${params.plan.title}`,
    "",
  ];
  if (params.latestSymptoms?.length) {
    lines.push(
      `Latest Symptom Check (${params.latestSeverity ?? "mild"}): ${params.latestSymptoms.join(", ")}`
    );
  }
  if (params.cautions.length) {
    lines.push("", "Profile Considerations:");
    params.cautions.forEach((c) => lines.push(`- ${c}`));
  }
  if (params.checkIns.length) {
    lines.push("", "Recent Daily Check-Ins:");
    params.checkIns.slice(-5).forEach((c) => {
      lines.push(
        `- ${c.date}: Discomfort ${c.discomfort}/10, Energy ${c.energy}/10, Hydration ${c.hydrationGlasses} glasses, Sleep ${c.sleepHours}h${c.temperatureF ? `, Temp ${c.temperatureF}°F` : ""}${c.note ? ` — "${c.note}"` : ""}`
      );
    });
  }
  if (params.plan.doctorQuestions.length) {
    lines.push("", "Questions for the Doctor:");
    params.plan.doctorQuestions.forEach((q) => lines.push(`- ${q}`));
  }
  lines.push(
    "",
    "Note: Informational self-tracking summary only. Not a medical diagnosis."
  );
  return lines.join("\n");
}
