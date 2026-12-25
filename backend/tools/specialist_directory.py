"""Demo Chennai specialist directory mapped to all 41 model diseases.

NOTE: All doctor names, phone numbers, and clinics below are FICTIONAL DEMO
ENTRIES created solely for academic project presentation. Map links point to
general Chennai neighborhoods rather than private clinics.
"""

from urllib.parse import quote_plus

DEMO_DISCLAIMER = (
    "Demo specialist profiles and phone numbers are fictional entries for "
    "academic showcase only."
)

# 11 core demo specialists covering all 41 diseases in models/xgb_disease_model.joblib
SPECIALISTS: dict[str, dict] = {
    "cardiologist": {
        "id": "doc-cardio",
        "name": "Dr. Arjun Krishnan",
        "specialty": "Cardiologist",
        "qualification": "MBBS, MD, DM (Cardiology)",
        "experience_years": 18,
        "clinic": "Chennai Heart & Vascular Centre (Demo)",
        "area": "Greams Road, Chennai",
        "phone": "+91 44 0000 1001",
        "timings": "Mon–Sat · 9:30 AM – 2:00 PM",
        "rating": 4.9,
        "lat": 13.0604,
        "lng": 80.2518,
        "photo": "/doctors/cardiologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Cardiologist Greams Road Chennai")
        ),
        "is_demo": True,
    },
    "neurologist": {
        "id": "doc-neuro",
        "name": "Dr. Meenakshi Sundaram",
        "specialty": "Neurologist",
        "qualification": "MBBS, MD, DM (Neurology)",
        "experience_years": 15,
        "clinic": "Metro Neuro Care Clinic (Demo)",
        "area": "Alwarpet, Chennai",
        "phone": "+91 44 0000 1002",
        "timings": "Mon–Fri · 10:00 AM – 4:30 PM",
        "rating": 4.8,
        "lat": 13.0339,
        "lng": 80.2535,
        "photo": "/doctors/neurologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Neurologist Alwarpet Chennai")
        ),
        "is_demo": True,
    },
    "pulmonologist": {
        "id": "doc-pulmo",
        "name": "Dr. Karthik Ramanathan",
        "specialty": "Pulmonologist",
        "qualification": "MBBS, MD (Respiratory Medicine)",
        "experience_years": 20,
        "clinic": "BreatheWell Lung Institute (Demo)",
        "area": "Adyar, Chennai",
        "phone": "+91 44 0000 1003",
        "timings": "Mon–Sat · 11:00 AM – 5:00 PM",
        "rating": 4.9,
        "lat": 13.0012,
        "lng": 80.2565,
        "photo": "/doctors/pulmonologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Pulmonologist Adyar Chennai")
        ),
        "is_demo": True,
    },
    "gastroenterologist": {
        "id": "doc-gastro",
        "name": "Dr. Vikram Narayanan",
        "specialty": "Gastroenterologist & Hepatologist",
        "qualification": "MBBS, MD, DM (Gastroenterology)",
        "experience_years": 16,
        "clinic": "South Coast Liver & Gastro Centre (Demo)",
        "area": "Nungambakkam, Chennai",
        "phone": "+91 44 0000 1004",
        "timings": "Mon–Sat · 9:00 AM – 3:00 PM",
        "rating": 4.8,
        "lat": 13.0569,
        "lng": 80.2425,
        "photo": "/doctors/gastroenterologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Gastroenterologist Nungambakkam Chennai")
        ),
        "is_demo": True,
    },
    "endocrinologist": {
        "id": "doc-endo",
        "name": "Dr. Priya Subramanian",
        "specialty": "Endocrinologist",
        "qualification": "MBBS, MD, DM (Endocrinology)",
        "experience_years": 13,
        "clinic": "Bayview Diabetes & Thyroid Clinic (Demo)",
        "area": "Anna Nagar, Chennai",
        "phone": "+91 44 0000 1005",
        "timings": "Mon–Sat · 10:30 AM – 5:30 PM",
        "rating": 4.8,
        "lat": 13.085,
        "lng": 80.2101,
        "photo": "/doctors/endocrinologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Endocrinologist Anna Nagar Chennai")
        ),
        "is_demo": True,
    },
    "dermatologist": {
        "id": "doc-derm",
        "name": "Dr. Ananya Venkatesh",
        "specialty": "Dermatologist",
        "qualification": "MBBS, MD (Dermatology)",
        "experience_years": 11,
        "clinic": "ClearSkin Medical Dermatology (Demo)",
        "area": "T. Nagar, Chennai",
        "phone": "+91 44 0000 1006",
        "timings": "Tue–Sun · 10:00 AM – 6:00 PM",
        "rating": 4.9,
        "lat": 13.0418,
        "lng": 80.2341,
        "photo": "/doctors/dermatologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Dermatologist T Nagar Chennai")
        ),
        "is_demo": True,
    },
    "orthopedist": {
        "id": "doc-ortho",
        "name": "Dr. Siddharth Rajagopal",
        "specialty": "Orthopedist & Rheumatologist",
        "qualification": "MBBS, MS (Ortho), Fellowship (Joint Care)",
        "experience_years": 17,
        "clinic": "Marina Bone & Joint Centre (Demo)",
        "area": "Vadapalani, Chennai",
        "phone": "+91 44 0000 1007",
        "timings": "Mon–Sat · 9:30 AM – 4:00 PM",
        "rating": 4.7,
        "lat": 13.05,
        "lng": 80.2121,
        "photo": "/doctors/orthopedist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Orthopedist Vadapalani Chennai")
        ),
        "is_demo": True,
    },
    "urologist": {
        "id": "doc-uro",
        "name": "Dr. Rajeshwar Balasubramanian",
        "specialty": "Urologist",
        "qualification": "MBBS, MS, MCh (Urology)",
        "experience_years": 14,
        "clinic": "Harbour Urology Clinic (Demo)",
        "area": "Mylapore, Chennai",
        "phone": "+91 44 0000 1008",
        "timings": "Mon–Fri · 11:00 AM – 6:00 PM",
        "rating": 4.8,
        "lat": 13.0368,
        "lng": 80.2676,
        "photo": "/doctors/urologist.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Urologist Mylapore Chennai")
        ),
        "is_demo": True,
    },
    "infectious_disease": {
        "id": "doc-id",
        "name": "Dr. Divya Raghavan",
        "specialty": "Infectious Disease Specialist",
        "qualification": "MBBS, MD, FNB (Infectious Diseases)",
        "experience_years": 12,
        "clinic": "Coromandel Infectious Care (Demo)",
        "area": "Guindy, Chennai",
        "phone": "+91 44 0000 1009",
        "timings": "Mon–Sat · 9:00 AM – 3:30 PM",
        "rating": 4.9,
        "lat": 13.0067,
        "lng": 80.2206,
        "photo": "/doctors/infectious_disease.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Infectious Disease Specialist Guindy Chennai")
        ),
        "is_demo": True,
    },
    "vascular_surgeon": {
        "id": "doc-vasc",
        "name": "Dr. Naveen Natarajan",
        "specialty": "Vascular Surgeon",
        "qualification": "MBBS, MS, MCh (Vascular Surgery)",
        "experience_years": 16,
        "clinic": "Chennai Vein & Vascular Care (Demo)",
        "area": "Velachery, Chennai",
        "phone": "+91 44 0000 1010",
        "timings": "Mon–Fri · 10:00 AM – 4:00 PM",
        "rating": 4.8,
        "lat": 12.9815,
        "lng": 80.218,
        "photo": "/doctors/vascular_surgeon.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("Vascular Surgeon Velachery Chennai")
        ),
        "is_demo": True,
    },
    "general_physician": {
        "id": "doc-gp",
        "name": "Dr. Kavitha Mohan",
        "specialty": "General Physician",
        "qualification": "MBBS, MD (Internal Medicine)",
        "experience_years": 10,
        "clinic": "East Coast Family Health Clinic (Demo)",
        "area": "Porur, Chennai",
        "phone": "+91 44 0000 1011",
        "timings": "Mon–Sun · 8:30 AM – 6:30 PM",
        "rating": 4.8,
        "lat": 13.0382,
        "lng": 80.1565,
        "photo": "/doctors/general_physician.jpg",
        "map_url": (
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus("General Physician Porur Chennai")
        ),
        "is_demo": True,
    },
}


# Exact normalized mapping for all 41 diseases in models/xgb_disease_model.joblib
DISEASE_TO_SPECIALTY_KEY: dict[str, str] = {
    "(vertigo) paroymsal positional vertigo": "neurologist",
    "aids": "infectious_disease",
    "acne": "dermatologist",
    "alcoholic hepatitis": "gastroenterologist",
    "allergy": "dermatologist",
    "arthritis": "orthopedist",
    "bronchial asthma": "pulmonologist",
    "cervical spondylosis": "orthopedist",
    "chicken pox": "infectious_disease",
    "chronic cholestasis": "gastroenterologist",
    "common cold": "general_physician",
    "dengue": "infectious_disease",
    "diabetes": "endocrinologist",
    "dimorphic hemmorhoids(piles)": "gastroenterologist",
    "drug reaction": "dermatologist",
    "fungal infection": "dermatologist",
    "gerd": "gastroenterologist",
    "gastroenteritis": "gastroenterologist",
    "heart attack": "cardiologist",
    "hepatitis a": "gastroenterologist",
    "hepatitis b": "gastroenterologist",
    "hepatitis c": "gastroenterologist",
    "hepatitis d": "gastroenterologist",
    "hepatitis e": "gastroenterologist",
    "hypertension": "cardiologist",
    "hyperthyroidism": "endocrinologist",
    "hypoglycemia": "endocrinologist",
    "hypothyroidism": "endocrinologist",
    "impetigo": "dermatologist",
    "jaundice": "gastroenterologist",
    "malaria": "infectious_disease",
    "migraine": "neurologist",
    "osteoarthristis": "orthopedist",
    "paralysis (brain hemorrhage)": "neurologist",
    "peptic ulcer diseae": "gastroenterologist",
    "pneumonia": "pulmonologist",
    "psoriasis": "dermatologist",
    "tuberculosis": "pulmonologist",
    "typhoid": "infectious_disease",
    "urinary tract infection": "urologist",
    "varicose veins": "vascular_surgeon",
}


def _norm(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def get_specialist_for_disease(disease: str) -> dict:
    """Return the matched demo Chennai specialist dict for a disease label."""
    key = DISEASE_TO_SPECIALTY_KEY.get(_norm(disease), "general_physician")
    doc = dict(SPECIALISTS[key])
    doc["matched_disease"] = disease
    return doc


def get_recommended_doctors(diseases: list[str], limit: int = 3) -> list[dict]:
    """Return deduplicated demo specialists matching the top predicted diseases."""
    seen: set[str] = set()
    results: list[dict] = []
    for disease in diseases:
        key = DISEASE_TO_SPECIALTY_KEY.get(_norm(disease), "general_physician")
        if key in seen:
            continue
        seen.add(key)
        doc = dict(SPECIALISTS[key])
        doc["matched_disease"] = disease
        results.append(doc)
        if len(results) >= limit:
            break
    if not results:
        results.append(dict(SPECIALISTS["general_physician"]))
    return results


def list_all_specialists() -> list[dict]:
    """Return all 11 demo specialists with the diseases each covers."""
    reverse_map: dict[str, list[str]] = {k: [] for k in SPECIALISTS}
    for disease, spec_key in DISEASE_TO_SPECIALTY_KEY.items():
        reverse_map[spec_key].append(disease.title())

    output: list[dict] = []
    for key, doc in SPECIALISTS.items():
        entry = dict(doc)
        entry["conditions_covered"] = sorted(reverse_map.get(key, []))
        output.append(entry)
    return output
