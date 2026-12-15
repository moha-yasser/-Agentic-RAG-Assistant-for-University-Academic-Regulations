"""Clean the course list extracted from the college's "Core And Elective Course List" (AI program).

Input : raw_course_list.csv  — code, title, plan semester, prerequisites as transcribed from the PDF.
         Only catalog columns were kept: grades, terms taken, GPA history, student name and ID
         were NOT transcribed (personal data, out of scope).
Output: courses.json         — same schema as data/sample/courses.json.

Cleaning steps: fix PDF artifacts ("EBA1204|", double spaces), expand abbreviations
("comp.", "op. sys.", "soft. test.", "tr."), repair titles truncated by the PDF column width,
fix OCR typos ("al" -> "AI"), title-case, add Arabic names, derive category / level.

Usage:  python data/university/clean_courses.py
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

TRUNCATED = {  # the PDF cuts titles at ~40 characters
    "reinforcement learning and decision maki": "reinforcement learning and decision making",
    "evolutionary algorithms and swarm intell": "evolutionary algorithms and swarm intelligence",
    "generative models and adversarial networ": "generative models and adversarial networks",
    "mathematical foundations for al": "mathematical foundations for ai",
    "professional training in data scienceiii": "professional training in data science iii",
}
ABBREV = [(r"\bcomp\.", "computing"), (r"\bop\. sys\.", "operating systems"), (r"\bsoft\. test\.", "software testing"),
          (r"\bprof\. training\b", "professional training"), (r"\bprofessional tr\.", "professional training")]
SMALL = {"and", "in", "of", "for", "&"}
UPPER = {"ai", "ict", "gis", "erp", "iot", "ii", "iii", "i", "(xai)", "(nlg)"}

AR = {
    "UNR1404": "اللغة الفرنسية", "UNR1601": "التغير المناخي وإدارة المياه", "UNR2505": "مقدمة في السينما",
    "UNR2603": "العلوم والتكنولوجيا البيئية", "UNR1402": "اللغة العربية", "UNR2604": "السلامة وتقييم المخاطر",
    "UNR1502": "تاريخ الفن المصري", "CCS1101": "مقدمة في الحوسبة", "CIS1000": "مقدمة في نظم المعلومات",
    "UNR1501": "تذوق الفن", "UNR2504": "مقدمة في التصوير", "UNR1503": "الموسيقى والحضارة",
    "GLA0001": "اللغة الإنجليزية التأهيلية", "UNR1103": "مهارات تكنولوجيا المعلومات", "UNR1602": "التنمية المستدامة",
    "EBA1203": "التفاضل والتكامل 1", "UNR1102": "الإبداع والابتكار", "UNR1302": "أساسيات إدارة الأعمال",
    "UNR1405": "اللغة الألمانية", "UNR1406": "اللغة الإسبانية", "EBA1110": "الفيزياء",
    "UNR1403": "الإنجليزية الأكاديمية", "EBA1300": "الكيمياء الحيوية", "CNC1401": "مهارات ريادة الأعمال",
    "EBA1107": "فيزياء الكم", "EBA1204": "التفاضل والتكامل 2", "UNR2101": "مهارات الاتصال والعرض",
    "CCS1001": "الهياكل المتقطعة", "CCS1302": "حل المشكلات والبرمجة", "EBA1106": "فيزياء متقدمة",
    "UNR1407": "الكتابة الأكاديمية", "CCS2201": "مقدمة في الشبكات", "CCS2303": "البرمجة الشيئية",
    "CCS2102": "تصميم المنطق الرقمي", "CIS2101": "نظم قواعد البيانات", "EBA2204": "الجبر الخطي",
    "EBA2203": "الاحتمالات والإحصاء", "CCS2103": "مقدمة في معمارية الحاسب", "CCY2001": "مقدمة في الأمن السيبراني",
    "CCS2401": "هياكل البيانات والخوارزميات", "CCS2304": "تطبيقات برمجة متقدمة", "CCS2305": "برمجة الويب",
    "CSE2001": "مقدمة في هندسة البرمجيات", "EBA3201": "إحصاء متقدم", "CAI3401": "أساسيات الروبوتات",
    "CCS3203": "نظم التشغيل", "CAI3002": "الأسس الرياضية للذكاء الاصطناعي", "CAI3101": "مقدمة في الذكاء الاصطناعي",
    "CAI3103": "التعلم العميق", "CAI3105": "ذكاء اصطناعي متقدم", "CCS3403": "خوارزميات الحوسبة",
    "CAI3701": "مقدمة في تحليل البيانات", "CCS4004": "تقنيات الأمثلية", "CAI4901": "مشروع التخرج 1",
    "CAI4201": "معالجة اللغات الطبيعية", "CAI4602": "أخلاقيات الذكاء الاصطناعي والمجتمع",
    "CAI4107": "التعلم المعزز واتخاذ القرار", "CCS4210": "الحوسبة عالية الأداء",
    "CAI4703": "الخوارزميات التطورية وذكاء السرب", "CAI4106": "الذكاء الاصطناعي القابل للتفسير",
    "CAI4202": "توليد اللغات الطبيعية", "CAI4108": "النماذج التوليدية والشبكات التنافسية", "CAI4109": "التعلم الاتحادي",
    "CAI4702": "تكامل إنترنت الأشياء والذكاء الاصطناعي", "CCS4505": "معالجة الصور الرقمية",
    "CCY4303": "الذكاء الاصطناعي في الأمن السيبراني", "CAI4501": "التفاعل بين الإنسان والروبوت",
    "CAI4406": "نظرية الألعاب والذكاء الاصطناعي", "CAI4704": "الذكاء الاصطناعي في المعلوماتية الحيوية",
    "CAI4701": "الذكاء الاصطناعي في الرعاية الصحية", "CIS4103": "تحليل البيانات الضخمة", "CIT4000": "التدريب العملي",
    "CAI4902": "مشروع التخرج 2", "CCS4204": "أمن نظم الحاسب", "CAI4301": "الرؤية بالحاسب",
}
TRAINING_AR = {"cloud computing": "الحوسبة السحابية", "multimedia": "الوسائط المتعددة", "cybersecurity": "الأمن السيبراني",
               "ai": "الذكاء الاصطناعي", "data science": "علم البيانات", "gis": "نظم المعلومات الجغرافية",
               "networking": "الشبكات", "programming": "البرمجة", "operating systems": "نظم التشغيل", "erp": "تخطيط موارد المؤسسات",
               "database": "قواعد البيانات", "software testing": "اختبار البرمجيات", "mobile app programming": "برمجة تطبيقات الموبايل"}
CATEGORY = {"UNR": "university", "GLA": "university", "EBA": "basic_science", "CNC": "faculty", "CCS": "computing",
            "CIS": "computing", "CSE": "computing", "CCY": "computing", "CAI": "ai", "CIT": "professional_training"}
# Credit-hour thresholds come from the (sample) bylaw articles 14-15 — verify against the real bylaw.
MIN_HOURS = {"CAI4901": 96, "CIT4000": 68}


def clean_title(raw: str) -> str:
    t = re.sub(r"\s+", " ", raw).strip().lower()
    t = TRUNCATED.get(t, t)
    for pat, rep in ABBREV:
        t = re.sub(pat, rep, t)
    words = t.split()
    return " ".join(w.upper() if w in UPPER else w if (i and w in SMALL) else w.capitalize() for i, w in enumerate(words))


def arabic(code: str, title: str) -> str:
    if code in AR:
        return AR[code]
    m = re.match(r"professional training in (.+?)(?: (i{1,3}))?$", title.lower())
    if m:
        roman = {"i": "1", "ii": "2", "iii": "3"}.get(m.group(2) or "", "")
        return f"تدريب مهني في {TRAINING_AR.get(m.group(1), m.group(1))} {roman}".strip()
    raise KeyError(f"no Arabic name for {code} {title}")


def main():
    rows = list(csv.DictReader(open(HERE / "raw_course_list.csv", encoding="utf-8")))
    codes = {r["code"] for r in rows}
    courses = []
    for r in rows:
        prereq = [p for p in re.findall(r"[A-Z]{3}\d{4}", r["prerequisites"])]
        unknown = set(prereq) - codes
        assert not unknown, f"{r['code']}: unknown prerequisite {unknown}"
        title = clean_title(r["title"])
        sem = int(r["plan_semester"])
        courses.append({
            "code": r["code"], "name_en": title, "name_ar": arabic(r["code"], title),
            "credits": None,  # not printed in the course list PDF
            "level": (sem + 1) // 2, "plan_semester": sem, "category": CATEGORY[r["code"][:3]],
            "programs": ["AI"], "prerequisites": prereq, "min_credit_hours": MIN_HOURS.get(r["code"], 0),
            "description_en": f"{title} — plan semester {sem}, AI program.",
            "description_ar": f"{arabic(r['code'], title)} — الفصل {sem} في الخطة، برنامج الذكاء الاصطناعي.",
        })
    assert len(codes) == len(rows), "duplicate course codes"
    (HERE / "courses.json").write_text(json.dumps(courses, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(courses)} courses -> {HERE / 'courses.json'}")


if __name__ == "__main__":
    main()
