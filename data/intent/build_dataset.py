"""Build the intent-classification training set (Arabic / English / code-switched / Franco).

Templates x slot values -> data/intent/train.csv. The held-out test set
(data/intent/test.csv) is hand-written separately with different phrasing,
so the reported accuracy is not inflated by template overlap.

Usage:  python data/intent/build_dataset.py
"""
import csv
import json
import random
from pathlib import Path

random.seed(13)
HERE = Path(__file__).parent
COURSES = json.loads((HERE.parent / "university" / "courses.json").read_text(encoding="utf-8"))
COURSE_REFS = [c["code"] for c in COURSES] + [c["name_en"] for c in COURSES] + [c["name_ar"] for c in COURSES] \
    + [c["code"].lower() for c in COURSES] + [c["code"][:3].lower() + " " + c["code"][3:] for c in COURSES]

TOPICS_EN = ["the attendance policy", "academic probation", "the maximum credit load", "withdrawal from a course",
             "the grading scale", "how GPA is calculated", "graduation requirements", "field training",
             "the graduation project", "repeating a failed course", "the incomplete grade", "transfer credits",
             "postponing my studies", "the maximum study period", "honors", "make-up exams", "summer semester load",
             "program selection", "student levels", "plagiarism rules", "petitions", "add and drop"]
TOPICS_AR = ["الغياب", "الإنذار الأكاديمي", "أقصى عدد ساعات", "الانسحاب من مادة", "نظام التقديرات", "حساب المعدل التراكمي",
             "شروط التخرج", "التدريب الميداني", "مشروع التخرج", "إعادة المادة", "التقدير غير المكتمل", "معادلة المواد",
             "وقف القيد", "أقصى مدة للدراسة", "مرتبة الشرف", "الامتحان التكميلي", "ساعات الصيفي", "اختيار التخصص",
             "المستويات", "الغش", "الالتماسات", "الحذف والإضافة"]

T = {
    "regulation": [
        "What does the bylaw say about {te}?", "Explain {te}.", "What are the rules for {te}?",
        "ايه قواعد {ta} في اللائحة؟", "اللائحة بتقول ايه عن {ta}؟", "ممكن تشرحلي {ta}؟", "ما هي شروط {ta}؟",
        "عايز اعرف نظام {ta}", "ايه هو ال {te} عندنا؟", "explain {ta} please", "{te} rules?",
        "how many credit hours is {course}?", "what is {course} about?", "ايه محتوى مادة {course}؟",
        "{course} كام ساعة؟", "what are the prerequisites of {course}?", "ايه ال prerequisites بتاعة {course}؟",
        "eh el prerequisites bta3et {course}?", "how many hours do I need to graduate?", "كام ساعة عشان اتخرج؟",
        "what GPA do I need to avoid probation?", "lw 8ebt aktar men 25% eh elly by7sal?", "ايه اللي يحصل لو غبت كتير؟",
        "What is the minimum passing grade?", "اقل تقدير للنجاح كام؟", "can a student on probation register 15 hours?",
        "ينفع الطالب المنذر ياخد 18 ساعة؟", "when is the last week to withdraw?", "اخر ميعاد للانسحاب امتى؟",
        "what's the difference between W and FA?", "الفرق بين W و FA ايه؟", "how is the final exam weighted?",
        "el final b kam men el daraga?", "what is needed to join the AI program?", "شروط دخول قسم الذكاء الاصطناعي ايه؟",
        "y3ni eh grade W?", "a2sa 3adad sa3at fel term kam?", "eh 7ekayet el I grade?",
        "el ghyab kam fel mya?", "lw ra7 3alaya el final a3mel eh?",
    ],
    "eligibility": [
        "Can I register {course}?", "can I take {course} next semester?", "am I eligible for {course}?",
        "ينفع اسجل {course}؟", "اقدر اسجل {course} الترم الجاي؟", "مسموحلي اخد {course}؟", "هل يمكنني التسجيل في {course}؟",
        "a2dar asagel {course}?", "ynfa3 akhod {course} el term da?", "I passed {course2}, can I register {course}?",
        "خلصت {course2} ينفع اخد {course}؟", "what do I still need before I can take {course}?",
        "ناقصني ايه عشان اسجل {course}؟", "is {course} open for me?", "{course} متاحة ليا؟",
        "can I enroll in {course} this term?", "ana 5alast {course2}, a2dar akhod {course}?",
        "do I meet the prerequisites for {course}?", "انا مستوفي متطلبات {course}؟", "check if I can register {course}",
    ],
    "advisor_email": [
        "Draft an email to my advisor about {course}.", "write an email to my academic advisor asking about {te}",
        "اكتبلي ايميل للمرشد الأكاديمي", "اكتب ايميل للدكتور المرشد بخصوص {course}", "ابعت ايميل للمرشد عن {ta}",
        "send my advisor an email requesting a prerequisite waiver for {course}", "عايز ابعت التماس للمرشد عن {ta}",
        "draft a petition to my advisor for {te}", "ektebly email lel advisor", "ممكن تكتب رسالة للمرشد الأكاديمي؟",
        "please write a mail to my advisor to ask about overload", "صيغلي ايميل للادفايزر بخصوص {course}",
        "compose an email to the academic advisor about {course}", "اكتب رسالة رسمية للمرشد بخصوص {ta}",
        "help me email my advisor about {te}", "ابعتلي draft ايميل للمرشد",
    ],
    "general": [
        "hi", "hello", "thanks!", "thank you so much", "اهلا", "السلام عليكم", "شكرا ليك", "متشكر جدا", "who are you?",
        "انت مين؟", "what can you do?", "تقدر تساعدني في ايه؟", "how do I study better for finals?", "ازاي اذاكر كويس؟",
        "good morning", "صباح الخير", "any tips to manage my time this semester?", "ezayak", "3amel eh", "you're helpful",
        "how should I prepare for the graduation project in general?", "نصيحة عامة للترم الأول؟", "bye", "مع السلامة",
    ],
    "out_of_scope": [
        "what's the weather today?", "الجو عامل ايه النهارده؟", "who won the match yesterday?", "مين كسب الماتش امبارح؟",
        "give me a recipe for koshari", "ازاي اعمل كشري؟", "write me a python function to sort a list",
        "اكتبلي كود بايثون يعمل sort", "what is the capital of France?", "ايه عاصمة فرنسا؟", "recommend a movie",
        "رشحلي فيلم حلو", "what's the price of bitcoin?", "سعر الدولار كام؟", "tell me a joke", "قولي نكتة",
        "how do I fix my car?", "who is the president of the USA?", "translate this sentence to French",
        "ektebly she3r", "what is the best phone to buy?", "ازاي اخس؟", "explain quantum physics", "book me a flight",
    ],
}


def fill(t: str) -> str:
    i = random.randrange(len(TOPICS_EN))
    return t.format(te=TOPICS_EN[i], ta=TOPICS_AR[i], course=random.choice(COURSE_REFS), course2=random.choice(COURSE_REFS))


def main():
    rows = set()
    for label, templates in T.items():
        for t in templates:
            n = 1 if "{" not in t else 6  # slot templates get several fillings (imbalance -> class-weighted loss)
            for _ in range(n):
                rows.add((fill(t), label))
    rows = sorted(rows)
    random.shuffle(rows)
    with open(HERE / "train.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    counts = {k: sum(1 for _, l in rows if l == k) for k in T}
    print(f"wrote {len(rows)} rows -> {HERE / 'train.csv'} {counts}")


if __name__ == "__main__":
    main()
