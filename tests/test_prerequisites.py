from arag.text import find_course_codes, normalize_ar
from arag.tools import prerequisites as prq


def test_course_code_parsing():
    assert find_course_codes("can I take cai 3103 or CCS-2401?") == ["CAI3103", "CCS2401"]


def test_resolve_course_by_arabic_and_english_name():
    assert prq.resolve_courses("ينفع اسجل التعلم العميق؟") == ["CAI3103"]
    assert prq.resolve_courses("can I register Data Structures and Algorithms") == ["CCS2401"]


def test_resolve_program():
    assert prq.resolve_program("انا في برنامج الذكاء الاصطناعي") == "AI"
    assert prq.resolve_program("I am in AI") == "AI"
    assert prq.resolve_program("what is this course") is None  # "is" must not match a program code


def test_missing_prerequisites_and_study_path():
    r = prq.check("CAI3103", "AI", ["CCS1101", "CCS1302"])
    assert not r["eligible"]
    assert r["missing_prerequisites"] == ["CAI3101"]
    # valid order: every course appears after its own prerequisites
    path = r["study_path"]
    assert path[-1] == "CAI3101" and path.index("CCS2303") < path.index("CCS2401")


def test_eligible():
    r = prq.check("CCS2401", "AI", ["CCS1101", "CCS1302", "CCS2303"])
    assert r["eligible"] and r["missing_prerequisites"] == []


def test_program_restriction_and_credit_hours():
    assert not prq.check("CCS2401", "CS", ["CCS2303"])["eligible"]  # catalog is AI-only
    gp = prq.check("CAI4901", "AI", ["CCS1101"], completed_hours=90)
    assert not gp["eligible"] and "96" in " ".join(gp["reasons"])


def test_catalog_has_no_personal_data():
    keys = {k for c in prq.courses().values() for k in c}
    assert not keys & {"grade", "gr", "term", "student", "gpa"}


def test_arabic_normalization():
    assert normalize_ar("الإنذار") == normalize_ar("الانذار")


def test_names_not_codes():
    r = prq.check("CAI3103", "AI", ["CCS1101", "CCS1302"])
    assert r["missing_prerequisite_names"] == [prq.name("CAI3101")]
    assert "CAI3101" not in " ".join(r["reasons"]) and "/" in prq.name("CAI3101")
