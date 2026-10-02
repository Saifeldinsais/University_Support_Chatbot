"""Measure how often retrieval returns the right document."""

import json

from rag.retriever import ROOT, retrieve

RESULTS_PATH = ROOT / "results" / "retrieval_eval.json"

# used while tuning retrieval
TUNING_QUESTIONS = [
    ('How many marks do I lose for a late submission?',
     ['late_submission_policy.md']),
    ('Can I submit the project late?',
     ['late_submission_policy.md', 'project_guide.md']),
    ('Is there a grace period for assignment 2?',
     ['late_submission_policy.md']),
    ('Are weekends counted in the late penalty?',
     ['late_submission_policy.md']),
    ('I was sick, can I get more time for assignment 1?',
     ['extension_and_makeup_policy.md']),
    ('The LMS was down last night, can I get an extension?',
     ['extension_and_makeup_policy.md']),
    ('I missed the CSE321 midterm, is there a makeup exam?',
     ['extension_and_makeup_policy.md', 'exam_rules.md']),
    ('I cannot upload my assignment',
     ['LMS_troubleshooting.md']),
    ('The upload keeps failing for assignment 2',
     ['LMS_troubleshooting.md']),
    ('My zip file is too large to upload',
     ['LMS_troubleshooting.md', 'assignment_submission_guide.md']),
    ('The LMS gives error 403',
     ['LMS_troubleshooting.md']),
    ('I get error 404 when I open the lecture 5 slides',
     ['LMS_troubleshooting.md']),
    ('The submit button is greyed out for assignment 3',
     ['LMS_troubleshooting.md']),
    ('I submitted assignment 1 but it shows as not submitted',
     ['LMS_troubleshooting.md']),
    ('The lecture 8 recording has no sound',
     ['LMS_troubleshooting.md']),
    ('I forgot my LMS password',
     ['LMS_account_and_login.md']),
    ('The LMS says my account is locked',
     ['LMS_account_and_login.md']),
    ('CSE322 is not showing in my course list',
     ['LMS_account_and_login.md', 'LMS_troubleshooting.md']),
    ('What file formats does the upload accept?',
     ['assignment_submission_guide.md', 'LMS_troubleshooting.md']),
    ('I uploaded the wrong file, how do I replace it?',
     ['assignment_submission_guide.md', 'LMS_troubleshooting.md']),
    ('How much is the final exam worth in CSE321?',
     ['CSE321_grading_policy.md']),
    ('What is the grading breakdown for CSE322?',
     ['CSE322_grading_policy.md']),
    ('How much does the project count in CSE323?',
     ['CSE323_grading_policy.md', 'project_guide.md']),
    ('Can I request a regrade for the midterm?',
     ['regrade_policy.md']),
    ('What letter grade is 78 percent?',
     ['grading_scale.md']),
    ('What is the passing grade for CSE322?',
     ['CSE322_grading_policy.md', 'grading_scale.md']),
    ('Is there a curve in CSE321?',
     ['CSE321_grading_policy.md', 'grading_scale.md']),
    ('Who teaches CSE321?',
     ['CSE321_syllabus.md', 'contacts_and_office_hours.md']),
    ('What are the prerequisites for CSE323?',
     ['CSE323_syllabus.md', 'registration_and_enrollment.md']),
    ('When are office hours for CSE322?',
     ['CSE322_syllabus.md', 'contacts_and_office_hours.md']),
    ('Where is the CSE322 lecture held?',
     ['CSE322_syllabus.md']),
    ('What programming language do we use in CSE321?',
     ['CSE321_syllabus.md', 'course_faq.md']),
    ('What is the textbook for CSE323?',
     ['CSE323_materials.md']),
    ('What chapters should I read for the CSE322 midterm?',
     ['CSE322_materials.md']),
    ('Where are the lecture slides for CSE321?',
     ['CSE321_materials.md']),
    ('Are the CSE323 lectures recorded?',
     ['CSE323_materials.md']),
    ('Are there past exams I can practice with in CSE322?',
     ['CSE322_materials.md']),
    ('What is the plagiarism policy?',
     ['academic_integrity_policy.md']),
    ('Is attendance mandatory in CSE321?',
     ['attendance_and_classroom_policy.md']),
    ('How do I withdraw from CSE322?',
     ['registration_and_enrollment.md']),
    ('Can I take CSE321 and CSE323 together?',
     ['registration_and_enrollment.md', 'CSE323_syllabus.md', 'CSE321_syllabus.md']),
    ('What can you help me with?',
     ['course_faq.md']),
    ('Is there a formula sheet for the exam?',
     ['exam_rules.md', 'CSE321_materials.md', 'CSE322_materials.md', 'CSE323_materials.md']),
    ('How are group project marks divided between members?',
     ['project_guide.md', 'CSE321_grading_policy.md', 'CSE322_grading_policy.md', 'CSE323_grading_policy.md']),
]

TUNING_QUESTIONS += [
    ("CSE322 extension policy assignment 3", ["extension_and_makeup_policy.md"]),
    ("CSE321 late penalty", ["late_submission_policy.md"]),
    ("regrade request CSE323 midterm", ["regrade_policy.md"]),
    ("CSE322 late extension policy", ["extension_and_makeup_policy.md", "late_submission_policy.md"]),
    ("CSE321 upload fails", ["LMS_troubleshooting.md"]),
    ("how to request an extension in CSE323", ["extension_and_makeup_policy.md"]),
    ("CSE322 makeup exam", ["extension_and_makeup_policy.md", "exam_rules.md"]),
    ("CSE323 plagiarism policy", ["academic_integrity_policy.md"]),
]

# held out: scored once, never tuned on
HELD_OUT_QUESTIONS = [
    ('If I hand in my homework two days after the deadline, what happens to my mark?',
     ['late_submission_policy.md']),
    ('What time on the due date does the submission close?',
     ['late_submission_policy.md', 'assignment_submission_guide.md']),
    ('My grandmother passed away, can the deadline be moved for me?',
     ['extension_and_makeup_policy.md']),
    ('Who decides whether I get extra days for the CSE322 project?',
     ['extension_and_makeup_policy.md']),
    ('I think the TA added up my marks wrong',
     ['regrade_policy.md']),
    ('How long after the exam do we get the midterm results?',
     ['regrade_policy.md', 'exam_rules.md']),
    ('What total do I need for a B+?',
     ['grading_scale.md']),
    ('Do labs count toward my grade in CSE323?',
     ['CSE323_grading_policy.md']),
    ('How is the CSE321 project marked?',
     ['CSE321_grading_policy.md', 'project_guide.md']),
    ('The portal shows a blank white page',
     ['LMS_troubleshooting.md']),
    ('It says bad gateway when I open the site',
     ['LMS_troubleshooting.md']),
    ('I never received the receipt email after handing in my work',
     ['LMS_troubleshooting.md', 'assignment_submission_guide.md']),
    ('The code sent to my phone for login never comes',
     ['LMS_account_and_login.md']),
    ('I typed my password wrong too many times',
     ['LMS_account_and_login.md']),
    ('Can I hand in a Word document?',
     ['assignment_submission_guide.md', 'LMS_troubleshooting.md']),
    ("Which room is Dr. Farouk's office?",
     ['CSE323_syllabus.md', 'contacts_and_office_hours.md']),
    ('Who are the TAs for CSE322?',
     ['CSE322_syllabus.md', 'contacts_and_office_hours.md']),
    ('What day is the CSE321 lecture?',
     ['CSE321_syllabus.md', 'course_faq.md']),
    ('Do we write C code in CSE321?',
     ['CSE321_syllabus.md', 'course_faq.md']),
    ('Which book chapters cover normalization in CSE322?',
     ['CSE322_materials.md']),
    ('Where do I download the lab starter code for CSE323?',
     ['CSE323_materials.md']),
    ('What topics are on the CSE321 final?',
     ['CSE321_materials.md', 'exam_rules.md']),
    ('Am I allowed to use ChatGPT for the assignments?',
     ['academic_integrity_policy.md']),
    ('What happens if I skip too many lectures?',
     ['attendance_and_classroom_policy.md']),
    ('Until when can I drop a course without it showing on my transcript?',
     ['registration_and_enrollment.md']),
    ('How many people are in a CSE323 project group?',
     ['project_guide.md', 'CSE323_syllabus.md', 'CSE323_grading_policy.md']),
    ('Can I bring a calculator to the exam?',
     ['exam_rules.md', 'CSE323_materials.md']),
    ('Who should I email about a timetable clash?',
     ['contacts_and_office_hours.md', 'registration_and_enrollment.md']),
    ('Is there a WhatsApp group for CSE321?',
     ['attendance_and_classroom_policy.md', 'course_faq.md']),
    ('Are you a real person?',
     ['course_faq.md']),
]


def score(questions):
    """Return the hit counts for one list of questions, and the misses."""
    top1 = top3 = 0
    misses = []
    for question, expected in questions:
        sources = [result["source"] for result in retrieve(question)]
        top1 += sources[0] in expected
        if any(source in expected for source in sources):
            top3 += 1
        else:
            misses.append({"question": question, "expected": expected, "retrieved": sources})
    return {
        "questions": len(questions),
        "top1_hits": top1,
        "top3_hits": top3,
        "top1_rate": top1 / len(questions),
        "top3_rate": top3 / len(questions),
        "misses": misses,
    }


def main():
    results = {
        "tuning": score(TUNING_QUESTIONS),
        "held_out": score(HELD_OUT_QUESTIONS),
    }
    for name, r in results.items():
        print(f"{name:<9} {r['questions']} questions   "
              f"top-1 {r['top1_hits']}/{r['questions']} ({r['top1_rate']:.0%})   "
              f"top-3 {r['top3_hits']}/{r['questions']} ({r['top3_rate']:.0%})")
        for miss in r["misses"]:
            print(f"   missed: {miss['question']!r} -> {miss['retrieved']}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
