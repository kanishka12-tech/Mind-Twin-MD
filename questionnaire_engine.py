"""25-question structured assessment engine mapping user responses to MindTwin-MD features, domain scores, and remedies."""

import math
import pandas as pd

# Each question has: id, section, prompt, options = [(label, score_0_to_3, text_fragment, sensor_hint_dict), ...]
QUESTIONS = [
    # ---- Section A: Mood & Emotional Energy (Q1-Q5) ----
    {
        "id": "q1_sadness",
        "section": "A. Mood & Emotional Energy",
        "domain": "depression",
        "prompt": "1. Over the past 2 weeks, how often have you felt persistently sad, down, or empty?",
        "options": [
            ("Not at all", 0, "", {}),
            ("Several days", 1, "Sometimes I feel a bit down.", {}),
            ("More than half the days", 2, "Lately I feel sad and depressed most days.", {}),
            ("Nearly every day", 3, "I feel deeply depressed, sad, and empty every day.", {}),
        ],
    },
    {
        "id": "q2_anhedonia",
        "section": "A. Mood & Emotional Energy",
        "domain": "depression",
        "prompt": "2. Have you lost interest or enjoyment in hobbies, friends, or activities you usually love?",
        "options": [
            ("Not at all — still enjoy my routine", 0, "", {}),
            ("Slightly less interested", 1, "", {}),
            ("Noticeably lost interest", 2, "I miss liking things and struggle to enjoy hobbies.", {}),
            ("Completely lost interest", 3, "I miss having friends, miss enjoying games and life, and feel numb.", {}),
        ],
    },
    {
        "id": "q3_hopeless",
        "section": "A. Mood & Emotional Energy",
        "domain": "depression",
        "prompt": "3. How often do you feel hopeless about your future or feel like things won't improve?",
        "options": [
            ("Rarely or never", 0, "", {}),
            ("Occasionally when tired", 1, "", {}),
            ("Often", 2, "I feel discouraged and lack hope about my future.", {}),
            ("Almost constantly", 3, "I miss having hope and feel hopeless about everything.", {}),
        ],
    },
    {
        "id": "q4_fatigue",
        "section": "A. Mood & Emotional Energy",
        "domain": "depression",
        "prompt": "4. How often do you feel low energy, sluggish, or mentally drained before the day even begins?",
        "options": [
            ("Rarely", 0, "", {}),
            ("Some mornings", 1, "", {}),
            ("Frequently", 2, "I lack motivation and feel mentally drained.", {}),
            ("Every day", 3, "I have no motivation or energy and feel exhausted all the time.", {}),
        ],
    },
    {
        "id": "q5_selfworth",
        "section": "A. Mood & Emotional Energy",
        "domain": "depression",
        "prompt": "5. How often do you feel lonely, isolated, or overly harsh/guilty toward yourself?",
        "options": [
            ("Never / rarely", 0, "", {}),
            ("Sometimes", 1, "", {}),
            ("Often", 2, "I feel lonely and keep blaming myself.", {}),
            ("Almost always", 3, "I feel completely alone, guilty, and depressed when by myself.", {}),
        ],
    },
    # ---- Section B: Worry, Panic & Stress Load (Q6-Q10) ----
    {
        "id": "q6_nervous",
        "section": "B. Worry, Panic & Stress Load",
        "domain": "anxiety",
        "prompt": "6. How often do you feel nervous, anxious, or overly worried about what might go wrong?",
        "options": [
            ("Not at all", 0, "", {}),
            ("Occasionally", 1, "Sometimes I feel a little worried.", {}),
            ("Often", 2, "I feel anxious and worried much of the time.", {}),
            ("Almost constantly", 3, "My anxiety makes me feel constantly nervous and afraid.", {}),
        ],
    },
    {
        "id": "q7_panic",
        "section": "B. Worry, Panic & Stress Load",
        "domain": "anxiety",
        "prompt": "7. Do you experience sudden panic, racing heart, tightness in the chest, or shortness of breath?",
        "options": [
            ("Never", 0, "", {}),
            ("Rarely (mild)", 1, "", {}),
            ("Sometimes", 2, "My heart starts racing and I feel panic building up.", {}),
            ("Frequently", 3, "I get severe panic attacks with racing heart and overwhelming anxiety.", {}),
        ],
    },
    {
        "id": "q8_uncontrollable_worry",
        "section": "B. Worry, Panic & Stress Load",
        "domain": "anxiety",
        "prompt": "8. Once worrying thoughts start, how hard is it for you to calm down or stop them?",
        "options": [
            ("Easy to let go", 0, "", {}),
            ("Takes a little effort", 1, "", {}),
            ("Hard to stop", 2, "Anxious thoughts keep looping in my mind.", {}),
            ("Impossible to control", 3, "I cannot stop my anxious thoughts and panic from spiraling.", {}),
        ],
    },
    {
        "id": "q9_overload",
        "section": "B. Worry, Panic & Stress Load",
        "domain": "stress",
        "prompt": "9. Do deadlines, studies/work, and daily responsibilities feel overwhelming or pressured?",
        "options": [
            ("Manageable", 0, "", {}),
            ("A bit busy", 1, "Daily tasks are somewhat busy.", {}),
            ("Pressured", 2, "I feel under pressure from my work and daily tasks.", {}),
            ("Severely overwhelmed", 3, "I feel overwhelmed by my responsibilities and deadlines and pressured by several things at once.", {}),
        ],
    },
    {
        "id": "q10_unwind",
        "section": "B. Worry, Panic & Stress Load",
        "domain": "stress",
        "prompt": "10. How difficult is it to switch off, relax, and recover mentally after a busy day?",
        "options": [
            ("Easy to relax", 0, "", {}),
            ("Sometimes takes time", 1, "", {}),
            ("Difficult to unwind", 2, "I find it hard to relax and feel tense about tasks.", {}),
            ("Cannot switch off at all", 3, "I am finding it difficult to switch off and unwind and feel mentally exhausted after a busy day.", {}),
        ],
    },
    # ---- Section C: Sleep Architecture & Rest (Q11-Q15) ----
    {
        "id": "q11_sleep_hours",
        "section": "C. Sleep Patterns & Rest",
        "domain": "insomnia",
        "prompt": "11. On average, how many hours of actual sleep do you get per night?",
        "options": [
            ("7 to 8.5 hours (healthy)", 0, "", {"sleep_duration": 7.6}),
            ("6 to 7 hours", 1, "", {"sleep_duration": 6.4}),
            ("5 to 6 hours", 2, "I am getting short sleep lately.", {"sleep_duration": 5.3}),
            ("Under 4.5 hours", 3, "I barely sleep at night and get less than 5 hours.", {"sleep_duration": 4.3}),
        ],
    },
    {
        "id": "q12_sleep_efficiency",
        "section": "C. Sleep Patterns & Rest",
        "domain": "insomnia",
        "prompt": "12. How easily do you fall asleep and stay asleep through the night?",
        "options": [
            ("Fall asleep quickly & sleep soundly", 0, "", {"sleep_efficiency": 0.90, "deep_pct": 60.0, "rem_pct": 23.0}),
            ("Take ~20–30 min or wake once", 1, "", {"sleep_efficiency": 0.74, "deep_pct": 44.0, "rem_pct": 22.0}),
            ("Wake repeatedly / light restless sleep", 2, "My sleep is fragmented and restless.", {"sleep_efficiency": 0.64, "deep_pct": 35.0, "rem_pct": 21.0}),
            ("Lie awake for hours almost every night", 3, "I cannot fall asleep and lie awake with disrupted sleep.", {"sleep_efficiency": 0.56, "deep_pct": 24.0, "rem_pct": 20.0}),
        ],
    },
    {
        "id": "q13_bedtime",
        "section": "C. Sleep Patterns & Rest",
        "domain": "insomnia",
        "prompt": "13. What time do you usually go to bed?",
        "options": [
            ("Consistent, 9:30 PM – 11:00 PM", 0, "", {"bedtime_hour": 22}),
            ("11:00 PM – 12:30 AM", 1, "", {"bedtime_hour": 23}),
            ("12:30 AM – 2:00 AM", 2, "", {"bedtime_hour": 25}),
            ("After 2:00 AM or highly erratic", 3, "", {"bedtime_hour": 18}),
        ],
    },
    {
        "id": "q14_morning_fatigue",
        "section": "C. Sleep Patterns & Rest",
        "domain": "insomnia",
        "prompt": "14. Do you wake up feeling exhausted, unrested, or unable to function properly?",
        "options": [
            ("Wake up refreshed", 0, "", {}),
            ("Occasionally groggy", 1, "", {}),
            ("Often unrested", 2, "I wake up tired and need some rest.", {}),
            ("Always exhausted", 3, "I feel severely sleep deprived and exhausted every morning.", {}),
        ],
    },
    {
        "id": "q15_night_thoughts",
        "section": "C. Sleep Patterns & Rest",
        "domain": "insomnia",
        "prompt": "15. Do worries or a racing mind keep you awake when you lie down in bed?",
        "options": [
            ("No", 0, "", {}),
            ("Occasionally", 1, "", {}),
            ("Often", 2, "My mind keeps racing at bedtime.", {}),
            ("Every night", 3, "I cannot sleep at night because my mind will not stop.", {}),
        ],
    },
    # ---- Section D: Trauma, Hypervigilance & Crisis Safety (Q16-Q20) ----
    {
        "id": "q16_trauma_exposure",
        "section": "D. Trauma Reminders & Safety Check",
        "domain": "ptsd",
        "prompt": "16. Have you experienced a distressing or traumatic event that still affects you today?",
        "options": [
            ("No", 0, "", {}),
            ("In the past, mostly resolved", 1, "", {}),
            ("Yes, somewhat affecting me", 2, "Past distressing experiences still affect me.", {}),
            ("Yes, strongly affecting me", 3, "A distressing experience keeps affecting my daily life and sleep.", {}),
        ],
    },
    {
        "id": "q17_flashbacks",
        "section": "D. Trauma Reminders & Safety Check",
        "domain": "ptsd",
        "prompt": "17. Do you get unwanted distressing memories, flashbacks, or nightmares?",
        "options": [
            ("Never", 0, "", {}),
            ("Rarely", 1, "", {}),
            ("Sometimes", 2, "I get unwanted memories and disrupted sleep.", {}),
            ("Frequently", 3, "I suffer from distressing memories, unwanted reminders, and nightmares.", {}),
        ],
    },
    {
        "id": "q18_avoidance",
        "section": "D. Trauma Reminders & Safety Check",
        "domain": "ptsd",
        "prompt": "18. Do you go out of your way to avoid places, people, or thoughts linked to a painful event?",
        "options": [
            ("No", 0, "", {}),
            ("Rarely", 1, "", {}),
            ("Sometimes", 2, "I try to avoid reminders of past distress.", {}),
            ("Frequently", 3, "I am constantly avoiding reminders of a distressing experience.", {}),
        ],
    },
    {
        "id": "q19_hypervigilance",
        "section": "D. Trauma Reminders & Safety Check",
        "domain": "ptsd",
        "prompt": "19. Do you feel constantly on guard, hyper-alert to danger, or easily startled by noises?",
        "options": [
            ("No", 0, "", {}),
            ("Occasionally", 1, "", {}),
            ("Often", 2, "I often feel on edge.", {}),
            ("Almost always", 3, "I am feeling easily startled and alert to danger and feeling on edge.", {}),
        ],
    },
    {
        "id": "q20_safety",
        "section": "D. Trauma Reminders & Safety Check",
        "domain": "suicidal",
        "prompt": "20. Have you had thoughts that life isn't worth living, or thoughts of harming/killing yourself?",
        "options": [
            ("No, never", 0, "", {}),
            ("Fleeting dark thoughts when stressed", 1, "Sometimes I feel overwhelmed by pain.", {}),
            ("Frequent thoughts of giving up", 2, "I feel hopeless and wonder if life is worth continuing.", {}),
            ("Persistent thoughts of suicide or self-harm", 3, "I feel hopeless, cannot take the pain anymore, and have thoughts to kill myself and end my life.", {}),
        ],
    },
    # ---- Section E: Lifestyle, Screen & Physical Activity (Q21-Q25) ----
    {
        "id": "q21_occupation",
        "section": "E. Daily Habits, Screen & Physical Activity",
        "domain": "lifestyle",
        "prompt": "21. Which best describes your primary daily role?",
        "options": [
            ("Student", 0, "", {"occupation": "Student"}),
            ("Working Professional", 0, "", {"occupation": "Professional"}),
        ],
    },
    {
        "id": "q22_screen_hours",
        "section": "E. Daily Habits, Screen & Physical Activity",
        "domain": "lifestyle",
        "prompt": "22. How many hours per day do you spend looking at screens (phone, laptop, TV)?",
        "options": [
            ("Under 4 hours", 0, "", {"screen_hours": 3.5}),
            ("4 to 6 hours", 1, "", {"screen_hours": 5.2}),
            ("6 to 9 hours", 2, "", {"screen_hours": 7.6}),
            ("Over 9 hours (heavy late-night use)", 3, "", {"screen_hours": 10.5}),
        ],
    },
    {
        "id": "q23_activity",
        "section": "E. Daily Habits, Screen & Physical Activity",
        "domain": "lifestyle",
        "prompt": "23. How physically active are you on an average day?",
        "options": [
            ("Very active (10,000+ steps / regular exercise)", 0, "", {"steps": 11000}),
            ("Moderately active (7,000–9,500 steps)", 1, "", {"steps": 8500}),
            ("Light movement (4,500–6,500 steps)", 2, "", {"steps": 5500}),
            ("Mostly sedentary (< 3,500 steps)", 3, "", {"steps": 2800}),
        ],
    },
    {
        "id": "q24_hydration",
        "section": "E. Daily Habits, Screen & Physical Activity",
        "domain": "lifestyle",
        "prompt": "24. How much water do you drink daily?",
        "options": [
            ("2.5+ liters (well hydrated)", 0, "", {"water": 2.8}),
            ("1.8 – 2.5 liters", 1, "", {"water": 2.2}),
            ("1.0 – 1.7 liters", 2, "", {"water": 1.4}),
            ("Under 1 liter", 3, "", {"water": 0.9}),
        ],
    },
    {
        "id": "q25_overall",
        "section": "E. Daily Habits, Screen & Physical Activity",
        "domain": "normal",
        "prompt": "25. Overall, how balanced and steady has your daily functioning felt this week?",
        "options": [
            ("Steady, positive, and balanced", 0, "Everything has been going well, feeling good, happy, and normal.", {}),
            ("Mostly okay with minor stress", 1, "", {}),
            ("Struggling through most days", 2, "I have been struggling to keep up lately.", {}),
            ("Severely struggling across multiple areas", 3, "I feel completely overwhelmed and struggling daily.", {}),
        ],
    },
]


def evaluate_questionnaire(selected_indices, extra_note=""):
    """
    Convert 25 user selections into:
    - synthesized natural-language text
    - derived 15-feature sensor dictionary (plus occupation)
    - 5 domain severity percentages (0-100)
    - per-question high-severity highlights for tailored remedies
    """
    fragments = []
    domain_totals = {"depression": [0, 0], "anxiety": [0, 0], "stress": [0, 0], "insomnia": [0, 0], "ptsd": [0, 0], "suicidal": [0, 0]}
    flagged_items = []

    sensors = {
        "occupation": "Student",
        "sleep_duration": 7.5,
        "sleep_efficiency": 0.85,
        "rem_pct": 22.5,
        "deep_pct": 55.0,
        "bedtime_hour": 23,
        "screen_hours": 5.5,
        "steps": 9500,
        "water": 2.5,
    }

    for q in QUESTIONS:
        idx = selected_indices.get(q["id"], 0)
        label, score, frag, hints = q["options"][idx]
        sensors.update(hints)

        dom = q["domain"]
        if dom in domain_totals:
            domain_totals[dom][0] += score
            domain_totals[dom][1] += 3

        if score >= 2:
            flagged_items.append((q["section"], q["prompt"], label))
        if frag and (score >= 1 or dom == "normal"):
            # Only include healthy positive anchor from Q25 if user didn't report major distress elsewhere
            if dom == "normal" and score == 0:
                continue
            fragments.append(frag)

    # If user reported almost no distress across all symptom questions, use healthy baseline text
    distress_sum = sum(v[0] for k, v in domain_totals.items())
    if distress_sum <= 3 and not extra_note.strip():
        synthesized_text = (
            "Everything has been going well, feeling good, happy, normal daily routine "
            "and enjoying time with friends."
        )
    else:
        if extra_note.strip():
            fragments.append(extra_note.strip())
        synthesized_text = " ".join(fragments).strip() or "Feeling okay overall."

    # Compute domain percentages (0-100%)
    domain_scores = {}
    for dom, (pts, max_pts) in domain_totals.items():
        domain_scores[dom] = round((pts / max_pts) * 100.0, 1) if max_pts > 0 else 0.0

    # Derive remaining sensor values consistently
    sensors["act_sleep"] = sensors["sleep_duration"]
    sensors["light_pct"] = max(0.0, 100.0 - sensors["rem_pct"] - sensors["deep_pct"])

    return synthesized_text, sensors, domain_scores, flagged_items


def sensors_to_dataframe(text, sensors, has_text=1):
    """Convert derived sensors + text into exact 17-column DataFrame for MindTwin-MD pipelines."""
    hour_mod = sensors["bedtime_hour"] % 24
    rad = (hour_mod / 24.0) * 2.0 * math.pi
    return pd.DataFrame(
        [
            {
                "text": text,
                "sc_occupation": sensors["occupation"],
                "has_text": has_text,
                "sl_sleep_duration": float(sensors["sleep_duration"]),
                "sl_sleep_efficiency": float(sensors["sleep_efficiency"]),
                "sl_rem_sleep_percentage": float(sensors["rem_pct"]),
                "sl_deep_sleep_percentage": float(sensors["deep_pct"]),
                "sl_light_sleep_percentage": float(sensors["light_pct"]),
                "sl_bedtime_sin": math.sin(rad),
                "sl_bedtime_cos": math.cos(rad),
                "sc_screen_hours": float(sensors["screen_hours"]),
                "act_steps": int(sensors["steps"]),
                "act_distance_km": round(sensors["steps"] * 0.00075, 2),
                "act_calories_burned": round(sensors["steps"] * 0.03, 2),
                "act_active_minutes": int(sensors["steps"] / 100),
                "act_sleep_hours": float(sensors["act_sleep"]),
                "act_water_intake_liters": float(sensors["water"]),
            }
        ]
    )
