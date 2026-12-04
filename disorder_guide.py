"""Disorder determination signatures, effects, remedies, and 2-week longitudinal comparison helpers for MindTwin-MD."""

import json
from datetime import datetime, timedelta
from pathlib import Path

CHECKIN_FILE = Path(__file__).resolve().parent / "checkins_history.json"

DISORDER_PROFILES = {
    "normal": {
        "title": "Normal / Healthy Baseline",
        "emoji": "🌿",
        "priority": "Low Priority",
        "severity_weight": 10,
        "affirmation": "You are grounded and steady. Protect the small daily rhythms that keep your mind clear.",
        "recommended_tool": "Box Breathing 4-4-4-4 (Focus & Maintenance)",
        "how_determined": (
            "Classified when self-expression uses steady, everyday positive language and sleep biometrics "
            "align with healthy restoration (dataset mean sleep duration ~7.45 hrs, high sleep efficiency ~0.90, "
            "deep sleep ~61.1%, lower screen time ~5.4 hrs/day, and higher daily activity ~10,944 steps)."
        ),
        "text_cues": ["steady routine", "positive/neutral daily activities", "absence of distress terms"],
        "sensor_signature": "Sleep efficiency ~0.90, ~7.5h sleep, high deep-sleep share, ~10.9k steps/day.",
        "effects": [
            "🧠 **Cognitive & Emotional:** Clear focus, balanced mood regulation, and resilient stress recovery.",
            "😴 **Sleep & Body:** Restorative deep sleep cycles, steady daytime energy, and healthy immune balance.",
            "🤝 **Daily Functioning:** Consistent engagement with studies, work, hobbies, and relationships.",
        ],
        "risks": [
            "Minimal acute psychological risk detected at this snapshot.",
            "Hidden lifestyle drift (increasing screen time or falling sleep efficiency) can precede future stress or insomnia if unchecked.",
        ],
        "clinical_treatments": [
            "No clinical intervention indicated right now; continue preventive wellness check-ins every 2 weeks.",
        ],
        "self_care_steps": [
            "Keep consistent sleep and wake times (within ±30 minutes, even on weekends).",
            "Maintain 8,000–10,000 daily steps, sunlight exposure, and moderated evening screens.",
            "Use quick weekly check-ins to catch subtle drift early.",
        ],
        "when_to_seek_help": "Reach out to a healthcare professional anytime if mood, sleep, or daily functioning drops for more than 2 consecutive weeks.",
    },
    "stress": {
        "title": "Acute / Chronic Stress",
        "emoji": "⚡",
        "priority": "Moderate Priority",
        "severity_weight": 48,
        "affirmation": "You do not have to carry every deadline at once. Slow down one breath at a time.",
        "recommended_tool": "Box Breathing 4-4-4-4 (Stress & Focus)",
        "how_determined": (
            "Determined from text expressing workload pressure, deadlines, and inability to unwind "
            "('overwhelmed', 'responsibilities', 'under pressure', 'to relax') alongside moderately reduced "
            "sleep efficiency (~0.67 vs. 0.90 normal) while total sleep duration remains near ~7.56 hrs."
        ),
        "text_cues": ["overwhelmed", "responsibilities", "deadlines", "under pressure", "hard to relax"],
        "sensor_signature": "Normal sleep duration (~7.56h) but reduced sleep efficiency (~0.67) and elevated screen time (~7.7h).",
        "effects": [
            "🧠 **Cognitive & Emotional:** Mental exhaustion, irritability, racing to-do lists, and difficulty switching off.",
            "💪 **Physical & Sleep:** Muscle tension, headaches, shallow rest despite adequate hours in bed.",
            "📉 **Daily Functioning:** Procrastination loops or feeling constantly behind on responsibilities.",
        ],
        "risks": [
            "Prolonged chronic stress increases risk of transitioning into generalized anxiety, burnout, or depression.",
            "Sustained high cortisol impairs concentration, immunity, and restorative deep sleep.",
        ],
        "clinical_treatments": [
            "Cognitive Behavioral Stress Management (CBSM) or short-term counseling.",
            "Mindfulness-Based Stress Reduction (MBSR) and structured workload boundary coaching.",
        ],
        "self_care_steps": [
            "Break overwhelming work into 25-minute Pomodoro sprints with 5-minute away-from-screen breaks.",
            "Create a firm 30-minute screen-free wind-down buffer before bed to restore sleep efficiency.",
            "Use Box Breathing (4-4-4-4) and the Worry Release Pad in Tab 2 whenever tension peaks.",
        ],
        "when_to_seek_help": "Seek support if physical exhaustion, irritability, or overwhelm persist beyond 2–4 weeks or disrupt work/studies.",
    },
    "anxiety": {
        "title": "Anxiety Spectrum Risk",
        "emoji": "🌊",
        "priority": "Moderate Priority",
        "severity_weight": 62,
        "affirmation": "Your nervous system is trying to protect you, not punish you. Let your exhale be longer than your inhale.",
        "recommended_tool": "4-7-8 Calming Breath (Sleep & Anxiety)",
        "how_determined": (
            "Driven by TF-IDF cues such as 'anxiety', 'anxious', 'panic', and anticipatory worry combined with "
            "fragmented sleep efficiency (~0.67) and elevated screen hours (~7.6 hrs/day). Text features "
            "provide strong separation between anxiety and pure workload stress."
        ),
        "text_cues": ["anxiety", "panic", "anxious", "racing heart", "worried", "overwhelmed"],
        "sensor_signature": "Sleep duration ~7.48h with reduced efficiency (~0.67) and deep sleep (~43.5%).",
        "effects": [
            "🧠 **Cognitive & Emotional:** Persistent 'what-if' worry loops, dread, and sudden panic surges.",
            "💓 **Physical & Sleep:** Racing heart, chest tightness, restlessness, and delayed sleep onset.",
            "🚪 **Behavioral:** Avoiding classes, calls, or social situations that trigger discomfort.",
        ],
        "risks": [
            "Avoidance cycles can gradually shrink comfort zones and intensify panic frequency.",
            "Chronic hyperarousal often leads to insomnia, somatic fatigue, and comorbid depression.",
        ],
        "clinical_treatments": [
            "Cognitive Behavioral Therapy (CBT) and gradual exposure therapy — highly effective first-line care.",
            "Acceptance and Commitment Therapy (ACT) or clinician-guided pharmacotherapy (e.g., SSRIs) when indicated.",
        ],
        "self_care_steps": [
            "Practice 4-7-8 breathing (long slow exhale activates your vagus nerve to slow heart rate).",
            "Do the 5-4-3-2-1 sensory grounding checklist when panic rises.",
            "Cut caffeine after 1 PM and write worries into a 'scheduled worry window' 2 hours before bed.",
        ],
        "when_to_seek_help": "Consult a doctor or licensed therapist if panic attacks, chest tightness, or uncontrollable worry limit daily life.",
    },
    "insomnia": {
        "title": "Insomnia / Severe Sleep Disruption",
        "emoji": "🌙",
        "priority": "Moderate Priority",
        "severity_weight": 65,
        "affirmation": "Rest cannot be forced — gently let go of clock-watching and let your body settle.",
        "recommended_tool": "4-7-8 Calming Breath (Sleep & Anxiety)",
        "how_determined": (
            "Strongly determined by structured sleep biometrics: severely shortened sleep duration "
            "(dataset mean ~4.46 hrs vs. 7.45 hrs normal), lowest sleep efficiency (~0.57), reduced deep sleep "
            "(~24.5%), and elevated light sleep (~55.2%), paired with sleeplessness text cues."
        ),
        "text_cues": ["need some rest", "cannot sleep", "disrupted sleep", "exhausted", "lying awake"],
        "sensor_signature": "Very short sleep (~4.46h), lowest sleep efficiency (~0.57), high light-sleep share (~55.2%).",
        "effects": [
            "🧠 **Cognitive:** Brain fog, slowed reaction time, memory lapses, and heightened emotional sensitivity.",
            "😴 **Sleep Architecture:** Severely reduced deep restorative sleep and frequent nighttime awakenings.",
            "⚡ **Daytime Energy:** Heavy fatigue, caffeine dependence, and difficulty sustaining attention.",
        ],
        "risks": [
            "Chronic sleep debt doubles risk for anxiety, depression, and impaired academic/work safety.",
            "Long-term poor sleep efficiency strains cardiovascular, immune, and metabolic health.",
        ],
        "clinical_treatments": [
            "Cognitive Behavioral Therapy for Insomnia (CBT-I) — the gold-standard evidence-based treatment.",
            "Sleep medicine evaluation to rule out sleep apnea or circadian phase delay.",
        ],
        "self_care_steps": [
            "Stimulus control: use the bed strictly for sleep; if awake >20 minutes, move to a dim chair and read calmly.",
            "Lock a fixed wake-up time every single day (including weekends) to rebuild natural sleep drive.",
            "Dim lights and silence bright screens 60–90 minutes before sleep.",
        ],
        "when_to_seek_help": "See a physician or sleep specialist if sleep trouble occurs >=3 nights/week for >=3 months or causes daytime safety issues.",
    },
    "depression": {
        "title": "Depressive Risk",
        "emoji": "💙",
        "priority": "High Priority",
        "severity_weight": 76,
        "affirmation": "Low energy is a symptom, not a personal failure. Small, gentle steps still count today.",
        "recommended_tool": "Box Breathing 4-4-4-4 (Gentle Energy Reset)",
        "how_determined": (
            "Determined primarily by linguistic expressions of anhedonia, hopelessness, fatigue, and self-criticism "
            "('depressed', 'miss', 'hopeless', 'empty', 'tired') combined with reduced sleep efficiency (~0.68) "
            "and highest average screen exposure (~7.84 hrs/day) alongside lower activity."
        ),
        "text_cues": ["depression", "depressed", "miss", "hopeless", "empty", "unmotivated"],
        "sensor_signature": "Reduced sleep efficiency (~0.68), high screen hours (~7.84h), lower daily activity (~9,718 steps).",
        "effects": [
            "🧠 **Emotional & Cognitive:** Persistent sadness or numbness, loss of joy (anhedonia), self-blame, and slowed thinking.",
            "🛌 **Physical & Sleep:** Heavy morning fatigue, unrefreshing sleep, and reduced physical movement.",
            "🤝 **Social & Daily:** Pulling away from friends, hobbies, and daily routines.",
        ],
        "risks": [
            "Social withdrawal and inactivity deepen low mood in a self-reinforcing cycle.",
            "Untreated depressive episodes can escalate into severe functional impairment or suicidal distress.",
        ],
        "clinical_treatments": [
            "Psychotherapy: Cognitive Behavioral Therapy (CBT), Behavioral Activation, or Interpersonal Therapy.",
            "Medical evaluation for antidepressant therapy (e.g., SSRIs/SNRIs) when moderate-to-severe.",
        ],
        "self_care_steps": [
            "Behavioral activation: pick ONE tiny 10-minute activity today (a short walk, shower, or texting one friend).",
            "Get 15–20 minutes of morning outdoor daylight to anchor mood and circadian rhythm.",
            "Avoid staying isolated with screens late at night; pair rest with gentle structure.",
        ],
        "when_to_seek_help": "Seek professional care promptly if low mood or loss of interest lasts >=2 weeks, or immediately if self-harm thoughts appear.",
    },
    "ptsd": {
        "title": "Trauma / PTSD Risk",
        "emoji": "🛡️",
        "priority": "High Priority",
        "severity_weight": 82,
        "affirmation": "You are safe in this present moment. Grounding brings your mind out of the past and back to now.",
        "recommended_tool": "5-4-3-2-1 Grounding (Panic & PTSD)",
        "how_determined": (
            "Determined by hyperarousal/trauma-reminder text cues ('distressing memories', 'easily startled', "
            "'on edge', 'avoiding reminders') together with distinct sleep-biometric disruption: short sleep (~5.26 hrs), "
            "lowest deep sleep (~17.5%), irregular bedtime phase, and lowest daily steps (~6,367)."
        ),
        "text_cues": ["distressing memories", "startled", "alert to danger", "avoiding reminders", "on edge"],
        "sensor_signature": "Short sleep (~5.26h), lowest deep sleep (~17.5%), irregular bedtime rhythm, lowest steps (~6,367).",
        "effects": [
            "🧠 **Cognitive & Emotional:** Intrusive memories, flashbacks, emotional numbing, and sudden fear surges.",
            "🚨 **Nervous System & Sleep:** Constant hypervigilance ('on guard'), nightmares, and shallow deep sleep.",
            "🚶 **Behavioral:** Avoiding places, conversations, or people connected to distressing memories.",
        ],
        "risks": [
            "Chronic hyperarousal exhausts sleep architecture and strains relationships.",
            "Increases risk for severe insomnia, panic, depression, and unhealthy coping habits.",
        ],
        "clinical_treatments": [
            "Trauma-Focused CBT (TF-CBT), Prolonged Exposure (PE), or Cognitive Processing Therapy (CPT).",
            "EMDR (Eye Movement Desensitization and Reprocessing) and specialist care for trauma nightmares.",
        ],
        "self_care_steps": [
            "Use the 5-4-3-2-1 Grounding Checklist immediately if flashbacks or hyper-alertness spike.",
            "Build a calm, predictable bedtime environment (warm light, soothing audio, no distressing news).",
            "Gentle rhythmic movement (walking, stretching) helps discharge nervous-system tension.",
        ],
        "when_to_seek_help": "Connect with a trauma-informed therapist if intrusive memories, nightmares, or avoidance persist beyond 1 month.",
    },
    "suicidal": {
        "title": "Suicidal Distress / Crisis Risk",
        "emoji": "🆘",
        "priority": "High Priority (Urgent)",
        "severity_weight": 96,
        "affirmation": "There is hope, even when your brain tells you there isn't. Please let someone sit with you right now.",
        "recommended_tool": "5-4-3-2-1 Grounding (Immediate Safety Anchor)",
        "how_determined": (
            "Triggered by explicit crisis language ('kill myself', 'end my life', 'want to die', 'pain', 'hopeless') "
            "paired with reduced sleep efficiency (~0.67) and lowered daily activity."
        ),
        "text_cues": ["kill myself", "end my life", "want to die", "pain", "no reason to live"],
        "sensor_signature": "Reduced sleep efficiency (~0.67), lowered daily activity (~9,507 steps), acute distress language.",
        "effects": [
            "🧠 **Acute Distress:** Tunnel vision where pain feels permanent and solutions feel invisible.",
            "🛌 **Sleep & Body:** Severe emotional exhaustion, sleep disruption, and withdrawal from others.",
            "⚠️ **Immediate Safety:** Elevated vulnerability during late-night isolation or acute triggers.",
        ],
        "risks": [
            "Immediate risk to personal life and physical safety — requires urgent human support.",
            "Isolation and sleeplessness can intensify crisis impulses rapidly.",
        ],
        "clinical_treatments": [
            "Immediate crisis intervention, clinical safety planning, and emergency mental health care.",
            "Ongoing evidence-based therapy (CBT for Suicide Prevention, DBT) with structured follow-up.",
        ],
        "self_care_steps": [
            "Do NOT stay alone — call or sit with a trusted friend, family member, or helpline right now.",
            "Move to a safe room and put distance between yourself and anything harmful.",
            "Call free confidential support: India **14416 / 112**, US/Canada **988**, UK **111**.",
        ],
        "when_to_seek_help": "IMMEDIATE ACTION: Contact emergency services or a crisis helpline right now if you feel unsafe.",
    },
}


def compute_composite_risk(pred_class, confidence, sleep_duration, sleep_efficiency, screen_hours, steps):
    """Compute an interpretable 0-100 composite screening risk index and list biometric flags."""
    base = DISORDER_PROFILES[pred_class]["severity_weight"]
    flags = []
    penalty = 0

    if sleep_duration < 5.5:
        penalty += 8
        flags.append(f"Short sleep duration ({sleep_duration:.1f} hrs < 5.5 hrs)")
    if sleep_efficiency < 0.70:
        penalty += 8
        flags.append(f"Low sleep efficiency ({sleep_efficiency:.2f} < 0.70)")
    if screen_hours > 8.5:
        penalty += 4
        flags.append(f"High daily screen time ({screen_hours:.1f} hrs > 8.5 hrs)")
    if steps < 5000:
        penalty += 4
        flags.append(f"Low physical activity ({steps:,} steps < 5,000)")

    if pred_class == "normal":
        score = min(45, int(round(base * (1.2 - 0.5 * confidence) + penalty)))
    else:
        score = min(100, int(round(base * (0.75 + 0.25 * confidence) + penalty * 0.5)))

    if score >= 75:
        band = "High Risk"
    elif score >= 45:
        band = "Moderate Risk"
    else:
        band = "Low Risk"
    return score, band, flags


def generate_sensor_tailored_tips(sleep_duration, sleep_efficiency, screen_hours, steps, water):
    """Generate personalized lifestyle adjustments directly from the user's current sensor values."""
    tips = []
    if sleep_efficiency < 0.72 or sleep_duration < 6.0:
        tips.append(
            f"🛏️ **Sleep Restoration:** Sleep duration ({sleep_duration:.1f}h) / efficiency ({sleep_efficiency:.2f}) "
            "is below optimal (~7–8h, >=0.85). Fix your wake time and avoid bright screens 1 hour before bed."
        )
    if screen_hours > 8.0:
        tips.append(
            f"📱 **Digital Sunset:** Screen exposure ({screen_hours:.1f}h/day) is high. Switch devices to night mode and pause social feeds after 9:30 PM."
        )
    if steps < 7000:
        tips.append(
            f"🚶 **Gentle Movement:** Activity ({steps:,} steps) is low. A 20–25 minute outdoor walk noticeably boosts mood and deep sleep."
        )
    if water < 2.0:
        tips.append(
            f"💧 **Hydration Boost:** Water intake ({water:.1f}L) is low; aim for 2.2–2.5L daily to reduce fatigue and headaches."
        )
    if not tips:
        tips.append("✨ **Balanced Biometrics:** Your sleep, movement, screen time, and hydration habits look supportive today.")
    return tips


def build_screening_report(
    pred_class,
    confidence,
    risk_score,
    risk_band,
    proba_dict,
    contradiction_msg,
    top_words,
    top_sensors,
    tailored_tips,
    privacy_mode,
):
    """Format a clean downloadable Markdown screening summary."""
    profile = DISORDER_PROFILES[pred_class]
    retake_date = (datetime.now() + timedelta(days=14)).strftime("%Y-%m-%d")
    lines = [
        "# MindTwin-MD Screening Summary Report",
        "",
        "> **Disclaimer:** Early risk-screening output for educational/wellness support only — NOT a clinical diagnosis.",
        "",
        f"- **Identified Condition:** {profile['title']} (`{pred_class}`)",
        f"- **Model Confidence:** {confidence:.1%}",
        f"- **Composite Risk Index:** {risk_score}/100 ({risk_band})",
        f"- **Privacy Mode:** {privacy_mode}",
        f"- **Cross-Source Status:** {contradiction_msg}",
        f"- **Recommended 2-Week Retake Date:** {retake_date}",
        "",
        "## How MindTwin-MD Determined This Result",
        profile["how_determined"],
        "",
        "## How This Condition Affects Mind, Body & Daily Life",
    ]
    lines.extend([f"- {e}" for e in profile["effects"]])
    lines.append("\n## Potential Risks if Unaddressed")
    lines.extend([f"- {r}" for r in profile["risks"]])
    lines.append("\n## Recommended Remedies & Recovery Plan")
    lines.extend([f"- **Clinical Care:** {t}" for t in profile["clinical_treatments"]])
    lines.extend([f"- **Daily Remedy:** {s}" for s in profile["self_care_steps"]])
    lines.append("\n## Personalized Sensor Adjustments")
    lines.extend([f"- {t}" for t in tailored_tips])
    lines.append("\n## 7-Class Probability Breakdown")
    for k, v in sorted(proba_dict.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"- {k.title()}: {v:.1%}")
    if top_words:
        lines.append("\n## Top Contributing Words / Phrases")
        lines.extend([f"- `{w}` ({val:+.3f})" for w, val in top_words])
    lines.append("\n## Top Sensor Drivers")
    lines.extend([f"- `{feat}` ({val:+.3f})" for feat, val in top_sensors])
    lines.append(f"\n**When to seek help:** {profile['when_to_seek_help']}")
    return "\n".join(lines)


# ---- Persistent 2-Week Baseline & Retake Tracking ----

def load_checkins():
    """Load saved check-in snapshots from disk."""
    if not CHECKIN_FILE.exists():
        return []
    try:
        return json.loads(CHECKIN_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_checkin(entry):
    """Persist a new screening check-in to JSON."""
    history = load_checkins()
    history.append(entry)
    CHECKIN_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def clear_checkins():
    """Clear stored check-ins."""
    if CHECKIN_FILE.exists():
        CHECKIN_FILE.unlink()


def seed_two_week_demo(current_entry=None):
    """Create a realistic Week 0 (14 days ago) vs. Week 2 (Today) comparison for demoing recovery tracking."""
    week0_date = (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d")
    today_date = datetime.now().strftime("%Y-%m-%d")

    week0 = {
        "date": week0_date,
        "label": "Week 0 (Baseline — 14 Days Ago)",
        "condition": "anxiety",
        "confidence": 0.84,
        "risk_score": 71,
        "sleep_efficiency": 0.62,
        "sleep_duration": 5.4,
        "steps": 4800,
        "screen_hours": 9.8,
        "water": 1.4,
        "domain_scores": {"depression": 33.3, "anxiety": 88.9, "stress": 66.7, "insomnia": 53.3, "ptsd": 8.3, "suicidal": 0.0},
    }
    if current_entry is None:
        week2 = {
            "date": today_date,
            "label": "Week 2 (Today — Retake)",
            "condition": "normal",
            "confidence": 0.91,
            "risk_score": 26,
            "sleep_efficiency": 0.86,
            "sleep_duration": 7.5,
            "steps": 9800,
            "screen_hours": 5.5,
            "water": 2.5,
            "domain_scores": {"depression": 6.7, "anxiety": 11.1, "stress": 16.7, "insomnia": 6.7, "ptsd": 0.0, "suicidal": 0.0},
        }
    else:
        week2 = dict(current_entry)
        week2["date"] = today_date
        week2["label"] = "Week 2 (Today — Your Latest Assessment)"

    data = [week0, week2]
    CHECKIN_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def analyze_two_week_progress(baseline_entry, latest_entry):
    """Compute deltas, improvement summary, and retake reminder status between two check-ins."""
    d0 = datetime.strptime(baseline_entry["date"], "%Y-%m-%d")
    d1 = datetime.strptime(latest_entry["date"], "%Y-%m-%d")
    days_between = (d1 - d0).days
    next_retake_date = (d1 + timedelta(days=14)).strftime("%Y-%m-%d")
    days_since_last = (datetime.now() - d1).days
    days_until_retake = max(0, 14 - days_since_last)

    risk_delta = latest_entry["risk_score"] - baseline_entry["risk_score"]
    eff_delta = round(latest_entry["sleep_efficiency"] - baseline_entry["sleep_efficiency"], 2)
    sleep_delta = round(latest_entry["sleep_duration"] - baseline_entry["sleep_duration"], 1)
    steps_delta = latest_entry["steps"] - baseline_entry["steps"]
    screen_delta = round(latest_entry["screen_hours"] - baseline_entry["screen_hours"], 1)

    improvements = []
    if risk_delta <= -5:
        improvements.append(f"📉 **Composite Risk improved by {abs(risk_delta)} points** (`{baseline_entry['risk_score']}` → `{latest_entry['risk_score']}`).")
    elif risk_delta >= 5:
        improvements.append(f"📈 **Composite Risk rose by +{risk_delta} points** (`{baseline_entry['risk_score']}` → `{latest_entry['risk_score']}`) — prioritize rest and support remedies in Tab 2.")
    else:
        improvements.append(f"➖ **Composite Risk stayed steady** (`{baseline_entry['risk_score']}` → `{latest_entry['risk_score']}`).")

    if eff_delta >= 0.05:
        improvements.append(f"😴 **Sleep Efficiency improved by +{eff_delta:.2f}** (`{baseline_entry['sleep_efficiency']:.2f}` → `{latest_entry['sleep_efficiency']:.2f}`), boosting deep restoration.")
    elif eff_delta <= -0.05:
        improvements.append(f"⚠️ **Sleep Efficiency dropped by {eff_delta:.2f}** — use the evening screen-off buffer and 4-7-8 breath.")

    if sleep_delta >= 0.5:
        improvements.append(f"⏰ **Sleep Duration increased by +{sleep_delta:.1f} hrs/night** (`{baseline_entry['sleep_duration']}h` → `{latest_entry['sleep_duration']}h`).")
    elif sleep_delta <= -0.5:
        improvements.append(f"⚠️ **Sleep Duration decreased by {sleep_delta:.1f} hrs/night** — protect your bedtime window.")

    if steps_delta >= 1000:
        improvements.append(f"🚶 **Daily Movement grew by +{steps_delta:,} steps** — physical activity helps regulate mood and anxiety.")
    if screen_delta <= -1.0:
        improvements.append(f"📱 **Screen Time reduced by {abs(screen_delta):.1f} hrs/day** — lowering late-night cognitive stimulation.")

    if baseline_entry["condition"] != latest_entry["condition"]:
        improvements.append(
            f"🔄 **Condition Shift:** Shifted from **{baseline_entry['condition'].title()}** → **{latest_entry['condition'].title()}**."
        )

    return {
        "days_between": days_between,
        "next_retake_date": next_retake_date,
        "days_until_retake": days_until_retake,
        "risk_delta": risk_delta,
        "eff_delta": eff_delta,
        "sleep_delta": sleep_delta,
        "steps_delta": steps_delta,
        "screen_delta": screen_delta,
        "summary_points": improvements,
    }


def build_ics_reminder(pred_class, days_ahead=14):
    """Build a downloadable .ics calendar event reminding the user to retake the MindTwin-MD check-in in 14 days."""
    target = datetime.now() + timedelta(days=days_ahead)
    dt_start = target.strftime("%Y%m%dT090000")
    dt_end = target.strftime("%Y%m%dT091500")
    stamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    return "\r\n".join(
        [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//MindTwin-MD//2-Week Retake Reminder//EN",
            "BEGIN:VEVENT",
            f"UID:mindtwin-retake-{stamp}@mindtwin.local",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{dt_start}",
            f"DTEND:{dt_end}",
            "SUMMARY:MindTwin-MD 2-Week Mental Wellness Retake Check-In",
            f"DESCRIPTION:Time for your 2-week follow-up screening after your {pred_class} assessment to measure sleep, mood, and recovery progress.",
            "END:VEVENT",
            "END:VCALENDAR",
        ]
    )
