import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
import streamlit as st

from disorder_guide import (
    DISORDER_PROFILES,
    analyze_two_week_progress,
    build_ics_reminder,
    build_screening_report,
    clear_checkins,
    compute_composite_risk,
    generate_sensor_tailored_tips,
    load_checkins,
    save_checkin,
    seed_two_week_demo,
)
from questionnaire_engine import QUESTIONS, evaluate_questionnaire, sensors_to_dataframe
from ui_theme import THEMES, apply_adaptive_theme

warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"

DEMO_QUESTIONNAIRE_PROFILES = {
    "Custom (Answer Manually)": None,
    "🌿 Healthy / Normal": {},
    "🌊 Anxiety Spectrum": {
        "q6_nervous": 3,
        "q7_panic": 3,
        "q8_uncontrollable_worry": 3,
        "q12_sleep_efficiency": 2,
        "q15_night_thoughts": 2,
        "q22_screen_hours": 2,
        "q25_overall": 2,
    },
    "💙 Depression": {
        "q1_sadness": 3,
        "q2_anhedonia": 3,
        "q3_hopeless": 3,
        "q4_fatigue": 3,
        "q5_selfworth": 3,
        "q12_sleep_efficiency": 1,
        "q22_screen_hours": 2,
        "q25_overall": 2,
    },
    "⚡ Acute / Chronic Stress": {
        "q9_overload": 3,
        "q10_unwind": 3,
        "q12_sleep_efficiency": 2,
        "q22_screen_hours": 2,
        "q25_overall": 2,
    },
    "🌙 Insomnia": {
        "q11_sleep_hours": 3,
        "q12_sleep_efficiency": 3,
        "q13_bedtime": 2,
        "q14_morning_fatigue": 3,
        "q15_night_thoughts": 3,
        "q25_overall": 2,
    },
    "🛡️ Trauma / PTSD": {
        "q11_sleep_hours": 2,
        "q12_sleep_efficiency": 2,
        "q13_bedtime": 3,
        "q16_trauma_exposure": 3,
        "q17_flashbacks": 3,
        "q18_avoidance": 3,
        "q19_hypervigilance": 3,
        "q23_activity": 2,
        "q25_overall": 2,
    },
    "🆘 High-Risk / Suicidal Distress": {
        "q1_sadness": 2,
        "q3_hopeless": 3,
        "q12_sleep_efficiency": 2,
        "q20_safety": 3,
        "q25_overall": 3,
    },
    "🔄 Mild / Mixed (Triggers Adaptive Q&A)": {
        "q1_sadness": 1,
        "q6_nervous": 2,
        "q9_overload": 1,
        "q12_sleep_efficiency": 2,
    },
}

FOLLOWUP_PROMPTS = {
    "anxiety": "Are you experiencing racing thoughts, restlessness, or physical tension (e.g., rapid heartbeat)?",
    "depression": "Have you noticed persistent low mood, loss of interest, or low energy over the past two weeks?",
    "stress": "Are deadlines, academic/work responsibilities, or daily pressure feeling difficult to manage?",
    "insomnia": "Do you struggle specifically with falling asleep, waking up repeatedly, or waking too early?",
    "suicidal": "Are you having thoughts of self-harm or feeling hopeless? (If yes, please seek immediate support.)",
    "ptsd": "Are intrusive memories, nightmares, or feeling constantly on edge affecting your sleep?",
    "normal": "Do you feel your sleep, daily energy, and mood have been steady overall?",
}


def _patch_sklearn_compat(combined, structured):
    """Align pickled scikit-learn 1.6.x SimpleImputer internals with newer versions."""
    for imp in (
        combined.named_steps["prep"].named_transformers_["num"].named_steps["imputer"],
        structured.named_steps["simpleimputer"],
    ):
        if not hasattr(imp, "_fill_dtype") and hasattr(imp, "_fit_dtype"):
            imp._fill_dtype = imp._fit_dtype


@st.cache_resource
def load_assets():
    """Load exported Colab pipelines, metadata, and benchmark results."""
    if not hasattr(_ct, "_RemainderColsList"):
        _ct._RemainderColsList = type("_RemainderColsList", (list,), {})

    combined = joblib.load(APP_DIR / "combined_full_pipeline.joblib")
    text_model = joblib.load(APP_DIR / "text_only_pipeline.joblib")
    struct_model = joblib.load(APP_DIR / "structured_only_pipeline.joblib")
    _patch_sklearn_compat(combined, struct_model)

    with open(APP_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    results_path = APP_DIR / "experiment_results.csv"
    results_df = pd.read_csv(results_path) if results_path.exists() else None
    return combined, text_model, struct_model, meta, results_df


def explain_combined_prediction(combined, input_df, meta, pred_class):
    """Compute exact local TF-IDF word and numeric feature contributions for pred_class."""
    prep = combined.named_steps["prep"]
    clf = combined.named_steps["clf"]
    cls_idx = list(clf.classes_).index(pred_class)
    coef = clf.coef_[cls_idx]

    X_trans = prep.transform(input_df[meta["feature_cols"]])
    row_vec = X_trans.toarray()[0]

    vec = prep.named_transformers_["text"]
    vocab = vec.get_feature_names_out()
    n_text = len(vocab)

    text_contrib = row_vec[:n_text] * coef[:n_text]
    nonzero_idx = np.where(row_vec[:n_text] > 0)[0]
    top_words = sorted(
        [(vocab[i], float(text_contrib[i])) for i in nonzero_idx],
        key=lambda x: x[1],
        reverse=True,
    )[:6]

    n_num = len(meta["num_cols"])
    num_vals = row_vec[n_text : n_text + n_num]
    num_contrib = num_vals * coef[n_text : n_text + n_num]
    top_sensors = sorted(
        [(meta["num_cols"][i], float(num_contrib[i])) for i in range(n_num)],
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:6]
    return top_words, top_sensors


def risk_badge(label):
    if label in ("suicidal", "depression", "ptsd"):
        return "🔴 High Priority"
    if label in ("anxiety", "insomnia", "stress"):
        return "🟠 Moderate Priority"
    return "🟢 Low Priority"


def _apply_demo_profile(profile_name):
    overrides = DEMO_QUESTIONNAIRE_PROFILES.get(profile_name)
    if overrides is None:
        return
    for q in QUESTIONS:
        st.session_state[f"ans_{q['id']}"] = overrides.get(q["id"], 0)
    st.session_state.followup_notes = ""


def _init_session():
    for q in QUESTIONS:
        key = f"ans_{q['id']}"
        if key not in st.session_state:
            st.session_state[key] = 0
    if "followup_notes" not in st.session_state:
        st.session_state.followup_notes = ""
    if "worry_released_count" not in st.session_state:
        st.session_state.worry_released_count = 0


def render_tab_assessment(combined, text_model, struct_model, meta, active_sensors, privacy_mode, manual_override):
    """Tab 1: Relaxing, focused 25-question intake + concise screening summary."""
    if privacy_mode == "Sensors Only (No Text)":
        st.warning("🔒 **Sensors-Only Privacy Mode** active — questionnaire text is withheld; only derived biometrics are evaluated.")

    st.subheader("📝 25-Question Mental Wellness & Lifestyle Check-In")
    st.caption("Take a slow breath and answer honestly. Your responses automatically update your Remedies, Baseline Trends, and Disorder Logic across the other tabs.")

    sections = []
    for q in QUESTIONS:
        if q["section"] not in sections:
            sections.append(q["section"])

    for sec in sections:
        with st.expander(f"✨ {sec}", expanded=(sec.startswith("A.") or sec.startswith("B."))):
            for q in [item for item in QUESTIONS if item["section"] == sec]:
                opt_labels = [o[0] for o in q["options"]]
                st.radio(
                    q["prompt"],
                    range(len(opt_labels)),
                    format_func=lambda i, labels=opt_labels: labels[i],
                    key=f"ans_{q['id']}",
                    horizontal=(len(opt_labels) <= 4),
                )

    extra_note = st.text_area(
        "💬 Optional Reflection (in your own words):",
        key="extra_note_box",
        height=85,
        placeholder="Share anything weighing on your mind, sleep struggles, or recent triggers...",
    )

    current_answers = {q["id"]: st.session_state[f"ans_{q['id']}"] for q in QUESTIONS}
    synth_text, derived_sensors, domain_scores, flagged_items = evaluate_questionnaire(current_answers, extra_note)
    if not manual_override:
        active_sensors = dict(derived_sensors)
        if privacy_mode == "Omit Occupation (Privacy)":
            active_sensors["occupation"] = "Unknown"

    if st.button("🔍 Analyze My 25 Responses", type="primary"):
        st.session_state.run_active = True
        st.session_state.followup_notes = ""
        st.session_state.persist_next = True

    if st.session_state.get("run_active", False):
        combined_text = (synth_text + " " + st.session_state.followup_notes).strip()
        effective_has_text = 0 if privacy_mode == "Sensors Only (No Text)" else 1
        if privacy_mode == "Sensors Only (No Text)":
            combined_text = ""

        input_df = sensors_to_dataframe(combined_text, active_sensors, has_text=effective_has_text)

        if privacy_mode == "Sensors Only (No Text)":
            proba = struct_model.predict_proba(input_df[meta["num_cols"]])[0]
            classes = list(struct_model.classes_)
            active_model_name = "Balanced Structured RF (Sensors-Only)"
        else:
            proba = combined.predict_proba(input_df[meta["feature_cols"]])[0]
            classes = meta["classes"]
            active_model_name = "Combined TF-IDF + Structured LR"

        pred_idx = int(np.argmax(proba))
        pred_class = classes[pred_idx]
        confidence = float(proba[pred_idx])
        threshold = float(meta.get("confidence_threshold", 0.6))
        proba_dict = {c: float(v) for c, v in zip(classes, proba)}

        risk_score, risk_band, biometric_flags = compute_composite_risk(
            pred_class,
            confidence,
            active_sensors["sleep_duration"],
            active_sensors["sleep_efficiency"],
            active_sensors["screen_hours"],
            active_sensors["steps"],
        )
        tailored_tips = generate_sensor_tailored_tips(
            active_sensors["sleep_duration"],
            active_sensors["sleep_efficiency"],
            active_sensors["screen_hours"],
            active_sensors["steps"],
            active_sensors["water"],
        )

        contradiction_msg = "Sensors-only mode"
        if effective_has_text:
            text_pred = text_model.predict([combined_text])[0]
            struct_pred = struct_model.predict(input_df[meta["num_cols"]])[0]
            if text_pred != struct_pred:
                contradiction_msg = f"Contradiction (Answers={text_pred}, Sensors={struct_pred})"
            else:
                contradiction_msg = f"Agreement ({text_pred})"

        top_words, top_sensors = ([], [])
        if privacy_mode != "Sensors Only (No Text)":
            top_words, top_sensors = explain_combined_prediction(combined, input_df, meta, pred_class)
        else:
            imp = pd.Series(
                struct_model.named_steps["randomforestclassifier"].feature_importances_,
                index=meta["num_cols"],
            ).sort_values(ascending=False).head(6)
            top_sensors = [(k, float(v)) for k, v in imp.items()]

        latest_result = {
            "pred_class": pred_class,
            "confidence": confidence,
            "risk_score": risk_score,
            "risk_band": risk_band,
            "biometric_flags": biometric_flags,
            "tailored_tips": tailored_tips,
            "flagged_items": flagged_items,
            "sensors": dict(active_sensors),
            "domain_scores": domain_scores,
            "proba_dict": proba_dict,
            "contradiction_msg": contradiction_msg,
            "top_words": top_words,
            "top_sensors": top_sensors,
        }
        st.session_state.latest_result = latest_result

        if st.session_state.pop("persist_next", False):
            save_checkin(
                {
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "label": f"Check-In ({datetime.now().strftime('%b %d %H:%M')})",
                    "condition": pred_class,
                    "confidence": round(confidence, 3),
                    "risk_score": risk_score,
                    "sleep_efficiency": active_sensors["sleep_efficiency"],
                    "sleep_duration": active_sensors["sleep_duration"],
                    "steps": active_sensors["steps"],
                    "screen_hours": active_sensors["screen_hours"],
                    "water": active_sensors["water"],
                    "domain_scores": domain_scores,
                }
            )

        prof = DISORDER_PROFILES[pred_class]
        st.divider()
        st.subheader(f"{prof['emoji']} Screening Summary: {prof['title']}")
        st.caption(f"Model: **{active_model_name}** • Privacy: **{privacy_mode}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Identified Condition", f"{prof['emoji']} {pred_class.title()}")
        c2.metric("Confidence", f"{confidence:.1%}", delta="High" if confidence >= threshold else "Low (<60%)")
        c3.metric("Composite Risk", f"{risk_score}/100", delta=risk_band)
        c4.metric("Priority", risk_badge(pred_class))
        st.progress(risk_score / 100.0)

        if pred_class == "suicidal":
            st.error(
                "🆘 **Urgent Care Alert:** Suicidal distress detected. Please reach out right now to someone you trust or call "
                "a helpline (India: **14416 / 112**, US/Canada: **988**, UK: **111**)."
            )

        if effective_has_text:
            if contradiction_msg.startswith("Contradiction"):
                st.warning(f"🔄 **Cross-Source Contradiction:** {contradiction_msg}. Review your sleep & self-report in **Tab 2**.")
            else:
                st.success(f"✅ **Cross-Source Agreement:** Both questionnaire text and sleep/activity biometrics point toward **{pred_class}**.")

        if confidence < threshold and privacy_mode != "Sensors Only (No Text)":
            top2_idx = np.argsort(proba)[-2:][::-1]
            top2_classes = [classes[i] for i in top2_idx]
            st.warning(f"⚠️ **Uncertain Result ({confidence:.1%} < 60%):** Close signals between **{top2_classes[0]}** and **{top2_classes[1]}**. Answer below to refine:")
            with st.form("adaptive_form"):
                a1 = st.text_input(f"1) {FOLLOWUP_PROMPTS.get(top2_classes[0], '')}")
                a2 = st.text_input(f"2) {FOLLOWUP_PROMPTS.get(top2_classes[1], '')}")
                if st.form_submit_button("✨ Refine Assessment"):
                    st.session_state.followup_notes = f"{a1} {a2}".strip()
                    st.session_state.persist_next = True
                    st.rerun()

        col_p, col_d = st.columns(2)
        with col_p:
            st.markdown("#### 📊 7-Disorder Probability Breakdown")
            prob_df = pd.DataFrame({"Condition": [c.title() for c in classes], "Probability": proba}).sort_values("Probability", ascending=True)
            st.bar_chart(prob_df.set_index("Condition"))
        with col_d:
            st.markdown("#### 📈 Your 25-Question Domain Severity (%)")
            dom_df = pd.DataFrame({"Domain": [k.title() for k in domain_scores.keys()], "Severity %": list(domain_scores.values())}).set_index("Domain")
            st.bar_chart(dom_df)

        st.info(
            "👉 **Next Step:** Open **🌿 Tab 2: Remedies, Effects & Calm Space** for tailored healing steps & relaxation tools, "
            "and **📅 Tab 3: 2-Week Progress & Reminder** to track recovery over time!"
        )

        report_md = build_screening_report(
            pred_class, confidence, risk_score, risk_band, proba_dict,
            contradiction_msg, top_words, top_sensors, tailored_tips, privacy_mode
        )
        st.download_button(
            "📥 Download Full Screening & Remedies Report (.md)",
            data=report_md,
            file_name=f"mindtwin_screening_{pred_class}.md",
            mime="text/markdown",
        )


def render_tab_remedies_and_calm(latest_result):
    """Tab 2: Dynamically adapts disorder effects, remedies, and calming interactive tools to the screened disorder."""
    if latest_result is None:
        st.info("📝 Complete the **25-Question Assessment** in Tab 1 (or load a quick demo profile in the sidebar) to unlock your personalized Remedies & Calm Space.")
        hope_img = ASSETS_DIR / "there_is_hope.jpg"
        if hope_img.exists():
            st.image(str(hope_img), width=420, caption="Take a slow breath — you are in a safe, supportive space.")
        return

    pred = latest_result["pred_class"]
    prof = DISORDER_PROFILES[pred]

    st.markdown(
        f"""
        <div class="mindtwin-hero">
            <h2>{prof['emoji']} Tailored Care & Calm Space — {prof['title']}</h2>
            <p>"{prof['affirmation']}"</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_main, col_img = st.columns([1.65, 1.0])
    with col_main:
        st.markdown("### 🩺 How This Condition Affects You")
        for eff in prof["effects"]:
            st.write(eff)
        if latest_result["biometric_flags"]:
            st.warning("**Active Biometric Flags:** " + " • ".join(latest_result["biometric_flags"]))

        st.markdown(f"### ⚠️ Potential Risks ({latest_result['risk_score']}/100 — {latest_result['risk_band']})")
        for r in prof["risks"]:
            st.write(f"- {r}")

        if latest_result["flagged_items"]:
            with st.expander(f"🔎 Responses That Triggered Support ({len(latest_result['flagged_items'])})"):
                for sec, prompt, ans_label in latest_result["flagged_items"]:
                    st.write(f"- **{sec}:** {prompt} → *{ans_label}*")

    with col_img:
        hope_img = ASSETS_DIR / "there_is_hope.jpg"
        if hope_img.exists():
            st.image(str(hope_img), caption="There is hope — small daily actions and proper care create real recovery.")

    st.divider()
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"### 💊 Remedies & Recovery Plan for {pred.title()}")
        for t in prof["clinical_treatments"]:
            st.write(f"- 🏥 **Clinical Care:** {t}")
        for s in prof["self_care_steps"]:
            st.write(f"- 🌱 **Daily Remedy:** {s}")
    with r2:
        st.markdown("### 🎯 Personalized Fixes from Your Sensors")
        for tip in latest_result["tailored_tips"]:
            st.write(tip)
        st.info(f"🩺 **When to Seek Professional Care:** {prof['when_to_seek_help']}")

    st.divider()
    st.subheader("🧘 Interactive Relaxation & Grounding Tools")
    st.caption(f"Auto-recommended for **{prof['title']}**: **{prof['recommended_tool']}**")

    tool_col1, tool_col2 = st.columns(2)

    with tool_col1:
        st.markdown("#### 🌬️ Guided Breathing Reset")
        techniques = [
            "4-7-8 Calming Breath (Sleep & Anxiety)",
            "Box Breathing 4-4-4-4 (Stress & Focus)",
            "5-4-3-2-1 Grounding (Panic & PTSD)",
        ]
        default_idx = 0
        if "Box" in prof["recommended_tool"]:
            default_idx = 1
        elif "5-4-3-2-1" in prof["recommended_tool"]:
            default_idx = 2

        technique = st.selectbox("Choose calming exercise:", techniques, index=default_idx)
        cycles = st.slider("Number of relaxing cycles:", 1, 3, 1)

        if technique.startswith("4-7-8"):
            seq = [("🌬️ Inhale quietly through your nose", 4), ("⏸️ Hold gently", 7), ("🍃 Exhale slowly through your mouth", 8)]
        elif technique.startswith("Box"):
            seq = [("🌬️ Inhale steadily", 4), ("⏸️ Hold", 4), ("🍃 Exhale slowly", 4), ("🌿 Rest empty", 4)]
        else:
            seq = [
                ("👀 Notice 5 calming things you can SEE", 4),
                ("✋ Feel 4 physical textures around you", 4),
                ("👂 Listen for 3 gentle sounds", 4),
                ("🌸 Notice 2 scents or fresh air", 3),
                ("🌬️ Take 1 slow, deep breath", 4),
            ]

        if st.button("▶️ Begin Guided Relaxation", type="primary"):
            box = st.empty()
            pbar = st.progress(0)
            total = sum(sec for _, sec in seq) * cycles
            done = 0
            for c in range(1, cycles + 1):
                for instr, secs in seq:
                    for s in range(secs, 0, -1):
                        box.info(f"**Cycle {c}/{cycles} — {instr}** ({s}s)")
                        done += 1
                        pbar.progress(min(1.0, done / total))
                        time.sleep(1)
            box.success("🌿 Well done! Take a moment to notice your shoulders dropping and heart rate settling.")

    with tool_col2:
        st.markdown("#### ✋ Interactive 5-4-3-2-1 Grounding & Worry Release")
        g1 = st.checkbox("👀 5 things I can see right now")
        g2 = st.checkbox("✋ 4 things I can physically touch")
        g3 = st.checkbox("👂 3 sounds I can hear")
        g4 = st.checkbox("🌸 2 scents I notice")
        g5 = st.checkbox("🍵 1 kind thing I will do for myself today")
        if g1 and g2 and g3 and g4 and g5:
            st.success("✨ You are fully grounded in the present moment!")

        st.markdown("**📝 Worry Release Pad:** Write down one nagging thought and let it go:")
        worry_txt = st.text_input("What is weighing on your mind right now?", key="worry_input", placeholder="Type a worry to release it...")
        if st.button("🍃 Release & Clear This Thought"):
            if worry_txt.strip():
                st.session_state.worry_released_count += 1
                st.success(f"🕊️ Released! ({st.session_state.worry_released_count} thought(s) let go today). Focus only on the next gentle step.")
            else:
                st.info("Type any small worry above first, then click Release.")

    st.divider()
    st.markdown(
        """
        ### 🆘 Free & Confidential Support Helplines
        * **India:** Tele-MANAS **14416** / **1800-891-4416** • iCall **9152987821** • Emergency **112**
        * **US & Canada:** Call or text **988**
        * **UK:** Call **111** (NHS) or **116 123** (Samaritans) • **Global:** [findahelpline.com](https://findahelpline.com)
        """
    )


def render_tab_two_week_progress(latest_result):
    """Tab 3: Dynamic personal baseline, 2-week retake reminder, and Week 0 vs Week 2 improvement comparison."""
    st.subheader("📅 Dynamic Personal Baseline & 2-Week Retake Tracker")
    st.caption(
        "Mental health screening works best when compared against **your own personal baseline over time** rather than one snapshot. "
        "MindTwin-MD logs your check-ins, schedules a **14-day retake reminder**, and measures improvement between Week 0 and Week 2."
    )

    checkins = load_checkins()

    # Teacher Demo Controls
    d1, d2, d3 = st.columns([1.4, 1.0, 1.0])
    with d1:
        if st.button("🧪 Seed 2-Week Recovery Comparison Demo (Week 0 vs. Today)"):
            cur = None
            if latest_result:
                s = latest_result["sensors"]
                cur = {
                    "condition": latest_result["pred_class"],
                    "confidence": round(latest_result["confidence"], 3),
                    "risk_score": latest_result["risk_score"],
                    "sleep_efficiency": s["sleep_efficiency"],
                    "sleep_duration": s["sleep_duration"],
                    "steps": s["steps"],
                    "screen_hours": s["screen_hours"],
                    "water": s["water"],
                    "domain_scores": latest_result["domain_scores"],
                }
            checkins = seed_two_week_demo(cur)
            st.rerun()
    with d2:
        if st.button("🗑️ Clear Saved Check-Ins"):
            clear_checkins()
            st.rerun()

    if not checkins:
        st.info(
            "No check-ins saved yet. Complete the **25-Question Assessment** in Tab 1 (or click **Seed 2-Week Recovery Comparison Demo** above) "
            "to start tracking your 2-week baseline and progress!"
        )
        return

    latest_entry = checkins[-1]
    next_retake = (datetime.strptime(latest_entry["date"], "%Y-%m-%d") + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    days_since = (datetime.now() - datetime.strptime(latest_entry["date"], "%Y-%m-%d")).days
    days_left = max(0, 14 - days_since)

    # 2-Week Retake Reminder Banner
    rem_col, ics_col = st.columns([1.8, 1.0])
    with rem_col:
        if days_since >= 14:
            st.warning(f"⏰ **2-Week Retake Due Now!** It has been **{days_since} days** since your last check-in ({latest_entry['date']}). Retake Tab 1 today to measure progress.")
        else:
            st.info(f"📅 **2-Week Retake Reminder Active:** Next recommended check-in is **{next_retake}** (**{days_left} days remaining** from your latest check-in on {latest_entry['date']}).")
    with ics_col:
        ics_data = build_ics_reminder(latest_entry["condition"], days_ahead=14)
        st.download_button(
            "📆 Add 2-Week Reminder (.ics)",
            data=ics_data,
            file_name="mindtwin_2week_retake_reminder.ics",
            mime="text/calendar",
        )

    st.divider()
    if len(checkins) < 2:
        st.success(
            f"✅ **Week 0 Baseline Recorded ({latest_entry['date']})** — Condition: **{latest_entry['condition'].title()}**, "
            f"Risk: **{latest_entry['risk_score']}/100**, Sleep Eff: **{latest_entry['sleep_efficiency']:.2f}**. "
            "Complete a second check-in (or click **Seed 2-Week Demo** above) to view Week-over-Week improvement!"
        )
        return

    baseline_entry = checkins[0]
    progress = analyze_two_week_progress(baseline_entry, latest_entry)

    st.subheader(f"📈 Week 0 ({baseline_entry['date']}) vs. Latest ({latest_entry['date']})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Condition Shift",
        f"{latest_entry['condition'].title()}",
        delta=f"From {baseline_entry['condition'].title()}" if baseline_entry["condition"] != latest_entry["condition"] else "Unchanged",
    )
    m2.metric("Composite Risk Index", f"{latest_entry['risk_score']}/100", delta=f"{progress['risk_delta']:+d} pts", delta_color="inverse")
    m3.metric("Sleep Efficiency", f"{latest_entry['sleep_efficiency']:.2f}", delta=f"{progress['eff_delta']:+.2f}")
    m4.metric("Sleep Duration", f"{latest_entry['sleep_duration']:.1f}h", delta=f"{progress['sleep_delta']:+.1f}h")

    st.markdown("### 🌱 What Changed & How Improvement Is Happening")
    for pt in progress["summary_points"]:
        st.write(pt)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### 📊 Risk & Sleep Trajectory Across Check-Ins")
        hist_df = pd.DataFrame(
            [
                {
                    "Check-In": c["label"],
                    "Risk Index": c["risk_score"],
                    "Sleep Eff (x100)": round(c["sleep_efficiency"] * 100, 1),
                    "Sleep Hrs (x10)": round(c["sleep_duration"] * 10, 1),
                }
                for c in checkins
            ]
        ).set_index("Check-In")
        st.line_chart(hist_df)

    with ch2:
        st.markdown("#### 📉 Symptom Domain Change (Baseline vs. Latest)")
        b_dom = baseline_entry.get("domain_scores", {})
        l_dom = latest_entry.get("domain_scores", {})
        if b_dom and l_dom:
            dom_comp = pd.DataFrame(
                {
                    "Baseline (%)": [b_dom.get(k, 0) for k in b_dom],
                    "Latest (%)": [l_dom.get(k, 0) for k in b_dom],
                },
                index=[k.title() for k in b_dom],
            )
            st.bar_chart(dom_comp)

    with st.expander("📋 View Full Check-In Log"):
        st.dataframe(pd.DataFrame(checkins), use_container_width=True, hide_index=True)


def render_tab_model_overview(results_df, latest_result):
    """Tab 4: Model Overview, Benchmarks, Colab Evidence + How Disorders Are Determined at the bottom."""
    st.subheader("🔬 Model Overview, Colab Evidence & Benchmarks")
    st.markdown(
        """
        **Why MindTwin-MD?** Traditional screening and most ML papers inspect **one modality** (text alone or sensors alone)
        and **one disorder** at a time. MindTwin-MD fuses **20,000 TF-IDF text features** with **15 sleep/activity biomarkers**
        and **occupation** (`20,017` features total) into balanced Multinomial Logistic Regression (`C=10`) under a strict
        zero-leakage `StratifiedGroupKFold` split (`1,262 train / 471 val / 367 test`, `0` overlapping texts).
        """
    )

    st.markdown("### 📊 1. Literature Re-Implementations vs. Proposed Models (Colab Verified)")
    if results_df is not None:
        st.dataframe(results_df, use_container_width=True, hide_index=True)

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Combined LR Test F1", "0.6892", delta="+4.7% vs DistilBERT")
    e2.metric("Balanced RF Val F1", "0.6329", delta="Best Validation")
    e3.metric("Confident Acc (th=0.6)", "96.0%", delta="55% coverage")
    e4.metric("Privacy (No Occupation)", "0.6971", delta="Zero loss")

    col_a, col_b = st.columns(2)
    comp_img = APP_DIR / "model_comparison.png"
    cm_img = APP_DIR / "confusion_matrices.png"
    if comp_img.exists():
        col_a.image(str(comp_img), caption="Colab Export: Literature Baselines vs. Proposed Models")
    if cm_img.exists():
        col_b.image(str(cm_img), caption="Colab Export: Test Confusion Matrices (Combined LR vs. Balanced RF)")

    st.markdown(
        """
        ### 🧪 2. Key Colab Ablations & Safety Evidence
        * **Fusion Ablation:** Text-only LR (`0.4595`) and Sensors-only Balanced RF (`0.6660`) both trail Multimodal Fusion (`0.6892`).
        * **Cross-Source Contradiction Detection:** When text and sensor predictors disagree (`55.0%` of cases), Combined LR accuracy drops from **79.1%** (agree) to **69.1%** (disagree).
        * **Explainability:** Top global structured driver is `sl_sleep_efficiency` (`0.1813`), followed by `sl_sleep_duration` (`0.0925`).
        * **Synthetic-Data Transparency:** Dataset (`2,100` rows) includes `synthetic_prototype`, `synthetic_insomnia`, and `synthetic_ptsd`, with `192` conflicting text groups audited and isolated by grouped splitting.
        """
    )

    st.divider()
    st.subheader("🧬 3. How MindTwin-MD Determines All 7 Disorders (Live Logic)")

    if latest_result is not None:
        pred = latest_result["pred_class"]
        prof = DISORDER_PROFILES[pred]
        s = latest_result["sensors"]
        st.success(
            f"**Currently Determined Disorder:** {prof['emoji']} **{prof['title']}** "
            f"(Confidence: **{latest_result['confidence']:.1%}**, Risk: **{latest_result['risk_score']}/100**, "
            f"Sleep: **{s['sleep_duration']}h** @ **{s['sleep_efficiency']:.2f}** eff, Steps: **{s['steps']:,}**)"
        )
        ex1, ex2 = st.columns(2)
        with ex1:
            st.markdown("**Top Words Driving Current Prediction:**")
            if latest_result["top_words"]:
                for w, v in latest_result["top_words"]:
                    st.write(f"- `{w}` ({v:+.3f})")
            else:
                st.write("No matched text n-grams (or sensors-only mode).")
        with ex2:
            st.markdown("**Top Sensors Driving Current Prediction:**")
            for feat, v in latest_result["top_sensors"]:
                st.write(f"- `{feat}` ({v:+.3f})")

    im1, im2 = st.columns(2)
    wc_img = ASSETS_DIR / "disorder_wordcloud.jpg"
    signs_img = ASSETS_DIR / "seeing_the_signs.jpg"
    if wc_img.exists():
        im1.image(str(wc_img), caption="Multi-disorder landscape screened simultaneously by MindTwin-MD.")
    if signs_img.exists():
        im2.image(str(signs_img), caption="Overlapping warning signs detected across text and behavioral biometrics.")

    rows = [
        {
            "Condition": f"{p['emoji']} {p['title']}",
            "Priority": p["priority"],
            "Linguistic / Q&A Cues": ", ".join(p["text_cues"]),
            "Observed Sleep & Activity Signature": p["sensor_signature"],
        }
        for p in DISORDER_PROFILES.values()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main():
    st.set_page_config(page_title="MindTwin-MD Wellness & Screening", page_icon="🌿", layout="wide")
    _init_session()
    combined, text_model, struct_model, meta, results_df = load_assets()

    # ---- Sidebar: Theme, Quick Demo Loader, Privacy & Live Biometrics ----
    st.sidebar.header("🎨 Visual Mood Theme")
    selected_theme = st.sidebar.selectbox("Adaptive Background & Colors:", list(THEMES.keys()))
    apply_adaptive_theme(selected_theme)

    st.sidebar.divider()
    st.sidebar.header("⚡ Quick Demo Profiles (25 Qs)")
    selected_demo = st.sidebar.selectbox("Auto-fill 25 Questions:", list(DEMO_QUESTIONNAIRE_PROFILES.keys()))
    if st.sidebar.button("Load Profile & Run Screening"):
        _apply_demo_profile(selected_demo)
        st.session_state.run_active = True
        st.session_state.persist_next = True
        st.rerun()

    st.sidebar.divider()
    privacy_mode = st.sidebar.radio(
        "🔒 Privacy Mode",
        ["Full Multimodal", "Omit Occupation (Privacy)", "Sensors Only (No Text)"],
    )

    current_answers = {q["id"]: st.session_state[f"ans_{q['id']}"] for q in QUESTIONS}
    extra_note_val = st.session_state.get("extra_note_box", "")
    _, derived_sensors, _, _ = evaluate_questionnaire(current_answers, extra_note_val)

    st.sidebar.divider()
    st.sidebar.header("📡 Live Derived Biometrics")
    manual_override = st.sidebar.checkbox("Override Sensors Manually", value=False)
    active_sensors = dict(derived_sensors)
    if manual_override:
        active_sensors["sleep_duration"] = st.sidebar.slider("Sleep Duration (hrs)", 3.0, 12.0, float(derived_sensors["sleep_duration"]), 0.1)
        active_sensors["sleep_efficiency"] = st.sidebar.slider("Sleep Efficiency", 0.30, 1.00, float(derived_sensors["sleep_efficiency"]), 0.01)
        active_sensors["screen_hours"] = st.sidebar.slider("Screen Hours/day", 1.0, 14.0, float(derived_sensors["screen_hours"]), 0.5)
        active_sensors["steps"] = st.sidebar.slider("Daily Steps", 500, 25000, int(derived_sensors["steps"]), 250)
        active_sensors["water"] = st.sidebar.slider("Water (liters)", 0.5, 5.0, float(derived_sensors["water"]), 0.1)
        active_sensors["act_sleep"] = active_sensors["sleep_duration"]
    else:
        st.sidebar.write(f"😴 **Sleep:** {active_sensors['sleep_duration']}h (Eff: {active_sensors['sleep_efficiency']:.2f})")
        st.sidebar.write(f"📱 **Screens:** {active_sensors['screen_hours']} hrs/day")
        st.sidebar.write(f"🚶 **Steps:** {active_sensors['steps']:,} | 💧 **Water:** {active_sensors['water']} L")

    if privacy_mode == "Omit Occupation (Privacy)":
        active_sensors["occupation"] = "Unknown"

    # Header Banner
    st.title("🧠 MindTwin-MD")
    st.markdown("**Calm, Explainable Multimodal Mental Health Screening & 2-Week Recovery Companion**")
    st.caption("⚠️ Early risk-screening aid built for research & self-reflection — not a clinical diagnosis tool.")

    latest_result = st.session_state.get("latest_result", None)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📝 25-Question Assessment",
            "🌿 Remedies, Effects & Calm Space",
            "📅 2-Week Progress & Baseline",
            "🔬 Model Overview & Disorder Logic",
        ]
    )

    with tab1:
        render_tab_assessment(combined, text_model, struct_model, meta, active_sensors, privacy_mode, manual_override)
    with tab2:
        render_tab_remedies_and_calm(latest_result)
    with tab3:
        render_tab_two_week_progress(latest_result)
    with tab4:
        render_tab_model_overview(results_df, latest_result)


if __name__ == "__main__":
    main()
