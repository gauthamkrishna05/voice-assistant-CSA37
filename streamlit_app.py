"""VoiceTest Streamlit Application Entrypoint.

Run locally:
    streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud:
    Main file path: streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from voicetest_py.auth import login_user, register_user
from voicetest_py.db import initialize_database
from voicetest_py.ui_helpers import inject_custom_css
from voicetest_py.ui_modules import render_module1_page, render_module2_page, render_module3_page
from voicetest_py.ui_workspace import (
    render_about_page,
    render_analytics_page,
    render_dashboard_page,
    render_execution_center_page,
    render_history_page,
    render_profile_page,
    render_reports_page,
    render_settings_page,
    render_test_cases_page,
)

st.set_page_config(
    page_title="VoiceTest — Voice Assistant QA Platform",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_database()
inject_custom_css()


def render_landing() -> None:
    st.markdown(
        """
        <div class="vt-hero">
          <div style="font-size:0.85rem;color:#c4b5fd;font-weight:600;margin-bottom:0.5rem;">
            VoiceTest • "Test Every Voice. Validate Every Response."
          </div>
          <h1 style="margin:0;font-size:2.1rem;color:#ffffff;">
            Testing of a Voice Assistant and Speech-Enabled Application
          </h1>
          <p style="margin-top:0.75rem;color:#cbd5e1;font-size:1rem;max-width:780px;">
            An intelligent QA platform for evaluating speech recognition accuracy (WER), intent recognition,
            multi-turn dialogue flow, response time latency, privacy controls, and multilingual speech support.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Sign In / Register", type="primary", use_container_width=True):
        st.session_state["public_page"] = "Auth"
        st.rerun()
    if b2.button("About Project", use_container_width=True):
        st.session_state["public_page"] = "About"
        st.rerun()

    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        "<div class='vt-card'><h4>Module 1: Speech Recognition</h4>"
        "<p style='color:#94a3b8;font-size:0.88rem;'>Levenshtein word-level edit distance alignment computing WER%, "
        "Word Accuracy%, Substitutions, Deletions, and Insertions across accents &amp; noise labels.</p></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        "<div class='vt-card'><h4>Module 2: Intent &amp; Dialogue</h4>"
        "<p style='color:#94a3b8;font-size:0.88rem;'>Rule + keyword intent classifier across 10 intents, "
        "multi-turn dialogue continuity evaluator, and TTS assistant responses.</p></div>",
        unsafe_allow_html=True,
    )
    c3.markdown(
        "<div class='vt-card'><h4>Module 3: Perf, Privacy &amp; Lang</h4>"
        "<p style='color:#94a3b8;font-size:0.88rem;'>SLA latency measurement in milliseconds, privacy consent &amp; "
        "data-deletion verification, and 6-language multilingual testing.</p></div>",
        unsafe_allow_html=True,
    )


def render_auth_page() -> None:
    st.title("Access VoiceTest QA Platform")
    st.caption("Sign in with your registered account or create a new QA tester account (stored in SQLite)")

    tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email Address", placeholder="you@example.com")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In", type="primary"):
                user, err = login_user(email, password)
                if err:
                    st.error(err)
                else:
                    st.session_state["user"] = user
                    st.session_state["nav_page"] = "Dashboard"
                    st.rerun()

    with tab_reg:
        with st.form("register_form"):
            r1, r2 = st.columns(2)
            name = r1.text_input("Full Name")
            email = r2.text_input("Email Address", key="reg_email")
            r3, r4 = st.columns(2)
            role = r3.text_input("Role", value="QA Test Engineer")
            org = r4.text_input("Organization", value="Academic Project Lab")
            password = st.text_input("Password (min 6 chars)", type="password", key="reg_pw")
            if st.form_submit_button("Create Account", type="primary"):
                user, err = register_user(name, email, password, role, org)
                if err:
                    st.error(err)
                else:
                    st.session_state["user"] = user
                    st.session_state["nav_page"] = "Dashboard"
                    st.success("Account registered and signed in.")
                    st.rerun()


def main() -> None:
    user = st.session_state.get("user")

    with st.sidebar:
        st.markdown("## 🎙️ VoiceTest")
        st.caption("Voice Assistant QA Platform")
        st.divider()

        if not user:
            public_choice = st.radio(
                "Navigation",
                ["Home", "Auth", "About"],
                index=["Home", "Auth", "About"].index(st.session_state.get("public_page", "Home")),
                format_func=lambda x: {"Home": "🏠 Home", "Auth": "🔐 Sign In / Register", "About": "ℹ️ About"}[x],
            )
            st.session_state["public_page"] = public_choice
        else:
            st.markdown(f"**{user['name']}**")
            st.caption(f"{user['role']} • {user['email']}")
            nav_items = [
                "Dashboard",
                "M1: Speech Recognition",
                "M2: Intent & Dialogue",
                "M3: Perf, Privacy & Lang",
                "Test Cases",
                "Execution Center",
                "Analytics",
                "Reports & Exports",
                "History",
                "Profile",
                "Settings",
                "About",
            ]
            current = st.session_state.get("nav_page", "Dashboard")
            if current not in nav_items:
                current = "Dashboard"
            choice = st.radio("Workspace", nav_items, index=nav_items.index(current))
            st.session_state["nav_page"] = choice

            st.divider()
            if st.button("Log Out", use_container_width=True):
                st.session_state.pop("user", None)
                st.session_state["public_page"] = "Home"
                st.rerun()

    if not user:
        page = st.session_state.get("public_page", "Home")
        if page == "Auth":
            render_auth_page()
        elif page == "About":
            render_about_page()
        else:
            render_landing()
        return

    page = st.session_state.get("nav_page", "Dashboard")
    if page == "Dashboard":
        render_dashboard_page(user)
    elif page == "M1: Speech Recognition":
        render_module1_page(user)
    elif page == "M2: Intent & Dialogue":
        render_module2_page(user)
    elif page == "M3: Perf, Privacy & Lang":
        render_module3_page(user)
    elif page == "Test Cases":
        render_test_cases_page(user)
    elif page == "Execution Center":
        render_execution_center_page(user)
    elif page == "Analytics":
        render_analytics_page(user)
    elif page == "Reports & Exports":
        render_reports_page(user)
    elif page == "History":
        render_history_page(user)
    elif page == "Profile":
        render_profile_page(user)
    elif page == "Settings":
        render_settings_page(user)
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
