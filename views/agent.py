"""Ask the agent: a language model that looks things up before it answers."""

import pandas as pd
import streamlit as st

from payguard.agent import Agent, Toolbox
from payguard.llm import KEY_NAME, KEY_PAGE, Gemini, LLMError, has_key
from payguard.questions import GROUPS, build_questions, mark, saved_results, summarise
from payguard.ui import get_bundle, synthetic_notice

EXAMPLES = [
    "Which account received the most flagged payments?",
    "How many payments are on hold, and what are they worth?",
    "How do I recognise a mule account?",
]


@st.cache_resource(max_entries=1, show_spinner="Preparing the database")
def get_toolbox(trained: str, _bundle) -> Toolbox:
    return Toolbox(_bundle)


@st.cache_data(max_entries=1, show_spinner="Preparing the questions")
def get_questions(trained: str, _bundle):
    return build_questions(_bundle)


def show_answer(answer) -> None:
    st.markdown(answer.text)
    if answer.unverified:
        st.warning("Check these yourself. They are not in anything the agent looked up: "
                   + ", ".join(answer.unverified), icon=":material/fact_check:")
    if answer.lookups:
        count = len(answer.lookups)
        with st.expander(f"What it looked up ({count})"):
            for lookup in answer.lookups:
                st.markdown(f"**{lookup.label}**")
                if lookup.tool == "run_sql":
                    st.code(lookup.arguments.get("query", ""), language="sql")
                if "rows" in lookup.result:
                    st.dataframe(pd.DataFrame(lookup.result["rows"],
                                              columns=lookup.result["columns"]).astype(str),
                                 hide_index=True)
                else:
                    st.json(lookup.result, expanded=False)


bundle = get_bundle()
trained = bundle.metadata["created"]
st.title("Ask the agent")
st.write("Gemini decides what to look up, reads the results, then answers. It can only read, so it "
         "can't approve, hold or change a payment.")
ask_tab, results_tab = st.tabs(["Ask", "How well it answers"])

with ask_tab:
    if not has_key():
        st.info("This page needs a free Gemini key. The rest of the app works without one.")
        st.markdown(
            f"1. Create a key at [Google AI Studio]({KEY_PAGE}).\n"
            "2. In the project folder, copy the file `.env.example` and name the copy `.env`.\n"
            f"3. Open `.env` and put your key after `{KEY_NAME}=`. Git ignores this file.\n"
            "4. Reload this page."
        )
    else:
        # A new training run changes the data, so the old conversation no longer fits.
        if st.session_state.get("agent_data") != trained:
            st.session_state.update(agent_data=trained, agent=None, agent_chat=[])
        messages = st.session_state["agent_chat"]

        chat = st.container()
        clicked = None
        if not messages:
            with st.container(horizontal=True, gap="small"):
                for number, text in enumerate(EXAMPLES):
                    if st.button(text, key=f"example-{number}"):
                        clicked = text
        typed = st.chat_input("Ask about a payment, an account or the guidelines", key="agent-ask")
        question = typed or clicked or st.session_state.pop("agent_question", None)

        with chat:
            for asked, answer in messages:
                st.chat_message("user").markdown(asked)
                with st.chat_message("assistant"):
                    show_answer(answer)
            if question:
                st.chat_message("user").markdown(question)
                with st.chat_message("assistant"):
                    try:
                        progress = st.empty()
                        with progress.status("Looking things up", expanded=True):
                            if st.session_state["agent"] is None:
                                st.session_state["agent"] = Agent(
                                    Gemini(), get_toolbox(trained, bundle))
                            answer = st.session_state["agent"].ask(
                                question, on_lookup=lambda lookup: st.write(lookup.label))
                        progress.empty()  # the answer lists the lookups itself
                        show_answer(answer)
                        messages.append((question, answer))
                    except LLMError as error:
                        progress.empty()
                        st.error(str(error))
        if messages and st.button("Start a new chat", type="tertiary"):
            st.session_state.update(agent=None, agent_chat=[])
            st.rerun()
        st.caption("On Gemini's free tier, Google may use what you send to improve its products. "
                   "That is fine for synthetic data. Never use this with real customer data.")

with results_tab:
    try:
        questions = get_questions(trained, bundle)
    except ValueError as error:
        st.info(str(error))
        st.stop()
    st.write(f"{len(questions)} questions with answers calculated straight from the data. No "
             "language model takes part in the marking.")
    results = {name: (summarise(questions, answers), answers)
               for name, answers in saved_results(questions).items()}
    results = {name: r for name, r in results.items() if r[0]}
    if results:
        table = pd.DataFrame({
            ("Rule-based assistant" if name == "rules" else name): {
                "All questions": f"{s['right']} of {s['done']}",
                "Likely range": f"{s['range'][0]:.0%} to {s['range'][1]:.0%}",
                **{group: f"{s['groups'][group][0]} of {s['groups'][group][1]}"
                   for group in GROUPS if group in s["groups"]},
                **({"Used a right tool": f"{s['right_tool']} of {s['done']}",
                    "Has an unsupported ID or number": f"{s['unverified']} of {s['done']}"}
                   if "right_tool" in s else {}),
            }
            for name, (s, _) in results.items()
        })
        st.table(table.fillna(""))
        st.caption("The likely range shows how far the result could move with other questions of the "
                   "same kind (95% interval). The rule-based assistant was made for one open "
                   "payment, so it can't answer most of these.")
        chosen = st.selectbox("Read the answers", list(results),
                              format_func=lambda n: "Rule-based assistant" if n == "rules" else n)
        answers = results[chosen][1]
        st.dataframe(
            pd.DataFrame([{"Right": mark(q, answers[q.key]["answer"]), "Group": q.group,
                           "Question": q.text, "Answer given": answers[q.key]["answer"],
                           "Correct answer": q.reference}
                          for q in questions if q.key in answers]),
            hide_index=True, width="stretch",
        )
    if not any(name != "rules" for name in results):
        st.info("The Gemini agent has not been measured on this data yet. Run "
                "`python run_evaluation.py` in the terminal.")
    if "rules" not in results:
        st.write("To measure the rule-based assistant as well, run "
                 "`python run_evaluation.py --system rules`.")

synthetic_notice()
